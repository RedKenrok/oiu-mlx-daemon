import Foundation
import IOKit.ps
import MLX
import MLXLMCommon

/// Model warm-up and bounded GPU keep-warm ticks.
extension EngineActor {
    /// Returns the narrow speculative verify widths compiled eagerly at model load time.
    static func narrowVerifyWidths(widest: Int, mtpDrafts: Int) -> [Int] {
        guard widest >= 2 else { return [] }
        var widths = Array(2...min(3, widest))
        let configuredWidth = mtpDrafts + 1
        if configuredWidth > 3, configuredWidth <= widest {
            widths.append(configuredWidth)
        }
        return widths
    }

    /// Returns the wider copy-verify widths deferred until after the first generation completes.
    static func wideVerifyWidths(widest: Int, mtpDrafts: Int) -> [Int] {
        guard widest >= 2 else { return [] }
        let eager = Set(narrowVerifyWidths(widest: widest, mtpDrafts: mtpDrafts))
        let all = Array(2...min(8, widest)) + (widest > 8 ? [widest] : [])
        return all.filter { !eager.contains($0) }
    }

    /// Runs speculative verify steps for `widths` against a throwaway cache so Metal compiles their
    /// pipelines ahead of a real request.
    private static func warmVerifyWidths(
        _ widths: [Int], context: ModelContext, drafter: any ResumableMTPDrafterModel,
        parameters: GenerateParameters, kvBits: Int?, needsPrimedCache: Bool
    ) throws {
        guard !widths.isEmpty else { return }
        let cache = try Engine.newTargetCache(for: context.model, parameters: parameters, kvBits: kvBits)
        var state = LMOutput.State()
        if needsPrimedCache {
            // A step of several tokens on an empty cache changed later answers of Qwen4,
            // so the steps run after a short prompt, as in a real request.
            let start = MLXArray((0..<16).map { Int32(900 + $0) }).reshaped(1, -1)
            let primed = context.model(LMInput.Text(tokens: start), cache: cache, state: nil)
            eval(primed.logits)
            state = persistentTargetState(from: primed.state) ?? LMOutput.State()
        }
        state[mtpEmitFlagKey] = true
        state[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        state[mtpCacheCheckpointIndexKey] = 1
        // Propagate persistent target state (such as Qwen3.5 M-RoPE ropeDeltas) across widths.
        for width in widths {
            if Task.isCancelled { break }
            let tokens = MLXArray((0..<width).map { Int32(1000 + $0) }).reshaped(1, -1)
            let output = context.model(LMInput.Text(tokens: tokens), cache: cache, state: state)
            eval(output.logits)
            state = persistentTargetState(from: output.state) ?? LMOutput.State()
            state[mtpEmitFlagKey] = true
            state[mtpTargetLayerIdsKey] = drafter.targetLayerIds
            state[mtpCacheCheckpointIndexKey] = 1
        }
    }

    /// Runs a few tokens once. MLX reads the weights lazily and compiles its
    /// Metal kernels on first use, which otherwise adds seconds to the first request.
    ///
    /// At load time this compiles only the narrow verify widths (`2..3` plus `mtpDrafts + 1`);
    /// wider copy-verify widths compile once in the background after the first answer completes.
    func warmUp() async throws {
        try await withExclusiveTurn {
            let kvBits = self.kvBits
            let parameters = GenerateParameters(
                maxTokens: 4, kvBits: kvBits, kvGroupSize: 64, quantizedKVStart: 0, temperature: 0)
            let drafter = self.drafter
            let mtpDrafts = self.mtpDrafts
            let copyDrafts = self.copyDrafts
            let needsPrimedCache = self.family.warmUpNeedsPrimedCache
            let box = NonSendableClosureBox { (context: ModelContext) throws in
                let targetCache = try Engine.newTargetCache(
                    for: context.model, parameters: parameters, kvBits: kvBits)
                var iterator = try TokenIterator(
                    input: LMInput(
                        tokens: MLXArray(context.tokenizer.encode(text: "Hello", addSpecialTokens: false))),
                    model: context.model, cache: targetCache, parameters: parameters)
                while iterator.next() != nil {}
                // The MTP head checks its drafts in a step of several tokens, which compiles other kernels.
                if let drafter {
                    let speculativeCache = try Engine.newTargetCache(
                        for: context.model, parameters: parameters, kvBits: kvBits)
                    var speculative = try MTPSpeculativeTokenIterator(
                        input: LMInput(
                            tokens: MLXArray(context.tokenizer.encode(text: "Hello", addSpecialTokens: false))),
                        mainModel: context.model, drafter: drafter, mainCache: speculativeCache,
                        parameters: parameters, blockSize: mtpDrafts + 1)
                    while speculative.next() != nil {}
                    try VerifyStepProbe.run(context: context, drafter: drafter, kvBits: kvBits)
                    if copyDrafts, let rewind = context.model as? any SpeculativeCacheRewindModel {
                        let widest = rewind.maximumNativeTargetCacheRewind + 1
                        let narrow = EngineActor.narrowVerifyWidths(widest: widest, mtpDrafts: mtpDrafts)
                        try EngineActor.warmVerifyWidths(
                            narrow, context: context, drafter: drafter, parameters: parameters,
                            kvBits: kvBits, needsPrimedCache: needsPrimedCache)
                    }
                }
            }
            try await container.perform { context in
                try box.run(context)
            }
        }
    }

    /// Returns the wide copy-verify widths (`4..8` and `widest`) that still need a warm-up, once:
    /// later calls return none. Lazy loading starts faster when these compile after the first answer.
    func claimWideVerifyWidths() async -> [Int] {
        guard !wideVerifyWarmed, copyDrafts, drafter != nil else { return [] }
        wideVerifyWarmed = true
        let mtpDrafts = self.mtpDrafts
        return await container.perform { context -> [Int] in
            guard let rewind = context.model as? any SpeculativeCacheRewindModel else { return [] }
            return EngineActor.wideVerifyWidths(
                widest: rewind.maximumNativeTargetCacheRewind + 1, mtpDrafts: mtpDrafts)
        }
    }

    /// Compiles one wide copy-verify width in a turn of its own, so a request that arrives
    /// meanwhile waits for this width only.
    func warmUpWideVerify(width: Int) async {
        guard let drafter = self.drafter else { return }
        let kvBits = self.kvBits
        let parameters = GenerateParameters(
            maxTokens: 4, kvBits: kvBits, kvGroupSize: 64, quantizedKVStart: 0, temperature: 0)
        let needsPrimedCache = self.family.warmUpNeedsPrimedCache
        let container = self.container
        await withExclusiveTurn {
            let ignore: @Sendable (String) -> Void = { _ in }
            let box = NonSendableClosureBox { (context: ModelContext) throws in
                try EngineActor.warmVerifyWidths(
                    [width], context: context, drafter: drafter, parameters: parameters,
                    kvBits: kvBits, needsPrimedCache: needsPrimedCache)
            }
            await withErrorHandler(ignore) {
                try? await container.perform { context in
                    try box.run(context)
                }
            }
        }
    }

    /// Executes one tiny GPU operation inside the MLX serial executor to keep GPU buffers wired.
    func keepWarmTick() async {
        // Skip the tick if a generation or cache flush is already running on the GPU.
        guard !isTurnActive else { return }
        let container = self.container
        let ignore: @Sendable (String) -> Void = { _ in }
        await withErrorHandler(ignore) {
            await container.perform { _ in eval(MLXArray(Float(1)) + 1) }
        }
    }
}

/// Keep-warm lifecycle and battery-power probing on `Engine`.
extension Engine {
    /// Runs a few tokens once to compile Metal kernels and materialize weights.
    func warmUp() async throws {
        try await runtime.warmUp()
    }

    /// Schedules a one-shot background warm-up of wide copy-verify widths after the first answer.
    ///
    /// Each width runs only after the engine has been idle for `wideVerifyIdleDelay`. For Qwen4 on
    /// an M6, all widths took about 0.45 s. When they ran right after the first answer, the next
    /// request waited for them, and when each width took the next free turn, the next three
    /// requests each waited for one.
    func scheduleDeferredWideVerifyWarmUp() {
        let shouldStart = deferredWarmUpScheduled.withLockedValue { scheduled -> Bool in
            guard !scheduled else { return false }
            scheduled = true
            return true
        }
        guard shouldStart else { return }
        let task = Task { [weak self] in
            defer {
                self?.deferredWarmUpTask.withLockedValue { current in
                    if current?.isCancelled == false { current = nil }
                }
            }
            guard let widths = await self?.runtime.claimWideVerifyWidths() else { return }
            for width in widths {
                // The engine is only held weakly while the task waits, so an unloaded engine can go.
                while true {
                    guard let engine = self, !Task.isCancelled, !engine.isStopRequested else { return }
                    let idle = engine.lastActive.withLockedValue { $0 }.duration(to: .now)
                    // A request sets `lastActive` when it starts, so a long one also counts as idle
                    // time, and the busy turn tells the two apart.
                    if idle >= Engine.wideVerifyIdleDelay, await !engine.runtime.isTurnActive { break }
                    try? await Task.sleep(for: Engine.wideVerifyIdleCheckInterval)
                }
                guard let engine = self, !Task.isCancelled else { return }
                await engine.runtime.warmUpWideVerify(width: width)
            }
        }
        deferredWarmUpTask.withLockedValue { $0 = task }
    }

    /// Cancels any pending deferred wide-verify warm-up task without waiting.
    func cancelDeferredWarmUp() {
        let task = deferredWarmUpTask.withLockedValue { current -> Task<Void, Never>? in
            let existing = current
            current = nil
            return existing
        }
        task?.cancel()
    }

    /// Cancels and awaits any in-flight keep-warm and deferred warm-up GPU tasks so shutdown or
    /// model unload never exits while a Metal kernel is still executing.
    func drainBackgroundTasks() async {
        let keepTask = keepWarmTask.withLockedValue { current -> Task<Void, Never>? in
            let existing = current
            current = nil
            return existing
        }
        let warmTask = deferredWarmUpTask.withLockedValue { current -> Task<Void, Never>? in
            let existing = current
            current = nil
            return existing
        }
        keepTask?.cancel()
        warmTask?.cancel()
        await keepTask?.value
        await warmTask?.value
    }

    /// Returns true when the Mac is currently running on battery power, reading IOKit's power source info.
    static func isRunningOnBattery() -> Bool {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
            let type = IOPSGetProvidingPowerSourceType(info)?.takeRetainedValue() as String?
        else { return false }
        return type == kIOPSBatteryPowerValue
    }

    /// Cancels any active keep-warm task immediately (used during generation, on memory pressure,
    /// and when switching or unloading a model).
    public func stopKeepingWarm() {
        let task = keepWarmTask.withLockedValue { current -> Task<Void, Never>? in
            let existing = current
            current = nil
            return existing
        }
        task?.cancel()
    }

    /// Whether a keep-warm task is currently active, exposed for lifecycle tests.
    var isKeepWarmActive: Bool {
        keepWarmTask.withLockedValue { $0 != nil }
    }

    /// Runs a tiny kernel every `keepWarmInterval` until `keepWarmWindow` has passed without work,
    /// then exits cleanly instead of waking forever. Skipped when `keepWarmWindow == 0` or when
    /// running on battery with `keep_warm_on_battery = false`.
    ///
    /// When the GPU sleeps, macOS also unwires the model's buffers: on the Mac mini (M6, 32 GB),
    /// about 23 GB left the wired pages within 15 s of a load without a request, and
    /// the first request then took 0.6 to 7.6 s instead of 0.2 s to wire and decompress
    /// them again. CPU work alone does not keep the GPU awake. oMLX does the same.
    func startKeepingWarm(interval: Duration = Engine.keepWarmInterval) {
        stopKeepingWarm()
        guard keepWarmWindow > .zero else { return }
        guard keepWarmOnBattery || !isOnBattery() else { return }
        let window = keepWarmWindow
        let task = Task { [weak self] in
            defer {
                self?.keepWarmTask.withLockedValue { current in
                    if current?.isCancelled == false { current = nil }
                }
            }
            while !Task.isCancelled {
                try? await Task.sleep(for: interval)
                guard !Task.isCancelled, let self else { return }
                let idle = self.lastActive.withLockedValue { $0 }.duration(to: .now)
                guard idle < window else { return }
                await self.runtime.keepWarmTick()
            }
        }
        keepWarmTask.withLockedValue { $0 = task }
    }
}
