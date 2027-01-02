import Foundation
import MLX
import MLXLMCommon
import OIUConfig

/// How many experts each layer of a model keeps in memory, and how far that may change.
struct ExpertPlan: Equatable, Sendable {
    /// The smallest share of the experts that oiu shrinks to by itself. Below it, answers wait for the SSD much more often.
    static let smallestShare = 4
    /// The share of the experts that shrinking must free at least. A change copies all experts in memory, which takes about a second, so several small ones cost more than one large one.
    static let changeShare = 8
    /// The share that growing must add at least. It is smaller than `changeShare`, because prompts that came into memory in the meantime would otherwise keep experts out that left for one request.
    static let growthShare = 16
    /// The tokens of new prompts that growing leaves room for, or the context window when that is smaller. A longer prompt can make the experts shrink.
    static let promptTokens = 65_536
    /// The answer tokens that lose as much time with fewer experts as a prompt gains with one step less.
    ///
    /// Experts left memory for steps of 8,192 instead of 2,048 tokens on a Mac mini (M6, 32 GB). That was worth about 380 tokens per step on Mistral 5 Nano and 590 on Qwen4. The lower number here pays for the change itself.
    static let answerTokensPerStep = 256
    /// The fewest steps that must be saved. Experts that leave and come back take up to four seconds, and one or two steps hardly gain that.
    static let fewestSavedSteps = 3
    /// The step length of that measurement. Shorter steps use fewer experts each, so they count as steps of this length.
    static let measuredStepTokens = 2_048

    let expertsPerLayer: Int
    /// The fewest and the most experts per layer that may be in memory.
    let smallest: Int
    let largest: Int
    /// The size of one expert in every layer, with the layer of a head whose experts stream too.
    let bytesPerSlot: Int
    /// The room for new prompts that growing leaves free.
    let promptBytes: Int
    /// The tokens of a prompt step of the set length and of the greatest length, and what each token takes while the step runs.
    let stepTokens: Int
    let longestStepTokens: Int
    let bytesPerStepToken: Int
    /// The experts per layer that have a place in memory now.
    var current: Int

    /// Creates the plan for a model of `expertsPerLayer` experts of which a token uses `fewest`.
    ///
    /// With `isFixed`, the experts stay at the smallest size. A calibration uses that, because the daemon shrinks to it for a long prompt.
    init(
        memory: ExpertMemory, expertsPerLayer: Int, fewest: Int, bytesPerSlot: Int, isFixed: Bool = false,
        promptBytes: Int, stepTokens: Int, longestStepTokens: Int, bytesPerStepToken: Int
    ) {
        let allowed = min(max((memory.mostBytes ?? .max) / max(1, bytesPerSlot), fewest), expertsPerLayer)
        self.expertsPerLayer = expertsPerLayer
        self.bytesPerSlot = bytesPerSlot
        smallest = max(fewest, min(allowed, expertsPerLayer / Self.smallestShare))
        largest = isFixed ? smallest : allowed
        self.promptBytes = promptBytes
        self.stepTokens = max(1, stepTokens)
        self.longestStepTokens = max(self.stepTokens, longestStepTokens)
        self.bytesPerStepToken = bytesPerStepToken
        current = fewest
    }

    var currentBytes: Int { current * bytesPerSlot }
    /// What a prompt step takes while it runs, with the set length and with the greatest length.
    var stepBytes: Int { stepTokens * bytesPerStepToken }
    var longestStepBytes: Int { longestStepTokens * bytesPerStepToken }
    /// Whether steps read experts from the SSD.
    var isStreaming: Bool { current < expertsPerLayer }
    /// The memory that can still be freed.
    var releasableBytes: Int { max(0, current - smallest) * bytesPerSlot }

    /// The experts per layer that fit when the experts and everything new may take `room` bytes.
    ///
    /// This leaves room for a prompt step of the set length only. Short prompts gain nothing from longer steps, and answers get slower with fewer experts.
    /// Prompts that are in memory already, `cachedBytes`, count towards the room for prompts. Half of it always stays free, because the next request would otherwise make the experts shrink again.
    func fitting(room: Int, cachedBytes: Int = 0) -> Int {
        let forExperts = room - max(promptBytes / 2, promptBytes - cachedBytes) - stepBytes
        return min(largest, max(smallest, forExperts / bytesPerSlot))
    }

    /// Whether a prompt gains more time from steps of `length` tokens than an answer loses with fewer experts.
    func gains(fromStepsOf length: Int, promptTokens: Int, answerTokens: Int) -> Bool {
        let steps = { (length: Int) in (promptTokens + length - 1) / length }
        let savedSteps = steps(max(stepTokens, Self.measuredStepTokens)) - steps(length)
        return savedSteps >= Self.fewestSavedSteps && savedSteps * Self.answerTokensPerStep >= answerTokens
    }

    /// The experts per layer that remain when at least `missingBytes` must come free.
    func shrunk(by missingBytes: Int) -> Int {
        guard missingBytes > 0, current > smallest else { return current }
        let slots = max(expertsPerLayer / Self.changeShare, (missingBytes + bytesPerSlot - 1) / bytesPerSlot)
        return max(smallest, current - slots)
    }

    /// Logs that each layer now has `count` experts in memory, after a change that took `seconds`.
    func logChange(to count: Int, because reason: String, seconds: Double) {
        log(
            String(
                format: "%d of %d experts per layer in memory, %.1f GB, %@ (%.1f s)", count, expertsPerLayer,
                Double(count * bytesPerSlot) / 1e9, reason, seconds),
            category: .engine)
    }
}

#if !OIU_REQUIRED_PATCHES_ONLY
    /// The streamed experts of a model and of its MTP head.
    ///
    /// The head is a model of its own, so it has its own slots and its own reads. Both always keep the same number of experts per layer, so the rest of the engine sees them as one.
    /// It is not thread-safe: use it only where the model may run.
    final class StreamedExperts {
        private let model: ExpertStreaming
        /// Nil without a head, and for a head that keeps all of its experts in memory.
        private let head: ExpertStreaming?

        /// Finds the streamed experts, or returns nil when those of the model never leave memory.
        init?(model: any BaseLanguageModel, drafter: (any ResumableMTPDrafterModel)?) {
            guard let streaming = expertStreaming(of: model) else { return nil }
            self.model = streaming
            head = drafter.flatMap { expertStreaming(of: $0) }
        }

        /// The experts per layer that have a place in memory.
        var slotsPerLayer: Int { model.slotsPerLayer }

        /// The counts of both since the load.
        var statistics: ExpertStreaming.Statistics {
            var sum = model.statistics
            if let head {
                sum.used += head.statistics.used
                sum.read += head.statistics.read
                sum.bytesRead += head.statistics.bytesRead
            }
            return sum
        }

        /// Receives a failed read of either one. Without it, such a read ends the process.
        var onReadFailure: (@Sendable (String) -> Void)? {
            get { model.onReadFailure }
            set {
                model.onReadFailure = newValue
                head?.onReadFailure = newValue
            }
        }

        /// Gives every layer of both `slots` places. When `isCancelled` turns true between two layers, both keep the number from before.
        func resize(slotsPerLayer slots: Int, isCancelled: () -> Bool = { false }) {
            let before = model.slotsPerLayer
            var wasCancelled = false
            let checkCancelled = {
                wasCancelled = wasCancelled || isCancelled()
                return wasCancelled
            }
            // The head goes first, because its one layer is quick to change back.
            head?.resize(slotsPerLayer: slots, isCancelled: checkCancelled)
            model.resize(slotsPerLayer: slots, isCancelled: checkCancelled)
            if wasCancelled { head?.resize(slotsPerLayer: before) }
        }

        /// Forgets the work that a failed step left behind, in both.
        func discardPending() {
            model.discardPending()
            head?.discardPending()
        }
    }
#endif

/// Changing the experts in memory between requests. `RunningRequestMemory` does it during a request.
extension EngineActor {
    /// Takes as many experts into memory as fit, after the load, after a long prompt, or after a pause without requests. Returns whether the number changed. It ends early when `isStopped` turns true.
    @discardableResult
    func growExperts(isLoading: Bool = false, isStopped: @escaping @Sendable () -> Bool = { false }) async -> Bool {
        guard let plan = memoryGovernor.experts else { return false }
        let reason =
            isLoading
            ? "after the load" : memoryGovernor.expertsLeftForLongSteps ? "after a long prompt" : "after a pause"
        // The model loads with the fewest experts that a token can use, which is too few to keep.
        guard
            let slots = memoryGovernor.expertsToGrowTo(
                activeMemory: Memory.activeMemory, cachedBytes: memoryGovernor.facts(from: cache).cachedBytes)
                ?? (isLoading && plan.current < plan.smallest ? plan.smallest : nil)
        else { return false }
        // Only with a place for every expert are the missing ones read now, which can take several seconds. Otherwise a request waits for a second or two, and the turns after it gain more from the experts.
        let readsExperts = slots == plan.expertsPerLayer
        let hasGrown = await resizeExperts(
            to: slots, because: reason,
            isCancelled: { isStopped() || (!isLoading && readsExperts && Task.isCancelled) })
        // After a growth that was cancelled, the experts still come back right after the next answer.
        if hasGrown { memoryGovernor.expertsLeftForLongSteps = false }
        return hasGrown
    }

    /// The current plan, or nil when experts never leave memory.
    var expertPlan: ExpertPlan? { memoryGovernor.experts }

    /// The facts before the first request.
    func initialFacts() -> MemoryFacts { memoryGovernor.facts(from: cache) }

    /// Frees memory of the experts for the request that `makeRoomForRequest` made room for, when moving other conversations out was not enough. Returns the length of the prompt steps that experts left for, or nil when none did.
    func shrinkExpertsForRequest() async -> Int? {
        guard let plan = memoryGovernor.experts else { return nil }
        let missing = memoryGovernor.missingBytesForRequest(
            cacheBytesPerToken: family.promptStepMemory?.cacheBytesPerToken ?? 0, activeMemory: Memory.activeMemory)
        guard await resizeExperts(to: plan.shrunk(by: missing.bytes), because: "to fit a request"),
            let step = missing.longStep
        else { return nil }
        memoryGovernor.expertsLeftForLongSteps = true
        return step
    }

    /// The prompt tokens per step for the request that `makeRoomForRequest` made room for. Experts just left memory for steps of `expected` tokens, unless that is nil.
    func promptStepForRequest(expecting expected: Int?) async -> Int {
        guard let memory = family.promptStepMemory else { return prefillStepSize }
        return await Self.promptStep(
            reaching: expected ?? largestPrefillStepSize, within: expected == nil ? .zero : Self.freedMemoryDelay
        ) {
            memoryGovernor.promptStep(
                base: prefillStepSize, largest: largestPrefillStepSize, memory: memory,
                activeMemory: Memory.activeMemory)
        }
    }

    /// Reads the step that fits, until it is at least `expected` or `delay` is over. macOS counts freed memory a moment late, and a prompt that starts too early would take short steps with fewer experts.
    static func promptStep(
        isolation: isolated (any Actor)? = #isolation, reaching expected: Int, within delay: Duration,
        readStep: () -> Int
    ) async -> Int {
        let started: ContinuousClock.Instant = .now
        var step = readStep()
        while step < expected, !Task.isCancelled, started.duration(to: .now) < delay {
            try? await Task.sleep(for: .milliseconds(20))
            step = readStep()
        }
        return step
    }

    /// Frees memory of the experts because macOS asks for memory. A running request does this itself, between two of its steps.
    func shrinkExpertsForPressure(unless isDone: @Sendable () -> Bool) async -> MemoryFacts {
        await withExclusiveTurn {
            if !isDone(), let plan = memoryGovernor.experts {
                // macOS does not say how much it needs, so this frees the least that a change may free.
                await resizeExperts(to: plan.shrunk(by: 1), because: "because of memory pressure")
            }
            return memoryGovernor.facts(from: cache)
        }
    }

    /// Grows the experts in a turn of its own. When `isStopped` turns true, it stops between two layers, and the experts then keep their number. Cancelling the task does the same while all experts come back.
    func growExpertsWhenIdle(isStopped: @escaping @Sendable () -> Bool = { false }) async -> MemoryFacts? {
        guard !isTurnActive else { return nil }
        return await withExclusiveTurn {
            if !Task.isCancelled { await growExperts(isStopped: isStopped) }
            return memoryGovernor.facts(from: cache)
        }
    }

    /// Gives each layer `slots` places for experts, and adapts the pool of freed buffers. Call it only inside an exclusive turn or during the load. Returns whether the number changed.
    @discardableResult
    func resizeExperts(
        to slots: Int, because reason: String, isCancelled: @escaping @Sendable () -> Bool = { false }
    ) async -> Bool {
        #if OIU_REQUIRED_PATCHES_ONLY
            return false
        #else
            guard let plan = memoryGovernor.experts, slots != plan.current else { return false }
            let started: ContinuousClock.Instant = .now
            let drafter = self.drafter
            let box = NonSendableClosureBox { (context: ModelContext) -> Int in
                guard let streaming = StreamedExperts(model: context.model, drafter: drafter) else {
                    return plan.current
                }
                streaming.resize(slotsPerLayer: slots, isCancelled: isCancelled)
                return streaming.slotsPerLayer
            }
            let count = await container.perform { context in (try? box.run(context)) ?? plan.current }
            guard count != plan.current else { return false }
            // During the load, the warm-up measures the model and sets the limit afterwards.
            let isMeasured = memoryGovernor.residentModelBytes > 0
            memoryGovernor.recordExperts(count)
            if isMeasured { memoryGovernor.applyBufferCacheLimit(to: settings) }
            plan.logChange(to: count, because: reason, seconds: started.duration(to: .now).secondsDouble)
            return true
        #endif
    }
}

/// Growing the experts again after a pause.
extension Engine {
    /// How long no request may have come before the experts grow. Growing can read gigabytes from the SSD, which a pause within a conversation is too short for.
    static let expertGrowthDelay: Duration = .seconds(60)
    /// How long the second try waits when experts could not come back right after a long prompt, because macOS had not counted the freed memory yet or another turn was running.
    static let expertGrowthRetryDelay: Duration = .seconds(2)
    /// The same after a memory pressure warning. The counters can show free memory while macOS still warns, and the experts would then grow and shrink again and again.
    static let expertGrowthDelayAfterPressure: Duration = .seconds(600)

    /// Lets the experts grow when no request comes for `expertGrowthDelay`, or for longer after memory pressure. Tries again after that time until no more experts may come. Each request starts the pause again. Tests set `delay`.
    ///
    /// With `hasAnswered`, a request just ended. Experts that left for the long steps of its prompt then come back at once, because the next turns of a conversation are short prompts that need them.
    func scheduleExpertGrowth(after delay: Duration? = nil, hasAnswered: Bool = false) {
        let facts = memoryFacts.withLockedValue { $0 }
        let canGrow = facts.expertsCanGrow && !isStopRequested
        let pause = expertGrowthPause.withLockedValue { $0.map { ContinuousClock.now.duration(to: $0) } } ?? .zero
        let delay = delay ?? max(Engine.expertGrowthDelay, pause)
        let firstDelays =
            hasAnswered && facts.expertsLeftForLongSteps ? [max(.zero, pause), Engine.expertGrowthRetryDelay] : []
        expertGrowthTask.withLockedValue { current in
            let previous = current
            previous?.cancel()
            guard canGrow else { return }
            current = Task { [weak self] in
                // Whoever waits for this task also waits for a growth that is still stopping.
                await previous?.value
                var delays = firstDelays[...]
                while true {
                    try? await Task.sleep(for: delays.popFirst() ?? delay)
                    // The engine is only held while it works, so an unloaded engine can go.
                    guard let self, !Task.isCancelled, !self.isStopRequested else { return }
                    // A warning of macOS needs the memory that the experts would take.
                    let isStopped = { @Sendable in self.isStopRequested || self.reliefRequested.withLockedValue { $0 } }
                    if let facts = await self.runtime.growExpertsWhenIdle(isStopped: isStopped) {
                        self.publish(facts)
                        guard facts.expertsCanGrow else { return }
                        if !facts.expertsLeftForLongSteps { delays = [] }
                    }
                }
            }
        }
    }

    /// Cancels a planned or running growth, and returns its task so that the caller can wait for its end.
    @discardableResult
    func cancelExpertGrowth() -> Task<Void, Never>? {
        let task = expertGrowthTask.withLockedValue { $0 }
        task?.cancel()
        return task
    }

    /// Keeps the newest facts, and tells the server when the memory of the experts changed.
    func publish(_ facts: MemoryFacts) {
        let changed = memoryFacts.withLockedValue { current -> Bool in
            defer { current = facts }
            return current.expertMemory != facts.expertMemory
        }
        if changed { reportExpertMemory() }
    }

    /// Keeps only what `facts` say about the experts. During a request its own conversation is not in the cache, so the other facts would mislead the check of the next request.
    func publishExperts(of facts: MemoryFacts) {
        memoryFacts.withLockedValue { current in
            current.expertMemory = facts.expertMemory
            current.releasableExpertBytes = facts.releasableExpertBytes
            current.expertsCanGrow = facts.expertsCanGrow
            current.holdsImageEncoder = facts.holdsImageEncoder
        }
        reportExpertMemory()
    }

    /// Calls `handler` with the memory of the experts, now and after each change.
    public func observeExpertMemory(_ handler: @escaping @Sendable (ExpertMemoryStatus?) -> Void) {
        expertMemoryHandler.withLockedValue { $0 = handler }
        reportExpertMemory()
    }

    /// Passes the current memory of the experts to the handler of the server.
    private func reportExpertMemory() {
        let status = memoryFacts.withLockedValue { $0.expertMemory }
        expertMemoryHandler.withLockedValue { $0 }?(status)
    }

    /// Asks for memory without waiting. The running request frees it between two of its steps, or `shrinkExperts` when none runs.
    public func requestRelief() {
        expertGrowthPause.withLockedValue { $0 = .now.advanced(by: Engine.expertGrowthDelayAfterPressure) }
        reliefRequested.withLockedValue { $0 = true }
    }

    /// Returns whether memory was asked for, and forgets it, so that each request for memory shrinks the experts once.
    func takeReliefRequest() -> Bool {
        reliefRequested.withLockedValue { requested in
            defer { requested = false }
            return requested
        }
    }

    /// Frees memory of the experts after `requestRelief`, unless a running request did so already.
    public func shrinkExperts() async {
        cancelExpertGrowth()
        publish(await runtime.shrinkExpertsForPressure(unless: { !self.takeReliefRequest() }))
        scheduleExpertGrowth()
    }
}
