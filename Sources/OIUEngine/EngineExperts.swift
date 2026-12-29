import Foundation
import MLX
import MLXLMCommon
import OIUConfig

/// How many experts each layer of a model keeps in memory, and how far that may change.
struct ExpertPlan: Equatable, Sendable {
    /// The smallest share of the experts that oiu shrinks to by itself. Below it, answers wait for the SSD much more often.
    static let smallestShare = 4
    /// The share of the experts that every change must free or add at least. A change copies all experts in memory, which takes about a second, so several small ones cost more than one large one.
    static let changeShare = 8
    /// The tokens of new prompts that growing leaves room for, or the context window when that is smaller. A longer prompt can make the experts shrink.
    static let promptTokens = 65_536
    /// From this many new tokens, a prompt gains more from long steps than the answer loses with fewer experts.
    static let longPromptTokens = 65_536

    let expertsPerLayer: Int
    /// The fewest and the most experts per layer that may be in memory.
    let smallest: Int
    let largest: Int
    /// The size of one expert in every layer.
    let bytesPerSlot: Int
    /// The room for new prompts that growing leaves free.
    let promptBytes: Int
    /// What a prompt step of the set length takes while it runs, and one of the greatest length.
    let stepBytes: Int
    let longestStepBytes: Int
    /// The experts per layer that have a place in memory now.
    var current: Int

    /// Creates the plan for a model of `expertsPerLayer` experts of which a token uses `fewest`.
    ///
    /// With `isFixed`, the experts stay at the smallest size. A calibration uses that, because the daemon shrinks to it for a long prompt.
    init(
        memory: ExpertMemory, expertsPerLayer: Int, fewest: Int, bytesPerSlot: Int, isFixed: Bool = false,
        promptBytes: Int, stepBytes: Int, longestStepBytes: Int
    ) {
        let allowed = min(max((memory.mostBytes ?? .max) / max(1, bytesPerSlot), fewest), expertsPerLayer)
        self.expertsPerLayer = expertsPerLayer
        self.bytesPerSlot = bytesPerSlot
        smallest = max(fewest, min(allowed, expertsPerLayer / Self.smallestShare))
        largest = isFixed ? smallest : allowed
        self.promptBytes = promptBytes
        self.stepBytes = stepBytes
        self.longestStepBytes = longestStepBytes
        current = fewest
    }

    var currentBytes: Int { current * bytesPerSlot }
    /// Whether steps read experts from the SSD.
    var isStreaming: Bool { current < expertsPerLayer }
    /// The memory that can still be freed.
    var releasableBytes: Int { max(0, current - smallest) * bytesPerSlot }

    /// The experts per layer that fit when the experts and everything new may take `room` bytes.
    ///
    /// This leaves room for a prompt step of the set length only. For most prompts, fewer experts with longer steps gain nothing, and answers get slower.
    /// Prompts that are in memory already, `cachedBytes`, count towards the room for prompts.
    func fitting(room: Int, cachedBytes: Int = 0) -> Int {
        let forExperts = room - max(0, promptBytes - cachedBytes) - stepBytes
        return min(largest, max(smallest, forExperts / bytesPerSlot))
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

/// Changing the experts in memory between requests. `RunningRequestMemory` does it during a request.
extension EngineActor {
    /// Takes as many experts into memory as fit, after the load or after a pause without requests. Returns whether the number changed.
    @discardableResult
    func growExperts(isLoading: Bool = false) async -> Bool {
        guard let plan = memoryGovernor.experts else { return false }
        // The model loads with the fewest experts that a token can use, which is too few to keep.
        guard
            let slots = memoryGovernor.expertsToGrowTo(
                activeMemory: Memory.activeMemory, cachedBytes: memoryGovernor.facts(from: cache).cachedBytes)
                ?? (isLoading && plan.current < plan.smallest ? plan.smallest : nil)
        else { return false }
        return await resizeExperts(
            to: slots, because: isLoading ? "after the load" : "after a pause",
            isCancelled: { !isLoading && Task.isCancelled })
    }

    /// The current plan, or nil when experts never leave memory.
    var expertPlan: ExpertPlan? { memoryGovernor.experts }

    /// The facts before the first request.
    func initialFacts() -> MemoryFacts { memoryGovernor.facts(from: cache) }

    /// Frees memory of the experts for the request that `makeRoomForRequest` made room for, when moving other conversations out was not enough.
    func shrinkExpertsForRequest() async {
        guard let plan = memoryGovernor.experts else { return }
        let missing = memoryGovernor.missingBytesForRequest(
            cacheBytesPerToken: family.promptStepMemory?.cacheBytesPerToken ?? 0, activeMemory: Memory.activeMemory)
        await resizeExperts(to: plan.shrunk(by: missing), because: "to fit a request")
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

    /// Grows the experts in a turn of its own. Cancelling the task stops it between two layers, and the experts then keep their number.
    func growExpertsWhenIdle() async -> MemoryFacts? {
        guard !isTurnActive else { return nil }
        return await withExclusiveTurn {
            if !Task.isCancelled { await growExperts() }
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
            let count = await container.perform { context -> Int in
                guard let streaming = expertStreaming(of: context.model) else { return plan.current }
                streaming.resize(slotsPerLayer: slots, isCancelled: isCancelled)
                return streaming.slotsPerLayer
            }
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
    /// How long no request may have come before the experts grow. Growing reads gigabytes from the SSD, which a pause within a conversation is too short for.
    static let expertGrowthDelay: Duration = .seconds(60)
    /// The same after a memory pressure warning. The counters can show free memory while macOS still warns, and the experts would then grow and shrink again and again.
    static let expertGrowthDelayAfterPressure: Duration = .seconds(600)

    /// Lets the experts grow when no request comes for `expertGrowthDelay`, or for longer after memory pressure. Tries again after that time until no more experts may come. Each request starts the pause again. Tests set `delay`.
    func scheduleExpertGrowth(after delay: Duration? = nil) {
        let canGrow = memoryFacts.withLockedValue { $0.expertsCanGrow } && !isStopRequested
        let pause = expertGrowthPause.withLockedValue { $0.map { ContinuousClock.now.duration(to: $0) } }
        let delay = delay ?? max(Engine.expertGrowthDelay, pause ?? .zero)
        expertGrowthTask.withLockedValue { current in
            let previous = current
            previous?.cancel()
            guard canGrow else { return }
            current = Task { [weak self] in
                // Whoever waits for this task also waits for a growth that is still stopping.
                await previous?.value
                while true {
                    try? await Task.sleep(for: delay)
                    // The engine is only held while it works, so an unloaded engine can go.
                    guard let self, !Task.isCancelled, !self.isStopRequested else { return }
                    if let facts = await self.runtime.growExpertsWhenIdle() {
                        self.publish(facts)
                        guard facts.expertsCanGrow else { return }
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
