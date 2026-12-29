import Foundation
import MLX
import OIUConfig

/// Frees memory while a request runs, between two steps of the model.
///
/// The request holds the exclusive turn, so its own thread does the work. Nothing else can use the caches or the experts then.
final class RunningRequestMemory {
    private let cache: PromptCache
    private let governor: EngineMemoryGovernor
    private let settings: MLXProcessSettings
    private let failure: MLXFailure
    private let stopChecks: EngineStopHooks
    /// Gives each layer places for a number of experts and returns the number it has afterwards, or is nil when experts never leave memory.
    private let resizeExperts: ((_ slots: Int) -> Int)?
    /// Receives the facts after the number of experts changed.
    private let onExpertsChanged: @Sendable (MemoryFacts) -> Void

    /// Whether something left memory during the request, which makes its measured peak too large.
    private(set) var hasFreedMemory = false

    /// Creates the helper for one request, which may only use it on the thread that runs the model.
    init(
        cache: PromptCache, governor: EngineMemoryGovernor, settings: MLXProcessSettings, failure: MLXFailure,
        stopChecks: EngineStopHooks, resizeExperts: ((_ slots: Int) -> Int)?,
        onExpertsChanged: @escaping @Sendable (MemoryFacts) -> Void
    ) {
        self.cache = cache
        self.governor = governor
        self.settings = settings
        self.failure = failure
        self.stopChecks = stopChecks
        self.resizeExperts = resizeExperts
        self.onExpertsChanged = onExpertsChanged
    }

    /// Whether memory may change now. After an MLX error, the other entries may be damaged and must not reach the SSD. A stop needs its time for the newest entry.
    private var canFreeMemory: Bool { failure.message == nil && !stopChecks.isStopRequested() }

    /// Moves cold prompt caches out and then shrinks the experts, when macOS asked for memory since the last call.
    func relievePressure() {
        guard canFreeMemory, stopChecks.takeReliefRequest() else { return }
        let started: ContinuousClock.Instant = .now
        let count = cache.shed(stoppingWhen: stopChecks.isStopRequested)
        if count > 0 {
            hasFreedMemory = true
            log(
                String(
                    format: "moved %d prompt caches out of memory in %.1f s during a request", count,
                    started.duration(to: .now).secondsDouble))
        }
        shrinkExperts(by: 1, because: "because of memory pressure, during a request")
    }

    /// Makes room for `growingTokens` more tokens of an answer. The experts only shrink when moving the other conversations out is not enough.
    func makeRoom(heldTokens: Int, growingTokens: Int, hasDrafter: Bool) {
        guard canFreeMemory else { return }
        governor.makeRoomForAnswer(
            heldTokens: heldTokens, growingTokens: growingTokens, cache: cache, hasDrafter: hasDrafter,
            activeMemory: { Memory.activeMemory })
        shrinkExperts(
            by: governor.missingBytesForAnswer(
                growingTokens: growingTokens, hasDrafter: hasDrafter, activeMemory: Memory.activeMemory),
            because: "to fit a long answer")
    }

    /// Shrinks the experts by at least `missingBytes`, as far as the plan allows.
    private func shrinkExperts(by missingBytes: Int, because reason: String) {
        // A stop or an MLX error can have come while the prompt caches moved.
        guard canFreeMemory, let resizeExperts, let plan = governor.experts else { return }
        let slots = plan.shrunk(by: missingBytes)
        guard slots != plan.current else { return }
        let started: ContinuousClock.Instant = .now
        let count = resizeExperts(slots)
        guard count != plan.current else { return }
        hasFreedMemory = true
        governor.recordExperts(count)
        governor.applyBufferCacheLimit(to: settings)
        plan.logChange(to: count, because: reason, seconds: started.duration(to: .now).secondsDouble)
        onExpertsChanged(governor.facts(from: cache))
    }
}
