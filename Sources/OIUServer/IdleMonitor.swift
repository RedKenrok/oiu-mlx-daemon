import Foundation
import NIOConcurrencyHelpers
import OIUConfig

/// Counts active generation work (from admission through cache writes) and tells when the
/// daemon or loaded model has been idle long enough to unload weights or exit.
///
/// Metadata requests (`/health`, `/v1/models`, `count_tokens`, invalid requests) never call
/// `generationStarted()`, so health polling never keeps weights in memory or delays idle exit.
final class IdleMonitor: Sendable {
    private struct State {
        var active = 0
        var lastChange: ContinuousClock.Instant = .now
    }

    private let state = NIOLockedValueBox(State())

    /// Records that a generation request (or its post-request cache work) has started.
    func generationStarted() {
        state.withLockedValue {
            $0.active += 1
            $0.lastChange = .now
        }
    }

    /// Records that a generation request (or its post-request cache work) has finished.
    func generationFinished() {
        state.withLockedValue {
            $0.active = max(0, $0.active - 1)
            $0.lastChange = .now
        }
    }

    /// Whether no generation work is currently active and at least `seconds` have elapsed since the last work.
    func isIdle(for seconds: Double) -> Bool {
        state.withLockedValue { current in
            current.active == 0 && current.lastChange.duration(to: .now).secondsDouble >= seconds
        }
    }

    /// Starts the idle clock again from now, giving a grace period after startup or preload so
    /// the connection that woke launchd is not cut off before it is accepted.
    func restart() {
        state.withLockedValue { $0.lastChange = .now }
    }

    /// Returns once no generation work has been active for `seconds`, or when the task is cancelled.
    func waitUntilIdle(for seconds: Double) async {
        while !Task.isCancelled {
            let (active, lastChange) = state.withLockedValue { ($0.active, $0.lastChange) }
            let idle = lastChange.duration(to: .now).secondsDouble
            if active == 0, idle >= seconds { return }
            // While generation is active, the earliest possible idle expiry is a full window away.
            let wait = active == 0 ? seconds - idle : seconds
            try? await Task.sleep(for: .seconds(max(wait, 0.05)))
        }
    }
}

/// Controls macOS background priority (`PRIO_DARWIN_BG`) so an idle daemon that only answers
/// metadata or waits for its exit does not claim full CPU and disk priority, while an admitted
/// generation immediately restores interactive priority before loading weights or reading prompts.
final class ProcessPriorityController: Sendable {
    private struct State {
        var activeGenerations = 0
        var inBackground = false
        var enabled = false
    }

    private let state = NIOLockedValueBox(State())
    private let applyPriority: @Sendable (Bool) -> Void

    /// Creates a controller that toggles `PRIO_DARWIN_BG` via `setpriority` (injectable for tests).
    init(applyPriority: @escaping @Sendable (Bool) -> Void = ProcessPriorityController.setDarwinBackground) {
        self.applyPriority = applyPriority
    }

    /// Applies `PRIO_DARWIN_BG` when `background` is true, or clears it to 0 when false.
    static func setDarwinBackground(_ background: Bool) {
        _ = setpriority(PRIO_DARWIN_PROCESS, 0, background ? PRIO_DARWIN_BG : 0)
    }

    /// Reads whether this process is currently marked with `PRIO_DARWIN_BG`.
    /// On macOS, `getpriority(PRIO_DARWIN_PROCESS, 0)` returns 1 when background state is active and 0 otherwise.
    static func isDarwinBackground() -> Bool {
        errno = 0
        let value = getpriority(PRIO_DARWIN_PROCESS, 0)
        return errno == 0 && value != 0
    }

    /// Enables idle background lowering (entering background immediately if no generation is active).
    func enable() {
        let shouldEnter = state.withLockedValue { current -> Bool in
            current.enabled = true
            guard current.activeGenerations == 0, !current.inBackground else { return false }
            current.inBackground = true
            return true
        }
        if shouldEnter { applyPriority(true) }
    }

    /// Disables background lowering and restores normal priority, for daemon shutdown or cleanup.
    func disableAndRestore() {
        let shouldRestore = state.withLockedValue { current -> Bool in
            current.enabled = false
            guard current.inBackground else { return false }
            current.inBackground = false
            return true
        }
        if shouldRestore { applyPriority(false) }
    }

    /// Marks a generation as admitted, clearing `PRIO_DARWIN_BG` immediately before model load.
    func generationAdmitted() {
        let shouldRestore = state.withLockedValue { current -> Bool in
            current.activeGenerations += 1
            guard current.inBackground else { return false }
            current.inBackground = false
            return true
        }
        if shouldRestore { applyPriority(false) }
    }

    /// Marks a generation as completed, re-entering `PRIO_DARWIN_BG` once no generations remain.
    func generationCompleted() {
        let shouldEnter = state.withLockedValue { current -> Bool in
            current.activeGenerations = max(0, current.activeGenerations - 1)
            guard current.enabled, current.activeGenerations == 0, !current.inBackground else { return false }
            current.inBackground = true
            return true
        }
        if shouldEnter { applyPriority(true) }
    }
}
