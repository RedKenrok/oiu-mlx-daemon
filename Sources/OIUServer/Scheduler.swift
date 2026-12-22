import Foundation
import OIUConfig
import OIUProtocol

/// Reserve the running place and all waiting places before any client receives its HTTP status.
actor Scheduler {
    /// A buffered signal lets a request send its headers without losing its place in line.
    struct Reservation: Sendable {
        fileprivate let identifier: UUID
        fileprivate let ready: AsyncStream<ContinuousClock.Instant>

        /// Count only time blocked behind another request after the client is ready for generation.
        func wait() async throws -> Double {
            let started: ContinuousClock.Instant = .now
            for await granted in ready {
                try Task.checkCancellation()
                return max(0, started.duration(to: granted).secondsDouble)
            }
            throw CancellationError()
        }
    }

    private let capacity: Int
    private var queue: [(identifier: UUID, signal: AsyncStream<ContinuousClock.Instant>.Continuation)] = []

    /// Capacity counts waiters in addition to the request at the front.
    init(capacity: Int) {
        self.capacity = capacity
    }

    /// The first reservation owns the model even while it sends the initial streaming headers.
    func admit() throws -> Reservation {
        guard queue.count <= capacity else { throw APIError.queueFull }
        let identifier = UUID()
        let (ready, signal) = AsyncStream<ContinuousClock.Instant>.makeStream()
        queue.append((identifier, signal))
        if queue.count == 1 { grantFirst() }
        return Reservation(identifier: identifier, ready: ready)
    }

    /// Acquires exclusive ownership immediately only when no request is running or waiting.
    /// Used by the model-idle timer so unloading never races an incoming generation request.
    func tryAcquireIfIdle() -> Reservation? {
        guard queue.isEmpty else { return nil }
        let identifier = UUID()
        let (ready, signal) = AsyncStream<ContinuousClock.Instant>.makeStream()
        queue.append((identifier, signal))
        grantFirst()
        return Reservation(identifier: identifier, ready: ready)
    }

    /// Cancellation and normal completion remove exactly the reservation that the request owns.
    func release(_ reservation: Reservation) {
        guard let index = queue.firstIndex(where: { $0.identifier == reservation.identifier }) else { return }
        queue.remove(at: index).signal.finish()
        if index == 0 { grantFirst() }
    }

    /// Record the handoff time so a delayed reader does not inflate the queue measurement.
    private func grantFirst() {
        queue.first?.signal.yield(.now)
    }
}
