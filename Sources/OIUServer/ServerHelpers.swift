import CryptoKit
import Darwin
import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOHTTP1
import NIOPosix
import OIUConfig

/// Transfers the remaining HTTP inbound iterator into the single disconnect-watcher task.
final class RequestPartsBox: @unchecked Sendable {
    var iterator: NIOAsyncChannelInboundStream<HTTPServerRequestPart>.AsyncIterator

    /// Wraps an inbound request part iterator after the request body has been read.
    init(_ iterator: NIOAsyncChannelInboundStream<HTTPServerRequestPart>.AsyncIterator) {
        self.iterator = iterator
    }
}

/// Keeps a listener alive when macOS refuses to set up one accepted connection or hits a
/// transient accept error (`ECONNABORTED`, `ECONNRESET`, `EMFILE`, `ENFILE`, etc.).
///
/// SwiftNIO reports accept errors down the listener pipeline, and the listener's async stream
/// ends on any unhandled error, which would stop the whole server. Transient errors are logged
/// and dropped here; `EMFILE`/`ENFILE` briefly pauses `autoRead` so the event loop does not spin.
final class AcceptErrorFilter: ChannelInboundHandler, Sendable {
    typealias InboundIn = Channel

    /// Non-blocking backoff pause on `EMFILE` / `ENFILE` before re-enabling `autoRead`.
    let emfileBackoff: TimeAmount
    /// Optional observer invoked with `true` when reading pauses on `EMFILE` and `false` when it resumes.
    let onPause: (@Sendable (Bool) -> Void)?

    /// Creates an accept error filter with configurable `EMFILE` backoff duration.
    init(emfileBackoff: TimeAmount = .milliseconds(100), onPause: (@Sendable (Bool) -> Void)? = nil) {
        self.emfileBackoff = emfileBackoff
        self.onPause = onPause
    }

    /// Drops transient accept errors and temporarily pauses reading on file-descriptor exhaustion.
    func errorCaught(context: ChannelHandlerContext, error: Error) {
        if error is NIOFcntlFailedError {
            log("dropped a connection that the client closed before it was accepted")
            return
        }
        if let ioError = error as? IOError {
            let code = ioError.errnoCode
            if code == EMFILE || code == ENFILE {
                log("accept paused briefly: file descriptor limit reached (\(ioError.description))")
                let channel = context.channel
                let onPause = self.onPause
                _ = channel.setOption(.autoRead, value: false)
                onPause?(true)
                _ = context.eventLoop.scheduleTask(in: emfileBackoff) {
                    _ = channel.setOption(.autoRead, value: true)
                    onPause?(false)
                }
                return
            }
            let transient: Set<Int32> = [
                ECONNABORTED, ECONNRESET, EPIPE, EPROTO, ENETDOWN, EHOSTUNREACH, ENETUNREACH,
                EWOULDBLOCK, EAGAIN, EINTR,
            ]
            if transient.contains(code) {
                log("dropped a transient accept error: \(ioError.description)")
                return
            }
        }
        context.fireErrorCaught(error)
    }
}

/// Shared byte budget capping total in-flight HTTP request bodies across all connections before
/// preparation replaces the raw body with a parsed and rendered prompt.
actor BodyByteBudget {
    let limit: Int
    private(set) var used = 0
    private(set) var peakUsed = 0
    private var waiters: [(id: UUID, bytes: Int, continuation: CheckedContinuation<Void, Error>)] = []

    /// Creates a shared byte budget with maximum capacity `limit`.
    init(limit: Int) {
        self.limit = max(1, limit)
    }

    /// Reserves `bytes` from the budget, waiting in FIFO order until room is free or `deadline` expires.
    func reserve(_ bytes: Int, until deadline: ContinuousClock.Instant? = nil) async throws {
        guard bytes > 0 else { return }
        let charge = min(bytes, limit)
        if waiters.isEmpty, used + charge <= limit {
            used += charge
            if used > peakUsed { peakUsed = used }
            return
        }
        let id = UUID()
        let timeoutTask: Task<Void, Never>?
        if let deadline {
            timeoutTask = Task {
                let remaining = ContinuousClock.now.duration(to: deadline)
                if remaining > .zero {
                    try? await Task.sleep(for: remaining)
                }
                guard !Task.isCancelled else { return }
                await self.cancelWaiter(id)
            }
        } else {
            timeoutTask = nil
        }
        defer { timeoutTask?.cancel() }
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                if waiters.isEmpty, used + charge <= limit {
                    used += charge
                    if used > peakUsed { peakUsed = used }
                    continuation.resume()
                } else {
                    waiters.append((id: id, bytes: charge, continuation: continuation))
                }
            }
        } onCancel: {
            Task { await self.cancelWaiter(id) }
        }
    }

    /// Releases `bytes` back to the budget and wakes waiting requests in FIFO order.
    func release(_ bytes: Int) {
        guard bytes > 0 else { return }
        used = max(0, used - bytes)
        while let next = waiters.first, used + next.bytes <= limit {
            waiters.removeFirst()
            used += next.bytes
            if used > peakUsed { peakUsed = used }
            next.continuation.resume()
        }
    }

    /// Removes and cancels a single waiter that timed out or was cancelled.
    private func cancelWaiter(_ id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        let removed = waiters.remove(at: index)
        removed.continuation.resume(throwing: CancellationError())
        // Removing the head waiter may allow a smaller waiter behind it to proceed.
        while let next = waiters.first, used + next.bytes <= limit {
            waiters.removeFirst()
            used += next.bytes
            if used > peakUsed { peakUsed = used }
            next.continuation.resume()
        }
    }
}

/// Tracks bytes reserved by one HTTP request from `BodyByteBudget` and guarantees idempotent release.
final class BodyBudgetLease: Sendable {
    let budget: BodyByteBudget
    private let held = NIOLockedValueBox(0)

    /// Creates an empty lease against `budget`.
    init(budget: BodyByteBudget) {
        self.budget = budget
    }

    /// Bytes currently held by this lease.
    var reservedBytes: Int { held.withLockedValue { $0 } }

    /// Reserves `bytes` more from `budget` up to `deadline`.
    func reserve(_ bytes: Int, until deadline: ContinuousClock.Instant? = nil) async throws {
        guard bytes > 0 else { return }
        try await budget.reserve(bytes, until: deadline)
        let charge = min(bytes, budget.limit)
        held.withLockedValue { $0 += charge }
    }

    /// Releases all bytes held by this lease exactly once.
    func releaseAll() async {
        let amount = held.withLockedValue { current -> Int in
            let previous = current
            current = 0
            return previous
        }
        if amount > 0 {
            await budget.release(amount)
        }
    }
}

/// Closes incoming TCP connections before the TLS handshake when the peer's source IP address
/// falls outside the configured listener access mode (`lan`, `tailscale`, or `loopback`).
final class PeerFilterHandler: ChannelInboundHandler, Sendable {
    typealias InboundIn = ByteBuffer
    typealias InboundOut = ByteBuffer

    let mode: NetworkAddressResolver.PeerAccessMode
    let onRefused: (@Sendable () -> Void)?

    /// Creates a peer-address filter handler for `mode`.
    init(mode: NetworkAddressResolver.PeerAccessMode, onRefused: (@Sendable () -> Void)? = nil) {
        self.mode = mode
        self.onRefused = onRefused
    }

    /// Checks `remoteAddress` as soon as the TCP socket becomes active, closing disallowed peers before TLS.
    func channelActive(context: ChannelHandlerContext) {
        if let peerIP = context.channel.remoteAddress?.ipAddress,
            !NetworkAddressResolver.isPeerAllowed(peerIP, mode: mode)
        {
            onRefused?()
            context.close(promise: nil)
            return
        }
        context.fireChannelActive()
    }
}

/// Limits how many connections prepare (parse, render, and tokenize) prompts concurrently,
/// charging large request bodies one slot per 32 MiB so concurrent large uploads cannot fill memory.
actor PreparationLimiter {
    let limit: Int
    private var active = 0
    private var waiters: [(slots: Int, continuation: CheckedContinuation<Void, Never>)] = []

    /// Creates a limiter allowing at most `limit` concurrent preparation slots.
    init(limit: Int) {
        self.limit = max(limit, 1)
    }

    /// Computes how many preparation slots a request body of `bytes` consumes (1 slot per 32 MiB).
    static func slots(forBodyBytes bytes: Int) -> Int {
        guard bytes > 0 else { return 1 }
        return max(1, (bytes + Server.bodyLimit - 1) / Server.bodyLimit)
    }

    /// Runs `operation` once one preparation slot is available, releasing the slot on completion.
    func withSlot<T: Sendable>(_ operation: () async throws -> T) async throws -> T {
        try await withSlots(1, operation)
    }

    /// Runs `operation` once `requestedSlots` (clamped to `limit`) are available, releasing them on completion.
    func withSlots<T: Sendable>(_ requestedSlots: Int, _ operation: () async throws -> T) async throws -> T {
        let needed = min(max(requestedSlots, 1), limit)
        await acquire(slots: needed)
        defer { release(slots: needed) }
        return try await operation()
    }

    /// Acquires `slots` preparation slots in FIFO order, suspending if not enough room is free.
    private func acquire(slots: Int) async {
        if waiters.isEmpty, active + slots <= limit {
            active += slots
            return
        }
        await withCheckedContinuation { continuation in
            if waiters.isEmpty, active + slots <= limit {
                active += slots
                continuation.resume()
            } else {
                waiters.append((slots: slots, continuation: continuation))
            }
        }
    }

    /// Releases `slots` back to the limiter and wakes waiting connections in FIFO order.
    private func release(slots: Int) {
        active = max(0, active - slots)
        while let first = waiters.first, active + first.slots <= limit {
            waiters.removeFirst()
            active += first.slots
            first.continuation.resume()
        }
    }
}

/// Compares two byte strings via their fixed-size SHA-256 digests in constant time,
/// so neither the content nor the length of the API key leaks through timing.
func constantTimeEqual(_ left: [UInt8], _ right: [UInt8]) -> Bool {
    let leftDigest = Array(SHA256.hash(data: left))
    let rightDigest = Array(SHA256.hash(data: right))
    var difference: UInt8 = 0
    for index in 0..<leftDigest.count {
        difference |= leftDigest[index] ^ rightDigest[index]
    }
    return difference == 0
}
