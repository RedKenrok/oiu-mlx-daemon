import Foundation
import MLX
import OIUConfig

/// Delivers the system's memory pressure events.
///
/// macOS sends a warning when memory runs short and a critical event when it
/// starts to reclaim memory by force. The handler runs on a global queue, so it
/// must hand the work on rather than block.
public final class MemoryPressureMonitor: @unchecked Sendable {
    private let source: DispatchSourceMemoryPressure

    /// Starts observing macOS memory pressure events and forwards warning/critical levels to `handler`.
    public init(handler: @escaping @Sendable (MemoryPressureLevel) -> Void) {
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: .global())
        source.setEventHandler { [unowned source] in
            let event = source.data
            if event.contains(.critical) {
                handler(.critical)
            } else if event.contains(.warning) {
                handler(.warning)
            }
        }
        source.resume()
        self.source = source
    }

    deinit {
        source.cancel()
    }
}

/// Decides whether a prompt still fits in the memory that is left, before its response starts.
public enum MemoryBudget {
    /// Room for the prefill's temporary arrays and for the estimate being low, because the
    /// sizes per token come from earlier requests and the system counters move all the time.
    public static let margin = 512 * 1024 * 1024

    /// Memory the daemon can still use under `memoryGuard`: free pages, pages macOS can drop
    /// quickly, the tier's share of other programs' active memory (excluding this daemon's own
    /// unwired footprint), and the buffers MLX keeps for reuse, minus the tier's reserve.
    /// Nil when the counters cannot be read or the guard is off.
    public static func availableBytes(memoryGuard: MemoryGuard = .balanced) -> Int? {
        guard memoryGuard != .off else { return nil }
        var statistics = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &statistics) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        let counters = Counters(
            freePages: Int(statistics.free_count), inactivePages: Int(statistics.inactive_count),
            purgeablePages: Int(statistics.purgeable_count), speculativePages: Int(statistics.speculative_count),
            activePages: Int(statistics.active_count), pageSize: Int(getpagesize()),
            mlxCacheBytes: Memory.cacheMemory, totalRAM: Int(ProcessInfo.processInfo.physicalMemory),
            daemonUnwiredBytes: currentProcessUnwiredBytes())
        return availableBytes(counters, memoryGuard: memoryGuard)
    }

    /// Reads this process's unwired physical memory (`ri_phys_footprint - ri_wired_size`).
    ///
    /// On Apple Silicon, Metal GPU buffers move from `wire_count` into `active_count` when the GPU
    /// parks or when `wire_memory = false`. Subtracting only the unwired portion avoids subtracting
    /// wired GPU memory from `active_count` while keeping the daemon's own unwired weights, prompt
    /// caches, and MLX buffer pool out of the compressible active-memory share.
    public static func currentProcessUnwiredBytes() -> Int {
        var info = rusage_info_v4()
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0)
            }
        }
        guard result == 0, info.ri_phys_footprint > info.ri_wired_size else { return 0 }
        return Int(min(info.ri_phys_footprint - info.ri_wired_size, UInt64(Int.max)))
    }

    /// The system counters that `availableBytes` reads.
    public struct Counters: Sendable {
        public var freePages: Int
        public var inactivePages: Int
        public var purgeablePages: Int
        public var speculativePages: Int
        public var activePages: Int
        public var pageSize: Int
        /// The freed buffers MLX keeps for reuse, which it gives back before it asks macOS for more.
        public var mlxCacheBytes: Int
        public var totalRAM: Int
        /// Unwired physical footprint of the daemon process (`ri_phys_footprint - ri_wired_size`)
        /// excluded from `activePages` so the daemon's own memory is not treated as compressible.
        public var daemonUnwiredBytes: Int

        /// Creates a snapshot of VM and MLX counters for `availableBytes(_:memoryGuard:)`.
        public init(
            freePages: Int, inactivePages: Int, purgeablePages: Int, speculativePages: Int,
            activePages: Int, pageSize: Int, mlxCacheBytes: Int, totalRAM: Int, daemonUnwiredBytes: Int = 0
        ) {
            self.freePages = freePages
            self.inactivePages = inactivePages
            self.purgeablePages = purgeablePages
            self.speculativePages = speculativePages
            self.activePages = activePages
            self.pageSize = pageSize
            self.mlxCacheBytes = mlxCacheBytes
            self.totalRAM = totalRAM
            self.daemonUnwiredBytes = daemonUnwiredBytes
        }
    }

    /// The memory `availableBytes` reports for `counters`.
    public static func availableBytes(_ counters: Counters, memoryGuard: MemoryGuard) -> Int {
        let pages = counters.freePages + counters.inactivePages + counters.purgeablePages + counters.speculativePages
        let daemonUnwiredPages = counters.pageSize > 0 ? counters.daemonUnwiredBytes / counters.pageSize : 0
        let otherActivePages = max(0, counters.activePages - daemonUnwiredPages)
        let reclaimable = Int(Double(otherActivePages) * memoryGuard.reclaimRatio)
        let reserve = memoryGuard.reserveBytes(totalRAM: counters.totalRAM)
        return max(0, (pages + reclaimable) * counters.pageSize + counters.mlxCacheBytes - reserve)
    }

    /// Whether `tokens` new tokens fit. Only the part of the prompt that the cache does not
    /// hold yet needs new memory, which keeps the next step of a long conversation from being
    /// refused for tokens that are in memory already.
    public static func fits(tokens: Int, bytesPerToken: Int, available: Int) -> Bool {
        fits(neededBytes: tokens * bytesPerToken, available: available)
    }

    /// Whether a planned allocation of `neededBytes` fits in `available` memory with `margin`.
    public static func fits(neededBytes: Int, available: Int) -> Bool {
        neededBytes + margin <= available
    }
}
