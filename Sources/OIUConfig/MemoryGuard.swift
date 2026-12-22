import Foundation

/// The levels of the system's memory pressure events that the daemon acts on.
public enum MemoryPressureLevel: String, Sendable {
    case warning
    case critical
}

/// What the daemon does on one memory pressure event.
public enum MemoryPressureReaction: Equatable, Sendable {
    case ignore
    /// Move the cold prompt caches out of memory.
    case shed
    /// Stop after the current token, write the latest cache and exit.
    case exit
}

/// How much memory pressure the daemon accepts, after oMLX's `memory_guard_tier`.
///
/// A tier sets the memory that stays free for macOS and other programs, the share of other
/// programs' active memory the daemon may push into the compressor, and what it does on
/// the system's pressure events. macOS compresses memory two to three times, so half of
/// the active memory can go to the compressor without swapping.
public enum MemoryGuard: String, Sendable, CaseIterable {
    /// For a Mac that also runs heavy programs: a large reserve, and nothing is compressed.
    case safe
    /// The default: a few GB stay free, and a quarter of active memory may be compressed.
    case balanced
    /// For a Mac that mostly runs the model: a small reserve, half of active memory may be
    /// compressed, warnings are ignored, and critical pressure only frees cold caches.
    case aggressive
    /// No admission check and no reaction to pressure events. macOS decides alone.
    case off

    /// Memory that stays free for macOS and other programs: a share of the RAM, within limits.
    public func reserveBytes(totalRAM: Int) -> Int {
        let gigabyte = 1 << 30
        let (share, low, high): (Double, Int, Int) =
            switch self {
            // Each tier keeps less than the one before it at every size of RAM, because its share,
            // its lowest and its highest reserve are all below those of the stricter tier. The
            // highest reserve stops the share from growing past what macOS needs on a large Mac.
            case .safe: (0.15, 2 * gigabyte, 12 * gigabyte)
            case .balanced: (0.10, 3 * gigabyte / 2, 6 * gigabyte)
            case .aggressive: (0.05, gigabyte, 3 * gigabyte)
            case .off: (0, 0, 0)
            }
        return min(high, max(low, Int(Double(totalRAM) * share)))
    }

    /// The share of other programs' active memory that may go to the compressor.
    public var reclaimRatio: Double {
        switch self {
        case .safe, .off: 0
        case .balanced: 0.25
        case .aggressive: 0.5
        }
    }

    /// What the daemon does on a pressure event. A daemon started by hand never exits on its own,
    /// so it frees caches where a launchd daemon would exit.
    public func reaction(to level: MemoryPressureLevel, underLaunchd: Bool) -> MemoryPressureReaction {
        switch (self, level) {
        case (.off, _), (.aggressive, .warning): .ignore
        case (.aggressive, .critical), (_, .warning): .shed
        case (_, .critical): underLaunchd ? .exit : .shed
        }
    }
}
