import Foundation

/// A length of time in a setting, such as `90s`, `10m` or `1h`.
public struct TimeSpan: Hashable, Sendable {
    /// The time in whole seconds, which is never negative.
    public let seconds: Int

    /// No time at all, which turns a timer off.
    public static let zero = TimeSpan(seconds: 0)

    /// The timers count in nanoseconds, so a longer time would overflow them.
    private static let mostSeconds = Int.max / 1_000_000_000

    /// Creates a time, where a negative number counts as 0.
    public init(seconds: Int) {
        self.seconds = max(0, seconds)
    }

    /// Reads a whole number with the unit s, m or h in any case, with or without a space between them. A number without a unit is in seconds.
    ///
    /// Returns nil for any other text, a negative number, and a time above 292 years.
    public init?(_ text: String) {
        guard let match = text.wholeMatch(of: /\s*([0-9]+)\s*([A-Za-z]*)\s*/), let number = Int(match.1) else {
            return nil
        }
        let secondsPerUnit: Int
        switch match.2.lowercased() {
        case "s", "": secondsPerUnit = 1
        case "m": secondsPerUnit = 60
        case "h": secondsPerUnit = 3600
        default: return nil
        }
        guard number <= Self.mostSeconds / secondsPerUnit else { return nil }
        seconds = number * secondsPerUnit
    }

    /// The same time for the clocks of Swift.
    public var duration: Duration { .seconds(seconds) }
}

extension TimeSpan: Comparable {
    /// Orders times from short to long.
    public static func < (left: TimeSpan, right: TimeSpan) -> Bool { left.seconds < right.seconds }
}

extension TimeSpan: CustomStringConvertible {
    /// The time as the settings file holds it, in the largest unit that gives a whole number. `init(_:)` reads it back as the same time.
    public var description: String {
        if seconds > 0, seconds.isMultiple(of: 3600) { return "\(seconds / 3600)h" }
        if seconds > 0, seconds.isMultiple(of: 60) { return "\(seconds / 60)m" }
        return "\(seconds)s"
    }
}
