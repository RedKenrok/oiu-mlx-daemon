import Foundation

/// An amount of memory or disk space in a setting, such as `5GB` or `512MB`.
///
/// 1 GB is 1,000,000,000 bytes, as macOS and the makers of disks count.
public struct ByteSize: Hashable, Sendable {
    /// The size in bytes, which is never negative.
    public let bytes: Int

    /// No space at all, which turns a cache off.
    public static let zero = ByteSize(bytes: 0)

    private static let bytesPerMegabyte = 1_000_000
    private static let bytesPerGigabyte = 1_000_000_000
    /// Up to here a `Double` holds every whole number of bytes, and a sum of such sizes still fits in an `Int`.
    private static let mostBytes = 1 << 53

    /// Creates a size, where a negative number counts as 0.
    public init(bytes: Int) {
        self.bytes = max(0, bytes)
    }

    /// Creates a size of `count` MB.
    public static func megabytes(_ count: Int) -> ByteSize { ByteSize(bytes: count * bytesPerMegabyte) }

    /// Creates a size of `count` GB.
    public static func gigabytes(_ count: Int) -> ByteSize { ByteSize(bytes: count * bytesPerGigabyte) }

    /// Reads a number with the unit MB or GB in any case, with or without a space between them. A number without a unit is in GB.
    ///
    /// Returns nil for any other text, a negative number, and a size above 9 million GB.
    public init?(_ text: String) {
        guard let match = text.wholeMatch(of: /\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)\s*/),
            let number = Double(match.1)
        else { return nil }
        let bytesPerUnit: Int
        switch match.2.lowercased() {
        case "mb": bytesPerUnit = Self.bytesPerMegabyte
        case "gb", "": bytesPerUnit = Self.bytesPerGigabyte
        default: return nil
        }
        let bytes = (number * Double(bytesPerUnit)).rounded()
        guard bytes <= Double(Self.mostBytes) else { return nil }
        self.bytes = Int(bytes)
    }
}

extension ByteSize: CustomStringConvertible {
    /// The size as the settings file holds it: in MB below 1 GB, and otherwise in GB. `init(_:)` reads it back as the same size.
    public var description: String {
        if bytes > 0, bytes < Self.bytesPerGigabyte {
            return Self.decimal(bytes, per: Self.bytesPerMegabyte) + "MB"
        }
        return Self.decimal(bytes, per: Self.bytesPerGigabyte) + "GB"
    }

    /// Writes `bytes / unit` with only the decimals that it needs, where `unit` is a power of ten.
    private static func decimal(_ bytes: Int, per unit: Int) -> String {
        let rest = bytes % unit
        guard rest > 0 else { return String(bytes / unit) }
        // The leading 1 keeps the zeros in front of the decimals, and is cut off again.
        var decimals = String(unit + rest).dropFirst()
        while decimals.last == "0" { decimals.removeLast() }
        return "\(bytes / unit).\(decimals)"
    }
}
