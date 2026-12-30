import Foundation

/// How much memory the routed experts of a mixture-of-experts model may take (`expert_memory_gb`).
public enum ExpertMemory: Equatable, Sendable {
    /// All experts stay in memory, always.
    case all
    /// All experts may be in memory, and some leave it when a request or another program needs the room.
    case automatic
    /// At most this many GB, and less when a request or another program needs the room.
    case gigabytes(Double)

    /// Reads `all`, `auto` or a number above 0, or returns nil.
    public init?(_ text: String) {
        if text == "all" {
            self = .all
        } else if text == "auto" {
            self = .automatic
        } else if let number = Double(text), number.isFinite, number > 0 {
            self = .gigabytes(number)
        } else {
            return nil
        }
    }

    /// The value as the settings file holds it: `all`, `auto` or a number.
    public var settingValue: any Sendable {
        switch self {
        case .all: return "all"
        case .automatic: return "auto"
        case .gigabytes(let number): return number
        }
    }

    /// The most bytes that the experts may take, or nil when experts never leave memory.
    public var mostBytes: Int? {
        switch self {
        case .all: return nil
        case .automatic: return .max
        case .gigabytes(let number): return Int(exactly: (number * 1e9).rounded()) ?? .max
        }
    }
}

extension ExpertMemory: Codable, CustomStringConvertible {
    public var description: String { "\(settingValue)" }

    /// Reads what `encode(to:)` writes.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let text = try (try? container.decode(Double.self)).map { String($0) } ?? container.decode(String.self)
        guard let value = ExpertMemory(text) else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "not an expert memory: \(text)")
        }
        self = value
    }

    /// Writes `all`, `auto` or a number, as in the settings file.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .all: try container.encode("all")
        case .automatic: try container.encode("auto")
        case .gigabytes(let number): try container.encode(number)
        }
    }
}
