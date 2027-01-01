import Foundation

/// How much memory the routed experts of a mixture-of-experts model may take (`expert_memory`).
public enum ExpertMemory: Equatable, Sendable {
    /// All experts stay in memory, always.
    case all
    /// All experts may be in memory, and some leave it when a request or another program needs the room.
    case automatic
    /// At most this much, and less when a request or another program needs the room.
    case atMost(ByteSize)

    /// Reads `all`, `auto` or a size above 0, or returns nil.
    public init?(_ text: String) {
        if text == "all" {
            self = .all
        } else if text == "auto" {
            self = .automatic
        } else if let size = ByteSize(text), size != .zero {
            self = .atMost(size)
        } else {
            return nil
        }
    }

    /// The most bytes that the experts may take, or nil when experts never leave memory.
    public var mostBytes: Int? {
        switch self {
        case .all: return nil
        case .automatic: return .max
        case .atMost(let size): return size.bytes
        }
    }
}

extension ExpertMemory: Codable, CustomStringConvertible {
    /// The value as the settings file holds it: `all`, `auto` or a size.
    public var description: String {
        switch self {
        case .all: return "all"
        case .automatic: return "auto"
        case .atMost(let size): return size.description
        }
    }

    /// Reads what `encode(to:)` writes, and a plain number of GB, which older calibration records hold.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let text = try (try? container.decode(Double.self)).map { String($0) } ?? container.decode(String.self)
        guard let value = ExpertMemory(text) else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "not an expert memory: \(text)")
        }
        self = value
    }

    /// Writes `all`, `auto` or a size, as in the settings file.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(description)
    }
}
