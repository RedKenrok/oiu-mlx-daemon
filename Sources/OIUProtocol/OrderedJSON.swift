import Foundation

/// A Foundation-only insertion-ordered dictionary mapping JSON object keys to `OrderedJSON` values.
///
/// Chat templates print tool schemas with `tojson`, so preserving object key order keeps prompts
/// identical to Python `json.loads`. Updating an existing key replaces its value in place at the
/// first position where the key appeared, matching Python's dictionary semantics.
public struct OrderedObject: Equatable, Sendable, Sequence, ExpressibleByDictionaryLiteral {
    private var entries: [(String, OrderedJSON)] = []
    private var indices: [String: Int] = [:]

    /// Creates an empty ordered JSON object.
    public init() {}

    /// Creates an ordered JSON object from a sequence of key-value pairs, overwriting duplicate keys in place.
    public init(uniqueKeysWithValues pairs: some Sequence<(String, OrderedJSON)>) {
        for (key, value) in pairs {
            self[key] = value
        }
    }

    /// Creates an ordered JSON object from a dictionary literal.
    public init(dictionaryLiteral elements: (String, OrderedJSON)...) {
        self.init(uniqueKeysWithValues: elements)
    }

    /// All keys in insertion order.
    public var keys: [String] { entries.map(\.0) }

    /// All values in insertion order.
    public var values: [OrderedJSON] { entries.map(\.1) }

    /// Number of key-value pairs.
    public var count: Int { entries.count }

    /// Whether the object contains no keys.
    public var isEmpty: Bool { entries.isEmpty }

    /// Accesses or updates the value stored for `key`, preserving first-seen key order on update.
    public subscript(key: String) -> OrderedJSON? {
        get {
            guard let index = indices[key] else { return nil }
            return entries[index].1
        }
        set {
            if let value = newValue {
                if let index = indices[key] {
                    entries[index].1 = value
                } else {
                    indices[key] = entries.count
                    entries.append((key, value))
                }
            } else {
                _ = removeValue(forKey: key)
            }
        }
    }

    /// Removes the entry for `key`, returning its previous value if present.
    @discardableResult
    public mutating func removeValue(forKey key: String) -> OrderedJSON? {
        guard let index = indices.removeValue(forKey: key) else { return nil }
        let removed = entries.remove(at: index).1
        for position in index..<entries.count {
            indices[entries[position].0] = position
        }
        return removed
    }

    /// Merges key-value pairs from `other` into this object, combining duplicate keys with `combine`.
    public mutating func merge(
        _ other: OrderedObject, uniquingKeysWith combine: (OrderedJSON, OrderedJSON) -> OrderedJSON
    ) {
        for (key, value) in other {
            if let existing = self[key] {
                self[key] = combine(existing, value)
            } else {
                self[key] = value
            }
        }
    }

    /// Iterates key-value pairs in insertion order.
    public func makeIterator() -> IndexingIterator<[(String, OrderedJSON)]> {
        entries.makeIterator()
    }

    /// Two ordered objects are equal when they have identical key-value pairs in the same order.
    public static func == (lhs: OrderedObject, rhs: OrderedObject) -> Bool {
        guard lhs.entries.count == rhs.entries.count else { return false }
        for (left, right) in zip(lhs.entries, rhs.entries) {
            if left.0 != right.0 || left.1 != right.1 { return false }
        }
        return true
    }
}

/// A JSON value that keeps the key order of objects.
///
/// Chat templates print tool schemas with tojson, so the key order of a request
/// ends up in the prompt. Python keeps that order, and Foundation's
/// JSONSerialization does not. Keeping it makes the prompt identical to what
/// transformers renders, token for token (docs/technical/correctness.md says how to check it).
public enum OrderedJSON: Equatable, Sendable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([OrderedJSON])
    case object(OrderedObject)

    /// Reads the value for `key` when this JSON value is an object.
    public subscript(key: String) -> OrderedJSON? {
        if case .object(let object) = self { return object[key] }
        return nil
    }

    /// Returns the string payload when this value is `.string`.
    public var string: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    /// Returns the integer payload when this value is `.int` or an exact whole-number `.double`.
    public var int: Int? {
        switch self {
        case .int(let value): return value
        case .double(let value) where value == value.rounded(): return Int(exactly: value)
        default: return nil
        }
    }

    /// Returns the floating-point value when this value is `.int` or `.double`.
    public var double: Double? {
        switch self {
        case .int(let value): return Double(value)
        case .double(let value): return value
        default: return nil
        }
    }

    /// Returns the boolean payload when this value is `.bool`.
    public var bool: Bool? {
        if case .bool(let value) = self { return value }
        return nil
    }

    /// Returns the element array when this value is `.array`.
    public var array: [OrderedJSON]? {
        if case .array(let value) = self { return value }
        return nil
    }

    /// Returns the ordered key-value mapping when this value is `.object`.
    public var object: OrderedObject? {
        if case .object(let value) = self { return value }
        return nil
    }

    /// The value as plain Swift types, for APIs that take dictionaries. Order does not matter
    /// there: the tool call parser only reads parameter types from the schema.
    public var plainValue: any Sendable {
        switch self {
        case .null: return String?.none
        case .bool(let value): return value
        case .int(let value): return value
        case .double(let value): return value
        case .string(let value): return value
        case .array(let values): return values.map(\.plainValue)
        case .object(let object):
            return Dictionary(uniqueKeysWithValues: object.map { ($0.0, $0.1.plainValue) })
        }
    }

    /// Compact JSON text, without spaces, in the stored key order.
    public var serialized: String {
        var output = ""
        write(to: &output)
        return output
    }

    /// Serializes this value into `output` in stored key order.
    private func write(to output: inout String) {
        switch self {
        case .null: output += "null"
        case .bool(let value): output += value ? "true" : "false"
        case .int(let value): output += String(value)
        case .double(let value):
            output += value.isFinite ? String(value) : "null"
        case .string(let value): OrderedJSON.writeString(value, to: &output)
        case .array(let values):
            output += "["
            for (index, value) in values.enumerated() {
                if index > 0 { output += "," }
                value.write(to: &output)
            }
            output += "]"
        case .object(let object):
            output += "{"
            for (index, (key, value)) in object.enumerated() {
                if index > 0 { output += "," }
                OrderedJSON.writeString(key, to: &output)
                output += ":"
                value.write(to: &output)
            }
            output += "}"
        }
    }

    /// Escapes and quotes a JSON string into `output`.
    private static func writeString(_ value: String, to output: inout String) {
        output += "\""
        for scalar in value.unicodeScalars {
            switch scalar {
            case "\"": output += "\\\""
            case "\\": output += "\\\\"
            case "\n": output += "\\n"
            case "\r": output += "\\r"
            case "\t": output += "\\t"
            case _ where scalar.value < 0x20:
                output += String(format: "\\u%04x", scalar.value)
            default: output.unicodeScalars.append(scalar)
            }
        }
        output += "\""
    }
}

extension OrderedJSON: ExpressibleByStringLiteral, ExpressibleByIntegerLiteral, ExpressibleByDictionaryLiteral {
    /// Creates a JSON string literal.
    public init(stringLiteral value: String) { self = .string(value) }
    /// Creates a JSON integer literal.
    public init(integerLiteral value: Int) { self = .int(value) }
    /// Creates a JSON object literal preserving key order.
    public init(dictionaryLiteral elements: (String, OrderedJSON)...) {
        self = .object(OrderedObject(uniqueKeysWithValues: elements))
    }
}

// MARK: - Parsing

/// Error thrown when JSON input is malformed, too deeply nested, or overflows 64-bit integers.
public struct JSONParseError: Error, CustomStringConvertible {
    public let description: String

    /// Creates a parse error with `description`.
    public init(description: String) {
        self.description = description
    }
}

extension OrderedJSON {
    /// Parses JSON text directly from `data` without copying its bytes. Nesting deeper than 128
    /// levels is refused, so a hostile request cannot overflow Swift concurrency thread stacks.
    /// Real requests nest far less: a tool schema rarely goes past 10 levels.
    public static func parse(_ data: Data) throws -> OrderedJSON {
        try data.withUnsafeBytes { rawBuffer in
            let bytes = rawBuffer.bindMemory(to: UInt8.self)
            var parser = Parser(bytes: bytes)
            let value = try parser.parseValue(depth: 0)
            parser.skipWhitespace()
            guard parser.index == bytes.count else { throw parser.error("unexpected data after the value") }
            return value
        }
    }

    /// Parses UTF-8 JSON text from a Swift `String`.
    public static func parse(_ text: String) throws -> OrderedJSON {
        try parse(Data(text.utf8))
    }

    /// Zero-copy recursive-descent byte parser preserving JSON object key order and enforcing
    /// RFC 8259 number syntax.
    private struct Parser {
        let bytes: UnsafeBufferPointer<UInt8>
        var index = 0

        /// Builds a parse error anchored at the current byte index.
        func error(_ message: String) -> JSONParseError {
            JSONParseError(description: "invalid JSON: \(message) at byte \(index)")
        }

        /// Advances past JSON whitespace bytes (` `, `\n`, `\r`, `\t`).
        @inline(__always)
        mutating func skipWhitespace() {
            let count = bytes.count
            while index < count {
                switch bytes[index] {
                case 0x20, 0x0A, 0x0D, 0x09:
                    index += 1
                default:
                    return
                }
            }
        }

        /// Consumes the exact UTF-8 bytes of `literal` or throws.
        @inline(__always)
        mutating func expect(_ literal: StaticString) throws {
            let length = literal.utf8CodeUnitCount
            guard index + length <= bytes.count else { throw error("expected \(literal)") }
            let start = literal.utf8Start
            for offset in 0..<length {
                guard bytes[index + offset] == start[offset] else { throw error("expected \(literal)") }
            }
            index += length
        }

        /// Returns the next byte without consuming it.
        @inline(__always)
        func peek() throws -> UInt8 {
            guard index < bytes.count else { throw error("unexpected end") }
            return bytes[index]
        }

        /// Parses one JSON value up to the maximum nesting depth.
        mutating func parseValue(depth: Int) throws -> OrderedJSON {
            guard depth < 128 else { throw error("nesting too deep") }
            skipWhitespace()
            switch try peek() {
            case UInt8(ascii: "{"):
                index += 1
                var object = OrderedObject()
                skipWhitespace()
                if try peek() == UInt8(ascii: "}") {
                    index += 1
                    return .object(object)
                }
                while true {
                    skipWhitespace()
                    let key = try parseString()
                    skipWhitespace()
                    guard try peek() == UInt8(ascii: ":") else { throw error("expected :") }
                    index += 1
                    object[key] = try parseValue(depth: depth + 1)
                    skipWhitespace()
                    let next = try peek()
                    index += 1
                    if next == UInt8(ascii: ",") { continue }
                    guard next == UInt8(ascii: "}") else { throw error("expected , or }") }
                    return .object(object)
                }
            case UInt8(ascii: "["):
                index += 1
                var array = [OrderedJSON]()
                skipWhitespace()
                if try peek() == UInt8(ascii: "]") {
                    index += 1
                    return .array(array)
                }
                while true {
                    array.append(try parseValue(depth: depth + 1))
                    skipWhitespace()
                    let next = try peek()
                    index += 1
                    if next == UInt8(ascii: ",") { continue }
                    guard next == UInt8(ascii: "]") else { throw error("expected , or ]") }
                    return .array(array)
                }
            case UInt8(ascii: "\""):
                return .string(try parseString())
            case UInt8(ascii: "t"):
                try expect("true")
                return .bool(true)
            case UInt8(ascii: "f"):
                try expect("false")
                return .bool(false)
            case UInt8(ascii: "n"):
                try expect("null")
                return .null
            default:
                return try parseNumber()
            }
        }

        /// Parses a strict RFC 8259 JSON number (rejecting leading `+`, leading zeros like `01`,
        /// trailing `.`, or empty exponents), keeping signed 64-bit integers exact.
        mutating func parseNumber() throws -> OrderedJSON {
            let start = index
            let count = bytes.count
            guard start < count else { throw error("bad number") }

            var negative = false
            if bytes[index] == UInt8(ascii: "-") {
                negative = true
                index += 1
                guard index < count else { throw error("bad number") }
            }

            let firstDigit = bytes[index]
            var intValue: Int = 0
            var intOverflow = false
            if firstDigit == UInt8(ascii: "0") {
                index += 1
                // RFC 8259 forbids leading zeros such as `01` or `-01`.
                if index < count, bytes[index] >= UInt8(ascii: "0"), bytes[index] <= UInt8(ascii: "9") {
                    throw error("bad number")
                }
            } else if firstDigit >= UInt8(ascii: "1"), firstDigit <= UInt8(ascii: "9") {
                while index < count {
                    let byte = bytes[index]
                    guard byte >= UInt8(ascii: "0"), byte <= UInt8(ascii: "9") else { break }
                    let digit = Int(byte - UInt8(ascii: "0"))
                    if !intOverflow {
                        let (multiplied, mOverflow) = intValue.multipliedReportingOverflow(by: 10)
                        let (summed, aOverflow) =
                            negative
                            ? multiplied.subtractingReportingOverflow(digit)
                            : multiplied.addingReportingOverflow(digit)
                        if mOverflow || aOverflow {
                            intOverflow = true
                        } else {
                            intValue = summed
                        }
                    }
                    index += 1
                }
            } else {
                throw error("bad number")
            }

            var isFloat = false
            if index < count, bytes[index] == UInt8(ascii: ".") {
                isFloat = true
                index += 1
                let fracStart = index
                while index < count, bytes[index] >= UInt8(ascii: "0"), bytes[index] <= UInt8(ascii: "9") {
                    index += 1
                }
                guard index > fracStart else { throw error("bad number") }
            }

            if index < count, bytes[index] == UInt8(ascii: "e") || bytes[index] == UInt8(ascii: "E") {
                isFloat = true
                index += 1
                if index < count, bytes[index] == UInt8(ascii: "+") || bytes[index] == UInt8(ascii: "-") {
                    index += 1
                }
                let expStart = index
                while index < count, bytes[index] >= UInt8(ascii: "0"), bytes[index] <= UInt8(ascii: "9") {
                    index += 1
                }
                guard index > expStart else { throw error("bad number") }
            }

            if !isFloat {
                // Reject integers outside signed 64-bit range instead of silently losing precision in Double.
                guard !intOverflow else { throw error("integer out of 64-bit range") }
                return .int(intValue)
            }
            let text = String(decoding: UnsafeBufferPointer(rebasing: bytes[start..<index]), as: UTF8.self)
            guard let double = Double(text), double.isFinite else { throw error("bad number") }
            return .double(double)
        }

        /// Parses four hexadecimal digits of a `\uXXXX` escape without allocating a `String`.
        @inline(__always)
        mutating func parseHex4() throws -> UInt32 {
            guard index + 4 <= bytes.count else { throw error("bad \\u escape") }
            var value: UInt32 = 0
            for offset in 0..<4 {
                let byte = bytes[index + offset]
                let digit: UInt32
                switch byte {
                case UInt8(ascii: "0")...UInt8(ascii: "9"): digit = UInt32(byte - UInt8(ascii: "0"))
                case UInt8(ascii: "a")...UInt8(ascii: "f"): digit = UInt32(byte - UInt8(ascii: "a")) + 10
                case UInt8(ascii: "A")...UInt8(ascii: "F"): digit = UInt32(byte - UInt8(ascii: "A")) + 10
                default: throw error("bad \\u escape")
                }
                value = (value << 4) | digit
            }
            index += 4
            return value
        }

        /// Parses a double-quoted JSON string, decoding unescaped strings in a single slice without
        /// byte-by-byte copies and appending bulk unescaped runs around escape sequences.
        mutating func parseString() throws -> String {
            guard try peek() == UInt8(ascii: "\"") else { throw error("expected a string") }
            index += 1
            let count = bytes.count
            var runStart = index
            var utf8: [UInt8]? = nil

            while index < count {
                let byte = bytes[index]
                if byte == UInt8(ascii: "\"") {
                    let end = index
                    index += 1
                    if var buffer = utf8 {
                        if runStart < end {
                            buffer.append(contentsOf: bytes[runStart..<end])
                        }
                        return String(decoding: buffer, as: UTF8.self)
                    }
                    return String(decoding: UnsafeBufferPointer(rebasing: bytes[runStart..<end]), as: UTF8.self)
                }
                if byte == UInt8(ascii: "\\") {
                    var buffer = utf8 ?? []
                    // Without a second reference to the array, appending does not copy all of it.
                    utf8 = nil
                    if runStart < index {
                        buffer.append(contentsOf: bytes[runStart..<index])
                    }
                    index += 1
                    let escape = try peek()
                    index += 1
                    switch escape {
                    case UInt8(ascii: "\""), UInt8(ascii: "\\"), UInt8(ascii: "/"): buffer.append(escape)
                    case UInt8(ascii: "b"): buffer.append(0x08)
                    case UInt8(ascii: "f"): buffer.append(0x0C)
                    case UInt8(ascii: "n"): buffer.append(0x0A)
                    case UInt8(ascii: "r"): buffer.append(0x0D)
                    case UInt8(ascii: "t"): buffer.append(0x09)
                    case UInt8(ascii: "u"):
                        var code = try parseHex4()
                        // A surrogate pair encodes one character outside the basic plane.
                        if (0xD800..<0xDC00).contains(code), index + 6 <= count,
                            bytes[index] == UInt8(ascii: "\\"), bytes[index + 1] == UInt8(ascii: "u")
                        {
                            index += 2
                            let low = try parseHex4()
                            if (0xDC00..<0xE000).contains(low) {
                                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                            } else {
                                buffer.append(contentsOf: [0xEF, 0xBF, 0xBD])
                                code = low
                            }
                        }
                        let scalar = Unicode.Scalar(code) ?? Unicode.Scalar(0xFFFD)!
                        buffer.append(contentsOf: scalar.utf8)
                    default:
                        throw error("bad escape")
                    }
                    utf8 = buffer
                    runStart = index
                    continue
                }
                guard byte >= 0x20 else { throw error("control character in string") }
                index += 1
            }
            throw error("unexpected end")
        }
    }
}
