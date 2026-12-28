import Foundation

/// Reads one field of a large JSON file without parsing the rest, such as a tokenizer's settings without its vocabulary.
package enum JSONFieldReader {
    /// Returns the value of `key` in the outermost object of `file`, or nil when the file or the key is missing. The file is only read until that value is complete.
    package static func value(of key: String, in file: URL, firstReadBytes: Int = 64 * 1024) -> Any? {
        guard let handle = try? FileHandle(forReadingFrom: file) else { return nil }
        defer { try? handle.close() }
        // Not a mapped file: when another program shortens the file during the search, a mapping would crash the daemon.
        var data = Data()
        while let next = try? handle.read(upToCount: max(firstReadBytes, data.count)), !next.isEmpty {
            data.append(next)
            guard let range = data.withUnsafeBytes({ valueRange(of: Array(key.utf8), in: $0) }) else { continue }
            return try? JSONSerialization.jsonObject(with: data.subdata(in: range), options: .fragmentsAllowed)
        }
        return nil
    }

    /// Finds the bytes of the value that belongs to `key`, by following quotes and brackets only.
    private static func valueRange(of key: [UInt8], in bytes: UnsafeRawBufferPointer) -> Range<Int>? {
        var depth = 0
        var position = 0
        var lastString = 0..<0
        var valueStart: Int?
        while position < bytes.count {
            switch bytes[position] {
            case UInt8(ascii: "\""):
                let start = position + 1
                position = start
                while position < bytes.count, bytes[position] != UInt8(ascii: "\"") {
                    position += bytes[position] == UInt8(ascii: "\\") ? 2 : 1
                }
                guard position < bytes.count else { return nil }
                lastString = start..<position
            case UInt8(ascii: ":") where depth == 1 && valueStart == nil:
                if bytes[lastString].elementsEqual(key) { valueStart = position + 1 }
            case UInt8(ascii: "{"), UInt8(ascii: "["):
                depth += 1
            case UInt8(ascii: ","):
                if depth == 1, let valueStart { return valueStart..<position }
            case UInt8(ascii: "}"), UInt8(ascii: "]"):
                if depth == 1 { return valueStart.map { $0..<position } }
                depth -= 1
            default:
                break
            }
            position += 1
        }
        return nil
    }
}
