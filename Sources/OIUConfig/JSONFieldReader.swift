import Foundation

/// Reads one field of a large JSON file without parsing the rest, such as a tokenizer's settings without its vocabulary.
enum JSONFieldReader {
    /// Returns the value of `key` in the outermost object of `file`, or nil when the file or the key is missing. The file is only read up to the end of that value.
    static func value(of key: String, in file: URL) -> Any? {
        guard let data = try? Data(contentsOf: file, options: .alwaysMapped),
            let range = data.withUnsafeBytes({ valueRange(of: Array(key.utf8), in: $0) })
        else { return nil }
        let start = data.startIndex
        return try? JSONSerialization.jsonObject(
            with: data.subdata(in: start + range.lowerBound..<start + range.upperBound), options: .fragmentsAllowed)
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
