import Foundation
import Testing

@testable import OIUConfig

/// Checks that one field of a JSON file is found without a full parse.
@Suite struct JSONFieldReaderTests {
    /// Writes `text` to a temporary file and reads `key` from it.
    private func read(_ key: String, from text: String, firstReadBytes: Int = 1024) throws -> Any? {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: file) }
        try Data(text.utf8).write(to: file)
        return JSONFieldReader.value(of: key, in: file, firstReadBytes: firstReadBytes)
    }

    /// Finds objects, arrays, strings and numbers, in the middle and at the end of the object.
    @Test func findsValuesOfTheOutermostObject() throws {
        let text = #"{"first": [1, {"wanted": 0}], "wanted" : {"list": ["a,}", 2]}, "text": "x", "last": 7}"#
        let wanted = try #require(try read("wanted", from: text) as? [String: [AnyHashable]])
        #expect(wanted == ["list": ["a,}", 2]])
        #expect(try read("text", from: text) as? String == "x")
        #expect(try read("last", from: text) as? Int == 7)
        #expect(try read("list", from: text) == nil)
    }

    /// Text that looks like the key, brackets or escaped quotes inside a string does not count.
    @Test func ignoresTextInsideStrings() throws {
        let text = #"{"a": "wanted", "b": "\"wanted\": 1, {[", "c\\": "\\", "wanted": true}"#
        #expect(try read("wanted", from: text) as? Bool == true)
    }

    /// The value is the same when the first read ends inside a key, an escape, the value or a character of several bytes.
    @Test func findsValuesAcrossReads() throws {
        let text = #"{"é\"": [1, "\\"], "wanted": {"é": "a,\"}"}, "last": 7}"#
        for bytes in 1...text.utf8.count {
            #expect(try read("wanted", from: text, firstReadBytes: bytes) as? [String: String] == ["é": "a,\"}"])
        }
    }

    /// The part behind the value is never looked at, and a file that ends too early gives nil.
    @Test func stopsBehindTheValue() throws {
        #expect(try read("wanted", from: #"{"wanted": [1], "rest": {"#) as? [Int] == [1])
        #expect(try read("wanted", from: #"{"wanted": [1"#) == nil)
        #expect(try read("wanted", from: #"{"wanted": "a"#) == nil)
        #expect(try read("wanted", from: "") == nil)
        #expect(JSONFieldReader.value(of: "wanted", in: URL(fileURLWithPath: "/nonexistent.json")) == nil)
    }
}
