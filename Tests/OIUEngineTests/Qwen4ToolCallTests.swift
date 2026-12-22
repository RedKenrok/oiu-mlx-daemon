import Foundation
import MLXLMCommon
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// Compares how oiu parses Qwen4 tool calls with the checkpoint's own parser.
///
/// `comparisons/qwen4_tool_calls.py` runs `qwen4_detector.py` from the checkpoint on
/// the cases in `Tests/Fixtures/qwen4-tool-calls/cases.json` and writes `expected.json`.
/// This test feeds the same text to mlx-swift-lm's tool call processor in small chunks,
/// as generation does, and checks that the calls match, apart from the differences
/// listed below on purpose.
struct Qwen4ToolCallTests {
    /// Cases where oiu deliberately parses differently from the checkpoint's parser,
    /// with the reason. The test fails when one of them starts to match, so the list
    /// stays true.
    static let intendedDifferences: [String: String] = [
        "boolean in Python case": "mlx-swift-lm also reads True as a boolean when the schema asks for one",
        "untyped number": "a value without a schema type stays text, as in mlx-lm's Qwen3 parser",
        "parameter not in schema": "a value without a schema type stays text, as in mlx-lm's Qwen3 parser",
        "tool not declared": "mlx-swift-lm rejects it, and `Engine.undeclaredToolCall` recovers it",
        "crlf": "the model writes plain newlines, so only the checkpoint parser handles carriage returns",
        "file with a whole call inside": "the text is ambiguous, and both parsers end the value too early",
    ]

    /// The folder of the cases and the parser's output.
    static let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(
        path: "../Fixtures/qwen4-tool-calls")

    /// The calls of one text, as the engine would report them, with their arguments as JSON.
    static func parse(_ text: String, tools: [[String: any Sendable]]) throws -> [OrderedJSON] {
        let processor = ToolCallProcessor(format: .xmlFunction, tools: tools)
        var characters = Substring(text)
        // Generation hands over a few characters per token.
        while !characters.isEmpty {
            _ = processor.processChunk(String(characters.prefix(4)))
            characters = characters.dropFirst(4)
        }
        _ = processor.processEOS(returnBufferedText: true)
        return try processor.toolCalls.map { call in
            .object([
                "name": .string(call.function.name),
                "arguments": try OrderedJSON.parse(Engine.encode(call.function.arguments)),
            ])
        }
    }

    /// The value with every object's keys sorted, so key order does not count.
    static func sortedKeys(_ value: OrderedJSON) -> OrderedJSON {
        switch value {
        case .array(let values): return .array(values.map(sortedKeys))
        case .object(let object):
            var sorted = OrderedObject()
            for key in object.keys.sorted() { sorted[key] = sortedKeys(object[key]!) }
            return .object(sorted)
        default: return value
        }
    }

    @Test func callsMatchTheCheckpointParser() throws {
        let cases = try OrderedJSON.parse(try Data(contentsOf: Self.folder.appending(path: "cases.json")))
        let expected = try OrderedJSON.parse(try Data(contentsOf: Self.folder.appending(path: "expected.json")))
        let tools = try #require(cases["tools"]?.array).compactMap { $0.plainValue as? [String: any Sendable] }
        let entries = try #require(cases["cases"]?.array)
        let results = try #require(expected.array)
        #expect(entries.count == results.count)
        var differing: [String] = []
        for (entry, result) in zip(entries, results) {
            let name = try #require(entry["name"]?.string)
            let calls = try Self.parse(try #require(entry["text"]?.string), tools: tools)
            let want = try #require(result["calls"]?.array)
            if calls.map(Self.sortedKeys) != want.map(Self.sortedKeys) {
                differing.append(name)
                if Self.intendedDifferences[name] == nil {
                    Issue.record("\(name): oiu \(calls), checkpoint parser \(want)")
                }
            }
        }
        #expect(Set(differing) == Set(Self.intendedDifferences.keys))
    }
}
