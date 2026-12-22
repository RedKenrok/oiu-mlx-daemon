import Foundation
import Testing

@testable import OIUProtocol

/// Foundation-only tests for `OIUProtocol` parsers, Python parity, malformed-input robustness,
/// and protocol-level response formatting via `ResponseSink`.
struct ParserParityTests {
    /// Matches Python's `json.loads` on duplicate object keys (last value wins at first key's position)
    /// and preserves integers above 2^53 up to 64-bit signed limits while refusing >64-bit integers.
    @Test func orderedJSONMatchesPythonOnDuplicateKeysAndLargeIntegers() throws {
        // 1. Duplicate keys: Python `json.loads('{"a":1,"b":2,"a":3}')` yields `{"a":3,"b":2}`.
        let duplicate = try OrderedJSON.parse(#"{"a":1,"b":2,"a":3}"#)
        #expect(duplicate.serialized == #"{"a":3,"b":2}"#)

        // 2. Integer above 2^53 (9007199254740993) stays exact in OrderedJSON and tool arguments.
        let largeInt = #"{"id":9007199254740993,"neg":-9007199254740993}"#
        let parsedLarge = try OrderedJSON.parse(largeInt)
        #expect(parsedLarge["id"]?.int == 9_007_199_254_740_993)
        #expect(parsedLarge["neg"]?.int == -9_007_199_254_740_993)
        #expect(parsedLarge.serialized == largeInt)

        // Tool call arguments inside a ChatRequest keep the exact >2^53 integer.
        let requestBody = #"""
            {
              "model": "m",
              "messages": [
                {"role": "user", "content": "hi"},
                {
                  "role": "assistant",
                  "content": "",
                  "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{\"id\":9007199254740993}"}}
                  ]
                }
              ]
            }
            """#
        let chat = try ChatRequest.parse(Data(requestBody.utf8))
        let toolCalls = chat.messages[1]["tool_calls"]?.array
        let rawArguments = try #require(toolCalls?.first?["function"]?["arguments"]?.string)
        let args = try OrderedJSON.parse(rawArguments)
        #expect(args["id"]?.int == 9_007_199_254_740_993)

        // 3. Integers overflowing 64-bit signed Int are refused cleanly instead of losing precision in Double.
        #expect(throws: JSONParseError.self) {
            _ = try OrderedJSON.parse(#"{"huge":999999999999999999999999999999}"#)
        }
    }

    /// Enforces RFC 8259 number grammar (rejecting leading `+`, leading zeroes, trailing dots,
    /// and incomplete exponents) and verifies fast-path unescaped strings and UTF-16 escapes.
    @Test func orderedJSONEnforcesStrictNumbersAndStringEscapes() throws {
        for invalid in [
            "+1", "01", "-01", "1.", ".5", "1e", "1e+", "1e-", "-.5", "-",
        ] {
            #expect(throws: JSONParseError.self) {
                _ = try OrderedJSON.parse(invalid)
            }
        }
        #expect(try OrderedJSON.parse("0") == .int(0))
        #expect(try OrderedJSON.parse("-0") == .int(0))
        #expect(try OrderedJSON.parse("0.5") == .double(0.5))
        #expect(try OrderedJSON.parse("1e0") == .double(1.0))
        #expect(try OrderedJSON.parse("1.25E-2") == .double(0.0125))
        let strings = try OrderedJSON.parse(#"{"plain":"hello world 123","esc":"a\nb\u0041\uD83D\uDE00"}"#)
        #expect(strings["plain"]?.string == "hello world 123")
        #expect(strings["esc"]?.string == "a\nbA😀")
    }

    /// Hammers all five network-facing parsers with hostile and malformed inputs to guarantee
    /// clean error throws (never crashes, traps, or stack overflows).
    @Test func parsersRejectMalformedAndHostileInputsWithoutCrashing() {
        let deepNesting = String(repeating: "[", count: 200) + String(repeating: "]", count: 200)
        let samples: [Data] = [
            Data(),
            Data("null".utf8),
            Data("[]".utf8),
            Data("{".utf8),
            Data(deepNesting.utf8),
            Data(#"{"a":"\uD800"}"#.utf8),
            Data([0xFF, 0xFE, 0x00, 0x01, 0x7B, 0x7D]),
            Data(#"{"model":123,"messages":"bad"}"#.utf8),
            Data(
                #"{"model":"m","max_tokens":-5,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"!!!"}}]}]}"#
                    .utf8),
            Data(
                #"{"model":"m","input":[{"type":"input_image","image_url":"data:image/png;base64,not-valid-b64"}]}"#
                    .utf8),
        ]
        for sample in samples {
            _ = try? OrderedJSON.parse(sample)
            _ = try? ChatRequest.parse(sample)
            _ = try? AnthropicRequest.parse(sample, requireMaxTokens: true)
            _ = try? ResponsesRequest.parse(sample)
            _ = try? InlineImage.parseDataURL(String(decoding: sample, as: UTF8.self))
        }
    }
}
