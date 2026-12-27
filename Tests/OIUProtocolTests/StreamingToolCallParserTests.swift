import Foundation
import OIUProtocol
import Testing

/// Verifies incremental streaming tool-call argument parsing across Qwen XML, Hermes JSON,
/// arbitrary byte splits, schema-typed parameters, malformed fallbacks, and all three API serializers.
struct StreamingToolCallParserTests {
    /// Streams Qwen XML tool calls across 1-character splits and reconstructs exact typed JSON arguments.
    @Test func streamsQwenXMLArgumentsAcrossOneCharSplits() throws {
        let tools: [OrderedJSON] = [
            .object([
                "type": "function",
                "function": .object([
                    "name": "write_file",
                    "parameters": .object([
                        "type": "object",
                        "properties": .object([
                            "path": .object(["type": "string"]),
                            "content": .object(["type": "string"]),
                            "line": .object(["type": "integer"]),
                            "overwrite": .object(["type": "boolean"]),
                        ]),
                    ]),
                ]),
            ])
        ]
        let streamText = """
            Writing the file now.
            <tool_call>
            <function=write_file>
            <parameter=path>
            src/app.swift
            </parameter>
            <parameter=content>
            let greeting = "hello\\nworld"
            print(greeting)
            </parameter>
            <parameter=line>
            42
            </parameter>
            <parameter=overwrite>
            true
            </parameter>
            </function>
            </tool_call>
            """

        var parser = StreamingToolCallParser(tools: tools, idGenerator: { "call_test1" })
        var events: [EngineEvent] = []
        for ch in streamText {
            events.append(contentsOf: parser.feed(String(ch)))
        }
        events.append(contentsOf: parser.finish())

        var contentText = ""
        var starts: [(Int, String, String)] = []
        var deltas: [String] = []
        var finishes: [Int] = []
        for event in events {
            switch event {
            case .content(let text): contentText.append(text)
            case .toolCallStart(let idx, let id, let name): starts.append((idx, id, name))
            case .toolCallArgumentsDelta(_, let delta): deltas.append(delta)
            case .toolCallFinish(let idx): finishes.append(idx)
            default: break
            }
        }
        #expect(contentText == "Writing the file now.\n")
        #expect(starts.count == 1)
        #expect(starts[0].2 == "write_file")
        // Verify arguments actually streamed across many incremental deltas rather than one final blob.
        #expect(deltas.count > 10)
        #expect(finishes == [0])

        let reconstructed = try OrderedJSON.parse(deltas.joined())
        #expect(reconstructed["path"]?.string == "src/app.swift")
        #expect(reconstructed["content"]?.string == "let greeting = \"hello\\nworld\"\nprint(greeting)")
        #expect(reconstructed["line"]?.int == 42)
        #expect(reconstructed["overwrite"]?.bool == true)
    }

    /// Streams Hermes JSON tool calls incrementally across small chunks and falls back safely on malformed headers.
    @Test func streamsHermesJSONAndFallsBackOnMalformedHeader() throws {
        let validStream =
            #"<tool_call>{"name": "bash", "arguments": {"cmd": "echo \"hi\"", "nested": {"a": 1}}}</tool_call>"#
        var parser = StreamingToolCallParser(idGenerator: { "call_json1" })
        var events: [EngineEvent] = []
        for ch in validStream {
            events.append(contentsOf: parser.feed(String(ch)))
        }
        events.append(contentsOf: parser.finish())

        var name = ""
        var argChunks: [String] = []
        var finished = false
        for event in events {
            switch event {
            case .toolCallStart(_, _, let n): name = n
            case .toolCallArgumentsDelta(_, let d): argChunks.append(d)
            case .toolCallFinish: finished = true
            default: break
            }
        }
        #expect(name == "bash")
        #expect(argChunks.count > 5)
        #expect(finished)
        let parsed = try OrderedJSON.parse(argChunks.joined())
        #expect(parsed["cmd"]?.string == #"echo "hi""#)
        #expect(parsed["nested"]?["a"]?.int == 1)

        // Malformed header flushes the exact original text as `.content` without dropping characters.
        var badParser = StreamingToolCallParser()
        let badText = "prefix <tool_call>not valid at all</tool_call> suffix"
        var badOut = ""
        for ch in badText {
            for event in badParser.feed(String(ch)) {
                if case .content(let piece) = event { badOut.append(piece) }
            }
        }
        for event in badParser.finish() {
            if case .content(let piece) = event { badOut.append(piece) }
        }
        #expect(badOut == badText)
    }

    /// Preserves literal `</parameter>` tags inside streamed Qwen XML string and JSON-typed parameters
    /// across 1-character splits without truncating the tool call or leaking text into `.content`.
    @Test func preservesLiteralParameterCloseTagInsideQwenXMLParameters() throws {
        let tools: [OrderedJSON] = [
            .object([
                "type": "function",
                "function": .object([
                    "name": "edit_file",
                    "parameters": .object([
                        "type": "object",
                        "properties": .object([
                            "path": .object(["type": "string"]),
                            "content": .object(["type": "string"]),
                            "meta": .object(["type": "object"]),
                        ]),
                    ]),
                ]),
            ])
        ]
        let streamText = """
            <tool_call>
            <function=edit_file>
            <parameter=path>
            Parser.swift
            </parameter>
            <parameter=content>
            let close = "</parameter>"
            // two in a row: </parameter></parameter>
            print(close)
            </parameter>
            <parameter=meta>
            {"tag": "</parameter>", "count": 2}
            </parameter>
            </function>
            </tool_call>
            """
        var parser = StreamingToolCallParser(tools: tools, idGenerator: { "call_lit" })
        var events: [EngineEvent] = []
        for ch in streamText {
            events.append(contentsOf: parser.feed(String(ch)))
        }
        events.append(contentsOf: parser.finish())

        var leakedContent = ""
        var name = ""
        var deltas: [String] = []
        var finished = false
        for event in events {
            switch event {
            case .content(let text): leakedContent.append(text)
            case .toolCallStart(_, _, let n): name = n
            case .toolCallArgumentsDelta(_, let d): deltas.append(d)
            case .toolCallFinish: finished = true
            default: break
            }
        }
        #expect(leakedContent.isEmpty)
        #expect(name == "edit_file")
        #expect(finished)
        let args = try OrderedJSON.parse(deltas.joined())
        #expect(args["path"]?.string == "Parser.swift")
        #expect(
            args["content"]?.string
                == "let close = \"</parameter>\"\n// two in a row: </parameter></parameter>\nprint(close)")
        #expect(args["meta"]?["tag"]?.string == "</parameter>")
        #expect(args["meta"]?["count"]?.int == 2)
    }

    /// Parses Hermes JSON tool calls even when `"arguments"` appears before `"name"`.
    @Test func parsesHermesJSONWhenArgumentsPrecedeName() throws {
        let reversed =
            #"before <tool_call>{"arguments": {"path": "README.md", "limit": 10}, "name": "read_file"}</tool_call> after"#
        var parser = StreamingToolCallParser(idGenerator: { "call_rev" })
        var events: [EngineEvent] = []
        for ch in reversed {
            events.append(contentsOf: parser.feed(String(ch)))
        }
        events.append(contentsOf: parser.finish())

        var content = ""
        var name = ""
        var deltas: [String] = []
        var finished = false
        for event in events {
            switch event {
            case .content(let text): content.append(text)
            case .toolCallStart(_, _, let n): name = n
            case .toolCallArgumentsDelta(_, let d): deltas.append(d)
            case .toolCallFinish: finished = true
            default: break
            }
        }
        #expect(content == "before  after")
        #expect(name == "read_file")
        #expect(finished)
        let args = try OrderedJSON.parse(deltas.joined())
        #expect(args["path"]?.string == "README.md")
        #expect(args["limit"]?.int == 10)
    }

    /// Never finishes a tool call that was cut off, whatever the last character was, in each format.
    @Test(arguments: [
        "<tool_call>\n<function=run>\n<parameter=command>\nrm -rf build/output\n</parameter>\n<parameter=options>\n{\"force\": true}\n</parameter>\n</function>\n</tool_call>",
        #"<tool_call>{"name": "run", "arguments": {"command": "rm -rf \"build\"", "options": {"force": true}}}</tool_call>"#,
        #"<tool_call>{"arguments": {"command": "rm -rf build"}, "name": "run"}</tool_call>"#,
    ])
    func neverFinishesCutOffToolCall(call: String) {
        let tools: [OrderedJSON] = [
            .object([
                "name": "run",
                "parameters": .object(["properties": .object(["options": .object(["type": "object"])])]),
            ])
        ]
        for length in 0..<call.count {
            var parser = StreamingToolCallParser(tools: tools)
            for character in call.prefix(length) {
                _ = parser.feed(String(character))
            }
            for event in parser.finish(cutOff: true) {
                // Text outside a call still goes out. Anything else would close the call.
                guard case .content = event else {
                    Issue.record("cut after \(length) characters: \(event)")
                    continue
                }
            }
        }
    }

    /// Finishes a call without its closing tag when the model ended the response itself.
    @Test func finishesCallWithoutClosingTagWhenModelStops() {
        var parser = StreamingToolCallParser()
        _ = parser.feed("<tool_call>\n<function=run>\n<parameter=command>\nls\n</parameter>\n</function>\n")
        let events = parser.finish()
        #expect(events.contains { if case .toolCallFinish(index: 0) = $0 { true } else { false } })
    }
}
