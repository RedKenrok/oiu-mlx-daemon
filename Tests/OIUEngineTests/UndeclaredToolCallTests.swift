import MLXLMCommon
import Testing

@testable import OIUEngine

/// Checks which rejected tool calls reach the client as calls.
struct UndeclaredToolCallTests {
    /// The only tool that the test requests declare.
    static let tools: [[String: any Sendable]] = [
        [
            "type": "function",
            "function": ["name": "bash", "parameters": ["type": "object"] as [String: any Sendable]]
                as [String: any Sendable],
        ]
    ]

    /// Streams `text` through the tool call processor and returns the rejections.
    static func rejections(of text: String, format: ToolCallFormat) -> [RejectedToolCall] {
        let processor = ToolCallProcessor(format: format, tools: tools)
        var rejections: [RejectedToolCall] = []
        for output in processor.processChunkOutputs(text) + processor.processEOSOutputs() {
            if case .rejectedToolCall(let rejection) = output { rejections.append(rejection) }
        }
        return rejections
    }

    /// The Qwen XML call that made uio stop: a shell command sent as a tool, with the options of the declared tool.
    @Test(arguments: [ToolCallFormat.xmlFunction, .qwen35])
    func recoversAnXMLCall(format: ToolCallFormat) throws {
        let patch = "apply_patch <<'EOF'\n*** Begin Patch\n*** Add File: a.txt\n+one\n*** End Patch\nEOF"
        let text =
            "<tool_call>\n<function=apply_patch>\n<parameter=command>\n\(patch)\n</parameter>\n"
            + "<parameter=timeout_seconds>\n30\n</parameter>\n</function>\n</tool_call>"
        let rejection = try #require(Self.rejections(of: text, format: format).first)
        #expect(rejection.reason == .undeclaredTool)
        let call = try #require(Engine.undeclaredToolCall(in: rejection))
        #expect(call.function.name == "apply_patch")
        #expect(call.function.arguments == ["command": .string(patch), "timeout_seconds": .string("30")])
    }

    /// Hermes JSON carries its own types, so numbers stay numbers.
    @Test func recoversAJSONCall() throws {
        let text =
            #"<tool_call>{"name": "apply_patch", "arguments": {"patch": "x", "timeout_seconds": 30}}</tool_call>"#
        let rejection = try #require(Self.rejections(of: text, format: .json).first)
        let call = try #require(Engine.undeclaredToolCall(in: rejection))
        #expect(call.function.name == "apply_patch")
        #expect(call.function.arguments == ["patch": .string("x"), "timeout_seconds": .int(30)])
    }

    /// Framed protocols report the name apart from the text, each with its own payload.
    @Test func recoversFramedCalls() throws {
        let payloads: [(ToolCallFormat, String)] = [
            (.gptOSS, #"{"patch":"x"}"#),
            (.inkling, #"{"name":"apply_patch","args":{"patch":"x"}}"#),
            (
                .atem,
                "<atem:function_calls>\n<atem:invoke name=\"apply_patch\">\n<atem:parameter name=\"patch\">x</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
            ),
        ]
        for (format, text) in payloads {
            let rejection = RejectedToolCall(
                reason: .undeclaredTool, format: format, toolName: "apply_patch", rawText: text)
            let call = try #require(Engine.undeclaredToolCall(in: rejection), "\(format)")
            #expect(call.function.name == "apply_patch")
            #expect(call.function.arguments == ["patch": .string("x")])
        }
    }

    /// A call that does not parse, or whose name differs from the reported one, stays text.
    @Test func leavesOtherRejectionsAlone() {
        let text = #"<tool_call>{"name": "apply_patch", "arguments": {"patch": "x"}}</tool_call>"#
        let rejections = [
            RejectedToolCall(reason: .malformedSyntax, format: .json, toolName: "apply_patch", rawText: text),
            RejectedToolCall(reason: .undeclaredTool, format: .json, toolName: "other", rawText: text),
            RejectedToolCall(reason: .undeclaredTool, format: .json, toolName: "apply_patch", rawText: "<tool_call>{"),
            RejectedToolCall(reason: .undeclaredTool, format: .gptOSS, toolName: "apply_patch", rawText: "not JSON"),
            RejectedToolCall(
                reason: .undeclaredTool, format: .json, toolName: "apply_patch", rawText: text, previewByteLimit: 10),
        ]
        for rejection in rejections { #expect(Engine.undeclaredToolCall(in: rejection) == nil) }
    }
}
