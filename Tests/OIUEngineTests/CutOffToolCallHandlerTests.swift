import MLXLMCommon
import Testing
import os

@testable import OIUEngine

/// Checks the token handler that reads tool calls for responses that are not streamed, and for formats without an incremental parser.
struct CutOffToolCallHandlerTests {
    /// Reads each token as one Unicode scalar, with 0 as the stop token.
    private struct ScalarTokenizer: MLXLMCommon.Tokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) } }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            String(String.UnicodeScalarView(tokenIds.compactMap { Unicode.Scalar(UInt32($0)) }))
        }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [] }
    }

    private static let tools: [[String: any Sendable]] = [
        [
            "type": "function",
            "function": [
                "name": "run",
                "parameters": [
                    "type": "object", "properties": ["command": ["type": "string"] as [String: any Sendable]],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
    ]

    /// Feeds `text` as the generation loop does, and returns the names of the calls and how many were rejected.
    private func calls(
        in text: String, format: ToolCallFormat, modelStops: Bool, stopSequences: [String] = []
    ) -> (names: [String], rejected: Int) {
        let tokenizer = ScalarTokenizer()
        var handler = LoopAndStopTokenLoopHandler(
            base: TextToolTokenLoopHandler(tokenizer: tokenizer, format: format, tools: Self.tools),
            stopSequences: stopSequences,
            textHoldsToolCalls: false, outcome: OSAllocatedUnfairLock(initialState: LoopAndStopOutcome()))
        var names: [String] = []
        var rejected = 0
        /// Records the tool calls among the events.
        func record(_ event: Generation) -> Bool {
            if case .toolCall(let call) = event { names.append(call.function.name) }
            if case .rejectedToolCall = event { rejected += 1 }
            return true
        }
        for token in tokenizer.encode(text: text, addSpecialTokens: false) {
            _ = handler.onToken(token, logProbabilities: nil) { record($0) }
        }
        if modelStops, handler.receivesStopTokens {
            _ = handler.onStopToken(0, logProbabilities: nil) { record($0) }
        }
        _ = handler.onGenerationEnd { record($0) }
        return (names, rejected)
    }

    private static let qwenCall =
        "<tool_call>\n<function=run>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"
    private static let jsonCall = #"<tool_call>{"name": "run", "arguments": {"command": "ls -la"}}</tool_call>"#

    /// A cut at any character gives no call, with and without a client stop sequence.
    @Test(arguments: [(ToolCallFormat.qwen35, qwenCall), (.json, jsonCall)], [[], ["never"]])
    func cutOffCallIsLeftOut(formatAndCall: (ToolCallFormat, String), stopSequences: [String]) {
        let (format, call) = formatAndCall
        for length in 0..<call.count {
            let result = calls(
                in: String(call.prefix(length)), format: format, modelStops: false, stopSequences: stopSequences)
            #expect(result.names.isEmpty, "cut after \(length) characters")
            #expect(result.rejected == 0, "cut after \(length) characters")
        }
        #expect(calls(in: call, format: format, modelStops: false, stopSequences: stopSequences).names == ["run"])
    }

    /// A call without its closing tag is complete when the model ended the response itself.
    @Test func callWithoutClosingTagIsKeptWhenModelStops() {
        let call = String(Self.qwenCall.dropLast("</tool_call>".count))
        #expect(calls(in: call, format: .qwen35, modelStops: true).names == ["run"])
    }
}
