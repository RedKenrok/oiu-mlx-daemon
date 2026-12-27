import Testing

@testable import OIUProtocol

/// Checks that a stop sequence ends the answer, but never a tool call.
struct AnswerStopFilterTests {
    private static let xmlCall = """
        <tool_call>
        <function=write>
        <parameter=content>
        a STOP b </tool_call> c
        </parameter>
        </function>
        </tool_call>
        """
    private static let jsonCall = #"<tool_call>{"name": "write", "arguments": {"content": "a STOP b"}}</tool_call>"#
    /// The arguments come first here, so the reader buffers the whole call.
    private static let reversedJSONCall =
        #"<tool_call>{"arguments": {"content": "a STOP b"}, "name": "write"}</tool_call>"#

    /// Feeds `text` in chunks of `size` characters until a stop sequence matches, and returns what went out.
    private func run(
        _ text: String, size: Int, sequences: [String] = ["STOP"], textHoldsToolCalls: Bool = true
    ) -> (text: String, matched: String?) {
        var filter = AnswerStopFilter(sequences: sequences, textHoldsToolCalls: textHoldsToolCalls)
        var emitted = ""
        var rest = Substring(text)
        while !rest.isEmpty {
            let (piece, matched) = filter.append(String(rest.prefix(size)))
            emitted += piece
            if let matched { return (emitted, matched) }
            rest = rest.dropFirst(size)
        }
        let (trailing, matched) = filter.finish()
        return (emitted + trailing, matched)
    }

    /// The text of a call goes out unchanged, however the tokens split it.
    @Test(arguments: [xmlCall, jsonCall, reversedJSONCall], [1, 2, 3, 7, 1_000])
    func callIsNotStopped(call: String, size: Int) {
        for text in [call, "Before S" + call, call + "\n" + call, call + " after <tool"] {
            let result = run(text, size: size)
            #expect(result.matched == nil)
            #expect(result.text == text)
        }
    }

    /// A stop sequence before or after a call still ends the answer.
    @Test(arguments: [xmlCall, jsonCall, reversedJSONCall], [1, 2, 3, 7, 1_000])
    func answerAroundCallIsStopped(call: String, size: Int) {
        let before = run("Text STOP" + call, size: size)
        #expect(before.matched == "STOP")
        #expect(before.text == "Text ")
        let after = run(call + "\nText STOP more", size: size)
        #expect(after.matched == "STOP")
        #expect(after.text == call + "\nText ")
        let between = run(call + "STOP" + call, size: size)
        #expect(between.matched == "STOP")
        #expect(between.text == call)
    }

    /// A stop sequence that looks like the start of a tag matches in the answer, also at the very end.
    @Test(arguments: [1, 2, 1_000]) func sequenceLikeATagIsFound(size: Int) {
        let result = run("a <to", size: size, sequences: ["<to"])
        #expect(result.matched == "<to")
        #expect(result.text == "a ")
    }

    /// Text that only looks like a call is plain answer text when calls do not arrive as text.
    @Test func textIsFilteredWhenItHoldsNoCalls() {
        let result = run(Self.jsonCall, size: 3, textHoldsToolCalls: false)
        #expect(result.matched == "STOP")
    }

    /// The parser that reads the filtered text finds the same call as in the original text.
    @Test(arguments: [xmlCall, jsonCall, reversedJSONCall], [1, 3, 1_000])
    func parserSeesTheWholeCall(call: String, size: Int) {
        var parser = StreamingToolCallParser()
        let events = parser.feed(run("Text " + call, size: size).text) + parser.finish()
        let arguments = events.reduce(into: "") { text, event in
            if case .toolCallArgumentsDelta(_, let delta) = event { text += delta }
        }
        #expect(arguments.contains("a STOP b"))
        #expect((try? OrderedJSON.parse(arguments)) != nil)
    }
}
