/// Matches stop sequences in the answer text only, and lets the text of tool calls pass unchanged.
///
/// A file that a tool call writes can hold any text. A match there would end the call halfway, and the client would run it as finished.
public struct AnswerStopFilter: Sendable {
    private var stopFilter: StopSequenceFilter
    /// Follows the calls in the text, when the text can hold them. The parser of the response reads the same text later, so both agree on where a call ends.
    private var callReader: StreamingToolCallParser?

    /// Creates a filter for `sequences`. `textHoldsToolCalls` says that tool calls arrive as text, instead of as events of their own.
    public init(sequences: [String], textHoldsToolCalls: Bool) {
        stopFilter = StopSequenceFilter(sequences: sequences)
        callReader = textHoldsToolCalls && stopFilter.isActive ? StreamingToolCallParser() : nil
    }

    /// Whether there is a stop sequence to look for.
    public var isActive: Bool { stopFilter.isActive }

    /// Adds `chunk` and returns the text that can go out now, with the stop sequence that ended the answer, if any.
    public mutating func append(_ chunk: String) -> (emit: String, matched: String?) {
        guard let reader = callReader else { return stopFilter.append(chunk) }
        // Most chunks lie on one side of a tag, and need no look at each character.
        var next = reader
        let events = next.feed(chunk)
        if reader.isInsideCall, next.isInsideCall, !Self.endsCall(events) {
            callReader = next
            return (chunk, nil)
        }
        if !reader.isInsideCall, !next.isInsideCall, let answer = Self.answerText(events) {
            callReader = next
            return stopFilter.append(answer)
        }
        var emitted = ""
        for character in chunk {
            let (text, matched) = appendAtTag(String(character))
            emitted += text
            if let matched { return (emitted, matched) }
        }
        return (emitted, nil)
    }

    /// Returns the text that was held back, at the end of the generation or before a tool call event, with a stop sequence that it completes.
    public mutating func finish() -> (emit: String, matched: String?) {
        var emitted = ""
        if var reader = callReader, !reader.isInsideCall {
            let (text, matched) = stopFilter.append(Self.answerText(reader.finish()) ?? "")
            callReader = StreamingToolCallParser()
            emitted = text
            if let matched { return (emitted, matched) }
        }
        return (emitted + stopFilter.flush(), nil)
    }

    /// Adds one character of a chunk in which a call starts or ends.
    private mutating func appendAtTag(_ character: String) -> (emit: String, matched: String?) {
        guard var reader = callReader else { return stopFilter.append(character) }
        let wasInside = reader.isInsideCall
        let events = reader.feed(character)
        if wasInside {
            // This character already goes out, so the reader must not hold it as the start of the next tag.
            callReader = reader.isInsideCall ? reader : StreamingToolCallParser()
            return (character, nil)
        }
        callReader = reader
        let (text, matched) = stopFilter.append(Self.answerText(events) ?? "")
        guard matched == nil, reader.isInsideCall else { return (text, matched) }
        return (text + stopFilter.flush() + StreamingToolCallParser.openTag, nil)
    }

    /// Joins the answer text in `events`, or returns nil when they hold a part of a call.
    private static func answerText(_ events: [EngineEvent]) -> String? {
        var text = ""
        for event in events {
            guard case .content(let piece) = event else { return nil }
            text += piece
        }
        return text
    }

    /// Whether a call ends in `events`, which are from a chunk that begins inside a call. A malformed call ends as answer text.
    private static func endsCall(_ events: [EngineEvent]) -> Bool {
        events.contains { event in
            switch event {
            case .toolCallFinish, .content: true
            default: false
            }
        }
    }
}
