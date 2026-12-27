import Foundation

/// Turns engine events into the response of `/v1/completions`: Server-Sent Events when the request streams, one JSON object when it does not.
public actor CompletionResponse: GenerationResponse {
    let writer: any ResponseSink
    let model: String
    let stream: Bool
    let includeUsage: Bool
    let includeLogprobs: Bool
    public let id = "cmpl-" + randomHex(24)
    public let created = Int(Date().timeIntervalSince1970)
    private var text = ""
    private var logprobs = LogprobLists()
    /// The number of Unicode scalars in the text so far, for the offsets of the log-probabilities.
    private var textLength = 0

    /// The log-probabilities in the older OpenAI shape, with one list per property instead of one object per token.
    private struct LogprobLists {
        var tokens: [OrderedJSON] = []
        var tokenLogprobs: [OrderedJSON] = []
        var topLogprobs: [OrderedJSON] = []
        var textOffsets: [OrderedJSON] = []

        /// Adds the tokens of `piece`, which begins `start` Unicode scalars into the text.
        mutating func append(_ entries: [TokenLogProbability], of piece: String, startingAt start: Int) {
            let end = start + piece.unicodeScalars.count
            var offset = start
            for entry in entries {
                tokens.append(.string(entry.token))
                tokenLogprobs.append(.double(entry.logprob))
                // The chosen token is always present, also when it is not among the most likely ones.
                var candidates = OrderedObject()
                for candidate in entry.topLogprobs where candidates[candidate.token] == nil {
                    candidates[candidate.token] = .double(candidate.logprob)
                }
                if candidates[entry.token] == nil { candidates[entry.token] = .double(entry.logprob) }
                topLogprobs.append(.object(candidates))
                textOffsets.append(.int(offset))
                // A token with only a part of a character adds no text of its own, so the next token starts at the same place.
                if !entry.token.contains("\u{FFFD}") {
                    offset = min(end, offset + entry.token.unicodeScalars.count)
                }
            }
        }

        var json: OrderedJSON {
            .object([
                "tokens": .array(tokens), "token_logprobs": .array(tokenLogprobs),
                "top_logprobs": .array(topLogprobs), "text_offset": .array(textOffsets),
            ])
        }
    }

    /// Creates a completions response formatter backed by `writer`.
    public init(
        writer: any ResponseSink, model: String, stream: Bool, includeUsage: Bool, includeLogprobs: Bool = false
    ) {
        self.writer = writer
        self.model = model
        self.stream = stream
        self.includeUsage = includeUsage
        self.includeLogprobs = includeLogprobs
    }

    /// Sends the headers at once, so that clients can tell waiting from a failed connection.
    public func start() async {
        await writer.head(
            status: 200,
            headers: [("content-type", "text/event-stream"), ("cache-control", "no-cache")])
    }

    /// Keeps a quiet stream open only while the request task group is active.
    public func keepAlive(interval: Duration = .seconds(15), pollInterval: Duration = .seconds(5)) async {
        while !Task.isCancelled {
            try? await Task.sleep(for: pollInterval)
            if Task.isCancelled { return }
            if await writer.lastWrite.duration(to: .now) >= interval {
                await writer.body(": waiting\n\n")
            }
        }
    }

    /// Sends or keeps one piece of the answer. The engine passes the whole answer to a raw prompt on as content.
    public func event(_ event: EngineEvent) async {
        let piece: String
        var lists = LogprobLists()
        switch event {
        case .content(let content):
            piece = content
        case .contentWithLogprobs(let content, let entries):
            piece = content
            lists.append(entries, of: content, startingAt: textLength)
            if !stream { logprobs.append(entries, of: content, startingAt: textLength) }
        case .reasoning, .toolCall, .toolCallStart, .toolCallArgumentsDelta, .toolCallFinish:
            assertionFailure("a raw prompt has no reasoning or tool calls")
            return
        }
        textLength += piece.unicodeScalars.count
        if stream {
            await send(["choices": .array([choice(text: piece, logprobs: lists)])])
        } else {
            text += piece
        }
    }

    /// Sends the end of the response and returns the finish reason it used.
    @discardableResult
    public func finish(_ summary: GenerationSummary) async -> String {
        let finishReason = summary.isCutOff ? "length" : "stop"
        let usage: OrderedJSON = .object([
            "prompt_tokens": .int(summary.promptTokens),
            "completion_tokens": .int(summary.generatedTokens),
            "total_tokens": .int(summary.promptTokens + summary.generatedTokens),
            "prompt_tokens_details": .object(["cached_tokens": .int(summary.reusedTokens)]),
        ])
        if stream {
            let last = choice(
                text: "", logprobs: LogprobLists(), finishReason: finishReason, stopDetail: summary.stopDetail)
            await send(["choices": .array([last])])
            if includeUsage { await send(["choices": .array([]), "usage": usage]) }
            await writer.body("data: [DONE]\n\n")
            await writer.end()
        } else {
            let whole = choice(
                text: text, logprobs: logprobs, finishReason: finishReason, stopDetail: summary.stopDetail)
            await writer.json(status: 200, .object(envelope(["choices": .array([whole]), "usage": usage])))
        }
        return finishReason
    }

    /// An error after the stream has started goes out as a final data line.
    public func fail(_ error: APIError) async {
        if await writer.headSent {
            await writer.body("data: \(error.json.serialized)\n\n")
            await writer.end()
        } else {
            await writer.error(error, format: .openAICompletions)
        }
    }

    /// Builds the only entry of `choices`.
    private func choice(
        text: String, logprobs: LogprobLists, finishReason: String? = nil, stopDetail: OrderedJSON? = nil
    ) -> OrderedJSON {
        var choice: OrderedObject = [
            "text": .string(text), "index": 0, "logprobs": includeLogprobs ? logprobs.json : .null,
            "finish_reason": finishReason.map(OrderedJSON.string) ?? .null,
        ]
        if let stopDetail { choice["oiu_stop_detail"] = stopDetail }
        return .object(choice)
    }

    /// Adds the fields that every object of this API has. A stream uses the same object type as a single response.
    private func envelope(_ fields: OrderedObject) -> OrderedObject {
        var object: OrderedObject = [
            "id": .string(id), "object": "text_completion", "created": .int(created), "model": .string(model),
        ]
        object.merge(fields) { _, new in new }
        return object
    }

    /// Writes one object as an SSE data frame.
    private func send(_ fields: OrderedObject) async {
        await writer.body("data: \(OrderedJSON.object(envelope(fields)).serialized)\n\n")
    }
}
