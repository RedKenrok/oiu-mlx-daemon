import Foundation

/// What the turn cache did for one request, reported in `GenerationSummary` and the request log.
public enum CacheDecision: String, Sendable {
    /// Nothing was reused.
    case miss
    /// The request continues an entry.
    case hit
    /// The request reuses the start of an entry belonging to another conversation or earlier turn.
    case branch
    /// The request continues an entry loaded from the SSD cache.
    case disk
}

/// One candidate token and its log-probability inside an OpenAI `top_logprobs` list.
public struct TopTokenLogProbability: Sendable, Equatable {
    public let token: String
    public let logprob: Double
    public let bytes: [Int]?

    /// Creates one candidate token log-probability entry.
    public init(token: String, logprob: Double, bytes: [Int]?) {
        self.token = token
        self.logprob = logprob
        self.bytes = bytes
    }

    /// Serializes this candidate into OpenAI's `top_logprobs` JSON object shape.
    public var json: OrderedJSON {
        .object([
            "token": .string(token),
            "logprob": .double(logprob),
            "bytes": bytes.map { .array($0.map(OrderedJSON.int)) } ?? .null,
        ])
    }
}

/// Chosen token and optional top alternative tokens for one generated content position.
public struct TokenLogProbability: Sendable, Equatable {
    public let token: String
    public let logprob: Double
    public let bytes: [Int]?
    public let topLogprobs: [TopTokenLogProbability]

    /// Creates one generated content token log-probability entry.
    public init(
        token: String, logprob: Double, bytes: [Int]?, topLogprobs: [TopTokenLogProbability] = []
    ) {
        self.token = token
        self.logprob = logprob
        self.bytes = bytes
        self.topLogprobs = topLogprobs
    }

    /// Serializes this entry into OpenAI's `choices[0].logprobs.content[i]` JSON object shape.
    public var json: OrderedJSON {
        .object([
            "token": .string(token),
            "logprob": .double(logprob),
            "bytes": bytes.map { .array($0.map(OrderedJSON.int)) } ?? .null,
            "top_logprobs": .array(topLogprobs.map(\.json)),
        ])
    }
}

/// What the engine produces while it generates.
public enum EngineEvent: Sendable {
    case content(String)
    /// Visible content text paired with per-token log-probabilities when `logprobs: true`.
    case contentWithLogprobs(String, [TokenLogProbability])
    case reasoning(String)
    /// A complete tool call, with its arguments as JSON text.
    case toolCall(name: String, arguments: String)
    /// Start of an incrementally streamed tool call.
    case toolCallStart(index: Int, id: String, name: String)
    /// Incremental JSON arguments fragment for the active tool call at `index`.
    case toolCallArgumentsDelta(index: Int, delta: String)
    /// Completion of the incrementally streamed tool call at `index`.
    case toolCallFinish(index: Int)
}

/// Numbers about one finished generation.
public struct GenerationSummary: Sendable {
    public enum Finish: String, Sendable { case stop, length, loop, cancelled }
    public var promptTokens = 0
    public var generatedTokens = 0
    public var reasoningTokens = 0
    public var promptSeconds: Double = 0
    public var generateSeconds: Double = 0
    public var finish = Finish.stop
    /// The client stop sequence that terminated generation, when applicable.
    public var matchedStopSequence: String? = nil
    /// Prompt tokens taken from the cache instead of being read again.
    public var reusedTokens = 0
    /// Tokens the MTP head and the context copy drafted, and how many of them the model accepted.
    public var draftedTokens = 0
    public var acceptedDraftTokens = 0
    /// The part of the drafts that the context copy made, and how many of them the model accepted.
    public var copiedTokens = 0
    public var acceptedCopiedTokens = 0
    /// With `expert_memory_gb`: the experts that the steps used, counted once per layer and step, how many
    /// of them came from the SSD, and their size.
    public var usedExperts = 0
    public var readExperts = 0
    public var expertBytesRead = 0
    public var cacheDecision = CacheDecision.miss
    /// What the cache did, for the log line: miss, hit, branch, or disk.
    public var cache: String { cacheDecision.rawValue }

    /// Whether something other than the model ended the generation, so that its last tool call can be unfinished.
    public var isCutOff: Bool { finish != .stop }

    /// The value of `oiu_stop_detail`, for a reason that the finish reasons of the APIs cannot express.
    ///
    /// A loop has no finish reason of its own, because clients can refuse a value they do not know.
    var stopDetail: OrderedJSON? { finish == .loop ? "loop" : nil }

    /// Creates a generation summary with optional initial values.
    public init(
        promptTokens: Int = 0, generatedTokens: Int = 0, reasoningTokens: Int = 0,
        promptSeconds: Double = 0, generateSeconds: Double = 0, finish: Finish = .stop,
        matchedStopSequence: String? = nil,
        reusedTokens: Int = 0, draftedTokens: Int = 0, acceptedDraftTokens: Int = 0,
        copiedTokens: Int = 0, acceptedCopiedTokens: Int = 0, cacheDecision: CacheDecision = .miss
    ) {
        self.promptTokens = promptTokens
        self.generatedTokens = generatedTokens
        self.reasoningTokens = reasoningTokens
        self.promptSeconds = promptSeconds
        self.generateSeconds = generateSeconds
        self.finish = finish
        self.matchedStopSequence = matchedStopSequence
        self.reusedTokens = reusedTokens
        self.draftedTokens = draftedTokens
        self.acceptedDraftTokens = acceptedDraftTokens
        self.copiedTokens = copiedTokens
        self.acceptedCopiedTokens = acceptedCopiedTokens
        self.cacheDecision = cacheDecision
    }
}

/// Abstract outbound HTTP response writer used by `OIUProtocol` response formatters so
/// `OIUProtocol` stays free of SwiftNIO dependencies.
public protocol ResponseSink: Sendable {
    var headSent: Bool { get async }
    var lastWrite: ContinuousClock.Instant { get async }
    func head(status: Int, headers: [(String, String)]) async
    func body(_ text: String) async
    func end() async
    func json(status: Int, _ value: OrderedJSON, headers: [(String, String)]) async
    func error(_ error: APIError, format: APIFormat) async
}

extension ResponseSink {
    /// Writes a JSON response with no extra headers.
    public func json(status: Int, _ value: OrderedJSON) async {
        await json(status: status, value, headers: [])
    }

    /// Writes an OpenAI-formatted API error response.
    public func error(_ error: APIError) async {
        await self.error(error, format: .openAIChat)
    }

    /// Opens a stream of Server-Sent Events. Sending the headers before the answer lets clients tell waiting from a failed connection.
    func startEventStream() async {
        await head(
            status: 200,
            headers: [("content-type", "text/event-stream"), ("cache-control", "no-cache")])
    }

    /// Calls `send` whenever nothing was written for `interval`, until the task is cancelled. Without it, a client can give up on a request that waits in the queue or reads a long prompt.
    func keepAlive(interval: Duration, pollInterval: Duration, send: @Sendable () async -> Void) async {
        while !Task.isCancelled {
            try? await Task.sleep(for: pollInterval)
            if Task.isCancelled { return }
            if await lastWrite.duration(to: .now) >= interval {
                await send()
            }
        }
    }

    /// Keeps a quiet stream open with comments, which every client of Server-Sent Events skips.
    func keepAliveWithComments(interval: Duration, pollInterval: Duration) async {
        await keepAlive(interval: interval, pollInterval: pollInterval) { await body(": waiting\n\n") }
    }
}

/// Writes one generation response (streaming or single JSON) in a specific API format.
public protocol GenerationResponse: Actor {
    func start() async
    func onCachePlan(reusedTokens: Int) async
    func keepAlive(interval: Duration, pollInterval: Duration) async
    func event(_ event: EngineEvent) async
    @discardableResult
    func finish(_ summary: GenerationSummary) async -> String
    func fail(_ error: APIError) async
}

extension GenerationResponse {
    /// Default 15-second keep-alive cadence checked every 5 seconds.
    public func keepAlive() async {
        await keepAlive(interval: .seconds(15), pollInterval: .seconds(5))
    }

    /// Receives the expected cache reuse count computed under the engine lock before prefill starts.
    public func onCachePlan(reusedTokens _: Int) async {}
}

/// Turns engine events into the OpenAI response: Server-Sent Events when the
/// request streams, one JSON object when it does not.
public actor ChatResponse: GenerationResponse {
    let writer: any ResponseSink
    let model: String
    let stream: Bool
    let includeUsage: Bool
    let includeLogprobs: Bool
    public let id = "chatcmpl-" + randomHex(24)
    public let created = Int(Date().timeIntervalSince1970)
    private var content = ""
    private var contentLogprobs: [TokenLogProbability] = []
    private var reasoning = ""
    private var toolCalls: [OrderedJSON] = []
    private var activeToolCall: (index: Int, id: String, name: String, arguments: String)?
    private var toolCallCount = 0

    /// Creates an OpenAI Chat Completions response formatter backed by `writer`.
    public init(
        writer: any ResponseSink, model: String, stream: Bool, includeUsage: Bool, includeLogprobs: Bool = false
    ) {
        self.writer = writer
        self.model = model
        self.stream = stream
        self.includeUsage = includeUsage
        self.includeLogprobs = includeLogprobs
    }

    /// Send the role immediately so clients can distinguish queueing from a failed connection.
    public func start() async {
        await writer.startEventStream()
        await send(delta: ["role": "assistant", "content": ""])
    }

    /// Keep a quiet stream open only while the request task group is active.
    public func keepAlive(interval: Duration = .seconds(15), pollInterval: Duration = .seconds(5)) async {
        await writer.keepAliveWithComments(interval: interval, pollInterval: pollInterval)
    }

    /// Only a single JSON response needs to retain the complete answer.
    public func event(_ event: EngineEvent) async {
        switch event {
        case .content(let text):
            if stream { await send(delta: ["content": .string(text)]) } else { content += text }
        case .contentWithLogprobs(let text, let entries):
            if stream {
                await send(delta: ["content": .string(text)], logprobs: entries)
            } else {
                content += text
                contentLogprobs.append(contentsOf: entries)
            }
        case .reasoning(let text):
            if stream { await send(delta: ["reasoning_content": .string(text)]) } else { reasoning += text }
        case .toolCall(let name, let arguments):
            let call: OrderedJSON = .object([
                "index": .int(toolCallCount), "id": .string("call_" + randomHex(24)), "type": "function",
                "function": .object(["name": .string(name), "arguments": .string(arguments)]),
            ])
            toolCallCount += 1
            if stream { await send(delta: ["tool_calls": .array([call])]) } else { toolCalls.append(call) }
        case .toolCallStart(let index, let id, let name):
            toolCallCount += 1
            if stream {
                let startCall: OrderedJSON = .object([
                    "index": .int(index), "id": .string(id), "type": "function",
                    "function": .object(["name": .string(name), "arguments": ""]),
                ])
                await send(delta: ["tool_calls": .array([startCall])])
            } else {
                keepActiveToolCall()
                activeToolCall = (index, id, name, "")
            }
        case .toolCallArgumentsDelta(let index, let delta):
            guard !delta.isEmpty else { return }
            if stream {
                let deltaCall: OrderedJSON = .object([
                    "index": .int(index),
                    "function": .object(["arguments": .string(delta)]),
                ])
                await send(delta: ["tool_calls": .array([deltaCall])])
            } else if var active = activeToolCall {
                active.arguments.append(delta)
                activeToolCall = active
            }
        case .toolCallFinish:
            keepActiveToolCall()
        }
    }

    /// Moves the open call of a single JSON response, if there is one, to the finished calls.
    private func keepActiveToolCall() {
        guard let active = activeToolCall else { return }
        activeToolCall = nil
        toolCalls.append(
            .object([
                "index": .int(active.index), "id": .string(active.id), "type": "function",
                "function": .object(["name": .string(active.name), "arguments": .string(active.arguments)]),
            ]))
    }

    /// Sends the end of the response and returns the finish reason it used.
    @discardableResult
    public func finish(_ summary: GenerationSummary) async -> String {
        // A cut-off wins over tool calls, so that no client runs the calls of an unfinished response.
        let finishReason: String = summary.isCutOff ? "length" : toolCallCount > 0 ? "tool_calls" : "stop"
        let usage: OrderedJSON = .object([
            "prompt_tokens": .int(summary.promptTokens),
            "completion_tokens": .int(summary.generatedTokens),
            "total_tokens": .int(summary.promptTokens + summary.generatedTokens),
            "prompt_tokens_details": .object(["cached_tokens": .int(summary.reusedTokens)]),
            "completion_tokens_details": .object(["reasoning_tokens": .int(summary.reasoningTokens)]),
        ])
        if stream {
            await send(delta: [:], finishReason: finishReason, stopDetail: summary.stopDetail)
            if includeUsage { await send(["choices": .array([]), "usage": usage]) }
            await writer.body("data: [DONE]\n\n")
            await writer.end()
            return finishReason
        }
        if summary.isCutOff {
            activeToolCall = nil
        } else {
            keepActiveToolCall()
        }
        var message: OrderedObject = [
            "role": "assistant", "content": content.isEmpty && !toolCalls.isEmpty ? .null : .string(content),
        ]
        if !reasoning.isEmpty { message["reasoning_content"] = .string(reasoning) }
        if !toolCalls.isEmpty {
            message["tool_calls"] = .array(
                toolCalls.map { call in
                    guard var object = call.object else { return call }
                    object.removeValue(forKey: "index")
                    return .object(object)
                })
        }
        var choice: OrderedObject = [
            "index": 0, "message": .object(message), "finish_reason": .string(finishReason),
        ]
        if let stopDetail = summary.stopDetail { choice["oiu_stop_detail"] = stopDetail }
        if includeLogprobs {
            choice["logprobs"] = .object(["content": .array(contentLogprobs.map(\.json))])
        }
        await writer.json(
            status: 200,
            .object([
                "id": .string(id), "object": "chat.completion", "created": .int(created), "model": .string(model),
                "choices": .array([.object(choice)]),
                "usage": usage,
            ]))
        return finishReason
    }

    /// An error after the stream has started goes out as a final data line.
    public func fail(_ error: APIError) async {
        if await writer.headSent {
            await writer.body("data: \(error.json.serialized)\n\n")
            await writer.end()
        } else {
            await writer.error(error)
        }
    }

    /// Emits one streaming delta chunk, attaching `logprobs` when enabled for this request.
    private func send(
        delta: OrderedObject, logprobs: [TokenLogProbability]? = nil, finishReason: String? = nil,
        stopDetail: OrderedJSON? = nil
    ) async {
        var choice: OrderedObject = [
            "index": 0, "delta": .object(delta),
            "finish_reason": finishReason.map(OrderedJSON.string) ?? .null,
        ]
        if let stopDetail { choice["oiu_stop_detail"] = stopDetail }
        if includeLogprobs {
            if let logprobs, !logprobs.isEmpty {
                choice["logprobs"] = .object(["content": .array(logprobs.map(\.json))])
            } else {
                choice["logprobs"] = .null
            }
        }
        await send(["choices": .array([.object(choice)])])
    }

    /// Wraps `fields` in an OpenAI chat completion chunk and writes it as an SSE data frame.
    private func send(_ fields: OrderedObject) async {
        var chunk: OrderedObject = [
            "id": .string(id), "object": "chat.completion.chunk", "created": .int(created), "model": .string(model),
        ]
        chunk.merge(fields) { _, new in new }
        await writer.body("data: \(OrderedJSON.object(chunk).serialized)\n\n")
    }
}

/// Generates `length` lowercase hexadecimal characters using the system random generator.
public func randomHex(_ length: Int) -> String {
    String((0..<length).map { _ in "0123456789abcdef".randomElement()! })
}
