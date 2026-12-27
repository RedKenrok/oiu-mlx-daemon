import CryptoKit
import Foundation

/// Parses Anthropic Messages API requests (`/v1/messages` and `/v1/messages/count_tokens`) into the shared template-ready `ChatRequest`.
public enum AnthropicRequest {
    /// Parses and validates an Anthropic Messages JSON body.
    public static func parse(_ body: Data, requireMaxTokens: Bool = true) throws -> ChatRequest {
        let json: OrderedJSON
        do {
            json = try OrderedJSON.parse(body)
        } catch {
            throw APIError.invalidRequest("The request body is not valid JSON: \(error)")
        }
        return try parse(json, requireMaxTokens: requireMaxTokens)
    }

    /// Converts a parsed Anthropic JSON object into the shared `ChatRequest`.
    public static func parse(_ json: OrderedJSON, requireMaxTokens: Bool = true) throws -> ChatRequest {
        guard json.object != nil else {
            throw APIError.invalidRequest("The request body must be a JSON object.")
        }
        guard let model = json["model"]?.string, !model.isEmpty else {
            throw APIError.invalidRequest("Missing \"model\".")
        }
        let maxTokens = try ChatRequest.optionalInt(json["max_tokens"], named: "max_tokens")
        if requireMaxTokens, maxTokens == nil {
            throw APIError.invalidRequest("Missing \"max_tokens\".")
        }
        if let maxTokens, maxTokens < 1 {
            throw APIError.invalidRequest("\"max_tokens\" must be at least 1.")
        }
        guard let rawMessages = json["messages"]?.array, !rawMessages.isEmpty else {
            throw APIError.invalidRequest("\"messages\" must be a non-empty array.")
        }

        var messages: [OrderedJSON] = []
        var images: [InlineImage] = []
        if let rawSystem = json["system"], rawSystem != .null {
            let systemText = try parseSystemContent(rawSystem)
            if !systemText.isEmpty {
                messages.append(.object(["role": "system", "content": .string(systemText)]))
            }
        }
        for (index, rawMessage) in rawMessages.enumerated() {
            messages.append(contentsOf: try convertMessage(rawMessage, index: index, images: &images))
        }
        try InlineImage.validateRequestPixelBudget(images)

        var tools = try parseTools(json["tools"])
        var toolChoice: ChatRequest.ToolChoice = .auto
        if let rawToolChoice = json["tool_choice"], rawToolChoice != .null {
            guard let choiceObject = rawToolChoice.object, let choiceType = choiceObject["type"]?.string else {
                throw APIError.invalidRequest("\"tool_choice\" must be an object with a \"type\".")
            }
            let availableNames = ChatRequest.toolNames(in: tools)
            switch choiceType {
            case "auto":
                toolChoice = .auto
            case "none":
                toolChoice = .none
                tools = nil
            case "any":
                guard !availableNames.isEmpty else {
                    throw APIError.invalidRequest("\"tool_choice\" type \"any\" requires non-empty \"tools\".")
                }
                toolChoice = .required
            case "tool":
                guard let name = choiceObject["name"]?.string, !name.isEmpty else {
                    throw APIError.invalidRequest("\"tool_choice\" type \"tool\" requires a non-empty \"name\".")
                }
                guard availableNames.contains(name) else {
                    throw APIError.invalidRequest("\"tool_choice\" names unknown tool \"\(name)\".")
                }
                toolChoice = .named(name)
            default:
                throw APIError.invalidRequest("\"tool_choice.type\" is not supported.")
            }
        }

        let stream = try ChatRequest.optionalBool(json["stream"], named: "stream") ?? false

        let temperature = try ChatRequest.parseTemperature(json["temperature"])
        let topP = try ChatRequest.parseTopP(json["top_p"])
        let topK = try ChatRequest.parseTopK(json["top_k"])
        let minP = try ChatRequest.parseMinP(json["min_p"])
        let presencePenalty = try ChatRequest.parsePenalty(json["presence_penalty"], named: "presence_penalty")
        let frequencyPenalty = try ChatRequest.parsePenalty(json["frequency_penalty"], named: "frequency_penalty")
        let repetitionPenalty = try ChatRequest.parseRepetitionPenalty(json["repetition_penalty"])
        let stopSequences = try ChatRequest.parseStop(
            json["stop_sequences"], named: "stop_sequences", allowString: false)

        let (reasoningEffort, thinkingBudgetTokens, thinkingRequested) = try parseThinking(
            thinking: json["thinking"], outputConfig: json["output_config"])
        var structuredOutput: ChatRequest.StructuredOutputMode = .none
        if let outputConfig = json["output_config"], outputConfig != .null {
            guard let configObject = outputConfig.object else {
                throw APIError.invalidRequest("\"output_config\" must be an object.")
            }
            if let format = configObject["format"], format != .null {
                structuredOutput = try ChatRequest.parseResponseFormat(format, fieldName: "output_config.format")
            }
        }

        var promptCacheKey: String? = nil
        if let rawMetadata = json["metadata"], rawMetadata != .null {
            guard rawMetadata.object != nil else {
                throw APIError.invalidRequest("\"metadata\" must be an object.")
            }
            promptCacheKey = try ChatRequest.optionalString(rawMetadata["user_id"], named: "metadata.user_id")
        }

        return ChatRequest(
            model: model,
            messages: messages,
            tools: tools,
            toolChoice: toolChoice,
            structuredOutput: structuredOutput,
            stream: stream,
            includeUsage: true,
            maxTokens: maxTokens,
            temperature: temperature,
            topP: topP,
            topK: topK,
            minP: minP,
            presencePenalty: presencePenalty,
            frequencyPenalty: frequencyPenalty,
            repetitionPenalty: repetitionPenalty,
            stopSequences: stopSequences,
            thinkingBudgetTokens: thinkingBudgetTokens,
            thinkingRequested: thinkingRequested,
            templateArguments: OrderedObject(),
            reasoningEffort: reasoningEffort,
            promptCacheKey: promptCacheKey,
            images: images)
    }

    /// Parses top-level `system` as either a plain string or an array of `text` blocks.
    private static func parseSystemContent(_ value: OrderedJSON) throws -> String {
        if let text = value.string {
            return text
        }
        guard let blocks = value.array else {
            throw APIError.invalidRequest("\"system\" must be a string or an array of text blocks.")
        }
        var parts: [String] = []
        for block in blocks {
            guard block.object != nil, block["type"]?.string == "text", let text = block["text"]?.string else {
                throw APIError.invalidRequest("\"system\" blocks must have type \"text\" and a string \"text\".")
            }
            parts.append(text)
        }
        return parts.joined()
    }

    /// Converts one Anthropic `user` or `assistant` message into one or more template-ready messages.
    private static func convertMessage(
        _ message: OrderedJSON, index: Int, images: inout [InlineImage]
    ) throws -> [OrderedJSON] {
        guard let object = message.object, let role = object["role"]?.string else {
            throw APIError.invalidRequest("Message \(index) needs a \"role\".")
        }
        guard role == "user" || role == "assistant" else {
            throw APIError.invalidRequest("Message \(index) has an unsupported role.")
        }
        guard let content = object["content"] else {
            throw APIError.invalidRequest("Message \(index) needs \"content\".")
        }

        if let text = content.string {
            return [.object(["role": .string(role), "content": .string(text)])]
        }
        guard let blocks = content.array else {
            throw APIError.invalidRequest("Message \(index) \"content\" must be a string or an array of blocks.")
        }
        if role == "user" {
            return try convertUserBlocks(blocks, messageIndex: index, images: &images)
        }
        return [try convertAssistantBlocks(blocks, messageIndex: index)]
    }

    /// Converts `user` content blocks: `tool_result` blocks become `tool` messages, and text and
    /// inline image blocks become `user` messages in their original order.
    private static func convertUserBlocks(
        _ blocks: [OrderedJSON], messageIndex: Int, images: inout [InlineImage]
    ) throws -> [OrderedJSON] {
        var result: [OrderedJSON] = []
        var pendingParts: [OrderedJSON] = []
        var pendingHasImages = false

        /// Flushes accumulated text and image blocks as one `user` message while preserving block order.
        func flushUserContent() {
            guard !pendingParts.isEmpty else { return }
            if pendingHasImages {
                result.append(.object(["role": "user", "content": .array(pendingParts)]))
            } else {
                let text = pendingParts.compactMap { $0["text"]?.string }.joined()
                result.append(.object(["role": "user", "content": .string(text)]))
            }
            pendingParts = []
            pendingHasImages = false
        }

        for block in blocks {
            guard let blockObject = block.object, let type = blockObject["type"]?.string else {
                throw APIError.invalidRequest("Message \(messageIndex) has a content block without \"type\".")
            }
            switch type {
            case "text":
                guard let text = blockObject["text"]?.string else {
                    throw APIError.invalidRequest("Message \(messageIndex) has a text block without \"text\".")
                }
                if !text.isEmpty {
                    pendingParts.append(.object(["type": "text", "text": .string(text)]))
                }
            case "image":
                images.append(try parseImageBlock(blockObject, messageIndex: messageIndex))
                pendingParts.append(.object(["type": "image"]))
                pendingHasImages = true
            case "tool_result":
                flushUserContent()
                guard let toolUseID = blockObject["tool_use_id"]?.string, !toolUseID.isEmpty else {
                    throw APIError.invalidRequest("Message \(messageIndex) has a tool_result without \"tool_use_id\".")
                }
                let output = try parseToolResultContent(
                    blockObject["content"], messageIndex: messageIndex, images: &images)
                result.append(
                    .object([
                        "role": "tool",
                        "tool_call_id": .string(toolUseID),
                        "content": output,
                    ]))
            case "document", "compaction":
                throw APIError.invalidRequest(
                    "Message \(messageIndex) has an unsupported content block type. Only text, image and tool_result are supported."
                )
            default:
                throw APIError.invalidRequest("Message \(messageIndex) has an unsupported content block type.")
            }
        }
        flushUserContent()
        if result.isEmpty {
            result.append(.object(["role": "user", "content": ""]))
        }
        return result
    }

    /// Parses one Anthropic `image` content block (`source.type == "base64"`), refusing remote URLs.
    private static func parseImageBlock(
        _ blockObject: OrderedObject, messageIndex: Int
    ) throws -> InlineImage {
        guard let source = blockObject["source"]?.object, let sourceType = source["type"]?.string else {
            throw APIError.invalidRequest("Message \(messageIndex) image block needs a \"source\" with \"type\".")
        }
        if sourceType == "url" {
            throw APIError.invalidRequest(
                "Remote image URLs are not supported. Send inline base64 image data instead.")
        }
        guard sourceType == "base64",
            let mediaType = source["media_type"]?.string, !mediaType.isEmpty,
            let data = source["data"]?.string, !data.isEmpty
        else {
            throw APIError.invalidRequest(
                "Message \(messageIndex) image source must have type \"base64\" with \"media_type\" and \"data\".")
        }
        return try InlineImage.parseBase64(mediaType: mediaType, base64Data: data)
    }

    /// Extracts text and inline images from a `tool_result` block's `content`.
    private static func parseToolResultContent(
        _ value: OrderedJSON?, messageIndex: Int, images: inout [InlineImage]
    ) throws -> OrderedJSON {
        guard let value, value != .null else { return .string("") }
        if let text = value.string {
            return .string(text)
        }
        guard let blocks = value.array else {
            throw APIError.invalidRequest(
                "Message \(messageIndex) tool_result \"content\" must be a string or an array of blocks.")
        }
        var textParts: [String] = []
        var contentParts: [OrderedJSON] = []
        var hasImages = false
        for block in blocks {
            guard let blockObject = block.object, let type = blockObject["type"]?.string else {
                throw APIError.invalidRequest("Message \(messageIndex) tool_result block needs a \"type\".")
            }
            switch type {
            case "text":
                guard let text = blockObject["text"]?.string else {
                    throw APIError.invalidRequest(
                        "Message \(messageIndex) tool_result text block needs string \"text\".")
                }
                textParts.append(text)
                if !contentParts.isEmpty {
                    contentParts.append(.object(["type": "text", "text": .string("\n\n" + text)]))
                } else {
                    contentParts.append(.object(["type": "text", "text": .string(text)]))
                }
            case "image":
                images.append(try parseImageBlock(blockObject, messageIndex: messageIndex))
                contentParts.append(.object(["type": "image"]))
                hasImages = true
            default:
                throw APIError.invalidRequest(
                    "Message \(messageIndex) tool_result only supports text and image content blocks.")
            }
        }
        return hasImages ? .array(contentParts) : .string(textParts.joined(separator: "\n\n"))
    }

    /// Converts `assistant` content blocks into one assistant message with optional `reasoning_content` and `tool_calls`.
    private static func convertAssistantBlocks(_ blocks: [OrderedJSON], messageIndex: Int) throws -> OrderedJSON {
        var textParts: [String] = []
        var reasoningParts: [String] = []
        var toolCalls: [OrderedJSON] = []

        for block in blocks {
            guard let blockObject = block.object, let type = blockObject["type"]?.string else {
                throw APIError.invalidRequest("Message \(messageIndex) has a content block without \"type\".")
            }
            switch type {
            case "text":
                guard let text = blockObject["text"]?.string else {
                    throw APIError.invalidRequest("Message \(messageIndex) has a text block without \"text\".")
                }
                textParts.append(text)
            case "thinking":
                guard let thinking = blockObject["thinking"]?.string else {
                    throw APIError.invalidRequest("Message \(messageIndex) has a thinking block without \"thinking\".")
                }
                reasoningParts.append(thinking)
            case "redacted_thinking":
                // Redacted thinking holds opaque server data with no readable text for local chat templates.
                continue
            case "tool_use":
                guard let identifier = blockObject["id"]?.string, !identifier.isEmpty,
                    let name = blockObject["name"]?.string, !name.isEmpty,
                    let input = blockObject["input"], input.object != nil
                else {
                    throw APIError.invalidRequest(
                        "Message \(messageIndex) tool_use needs string \"id\", string \"name\", and object \"input\".")
                }
                // Serialize preserving key order; ModelAdapter.qwen parses it back into an OrderedJSON object.
                toolCalls.append(
                    .object([
                        "id": .string(identifier),
                        "type": "function",
                        "function": .object([
                            "name": .string(name),
                            "arguments": .string(input.serialized),
                        ]),
                    ]))
            default:
                throw APIError.invalidRequest(
                    "Message \(messageIndex) has an unsupported assistant content block type.")
            }
        }

        var assistant: OrderedObject = [
            "role": "assistant",
            "content": .string(textParts.joined()),
        ]
        if !reasoningParts.isEmpty {
            assistant["reasoning_content"] = .string(reasoningParts.joined(separator: "\n\n"))
        }
        if !toolCalls.isEmpty {
            assistant["tool_calls"] = .array(toolCalls)
        }
        return .object(assistant)
    }

    /// Converts Anthropic tool definitions (`{name, description, input_schema}`) to the OpenAI function tool shape while keeping `input_schema` key order.
    private static func parseTools(_ value: OrderedJSON?) throws -> [OrderedJSON]? {
        guard let value, value != .null else { return nil }
        guard let rawTools = value.array else {
            throw APIError.invalidRequest("\"tools\" must be an array.")
        }
        if rawTools.isEmpty { return nil }
        var converted: [OrderedJSON] = []
        converted.reserveCapacity(rawTools.count)
        for (index, rawTool) in rawTools.enumerated() {
            guard let toolObject = rawTool.object, let name = toolObject["name"]?.string, !name.isEmpty else {
                throw APIError.invalidRequest("Tool \(index) needs a non-empty \"name\".")
            }
            var function: OrderedObject = ["name": .string(name)]
            if let description = toolObject["description"], description != .null {
                guard let text = description.string else {
                    throw APIError.invalidRequest("Tool \(index) \"description\" must be a string.")
                }
                function["description"] = .string(text)
            }
            if let schema = toolObject["input_schema"], schema != .null {
                guard schema.object != nil else {
                    throw APIError.invalidRequest("Tool \(index) \"input_schema\" must be an object.")
                }
                function["parameters"] = schema
            }
            converted.append(.object(["type": "function", "function": .object(function)]))
        }
        return converted
    }

    /// Maps Anthropic `thinking` and `output_config.effort` into `reasoningEffort`, `thinkingBudgetTokens`, and `thinkingRequested`.
    private static func parseThinking(
        thinking: OrderedJSON?, outputConfig: OrderedJSON?
    ) throws -> (reasoningEffort: String?, thinkingBudgetTokens: Int?, thinkingRequested: Bool?) {
        var outputEffort: String? = nil
        if let outputConfig, outputConfig != .null {
            guard outputConfig.object != nil else {
                throw APIError.invalidRequest("\"output_config\" must be an object.")
            }
            outputEffort = try ChatRequest.optionalString(outputConfig["effort"], named: "output_config.effort")
        }

        if let thinking, thinking != .null {
            guard let thinkingObject = thinking.object, let type = thinkingObject["type"]?.string else {
                throw APIError.invalidRequest("\"thinking\" must be an object with a \"type\".")
            }
            switch type {
            case "disabled":
                return ("none", nil, false)
            case "enabled":
                let budget = try ChatRequest.optionalInt(
                    thinkingObject["budget_tokens"], named: "thinking.budget_tokens")
                if let budget, budget < 1 {
                    throw APIError.invalidRequest("\"thinking.budget_tokens\" must be at least 1.")
                }
                return (outputEffort ?? "high", budget, true)
            case "adaptive":
                return (outputEffort ?? "high", nil, true)
            default:
                throw APIError.invalidRequest("\"thinking.type\" must be \"enabled\", \"disabled\", or \"adaptive\".")
            }
        }

        if let outputEffort {
            return (outputEffort, nil, nil)
        }
        return (nil, nil, nil)
    }
}

/// Turns engine events into an Anthropic Messages response: Server-Sent Events when streaming, or one `message` JSON object when not.
public actor AnthropicResponse: GenerationResponse {
    /// Tracks the currently streaming content block so transitions close the previous block cleanly.
    private enum OpenBlock {
        case thinking(index: Int)
        case text(index: Int)
        case toolUse(index: Int)
    }

    /// Identifies the kind of open non-streaming block whose text is buffered in `openCollectedText`.
    private enum OpenCollectedKind {
        case thinking
        case text
    }

    /// Retained content blocks for non-streaming JSON responses.
    private enum CollectedBlock {
        case thinking(String)
        case text(String)
        case toolUse(id: String, name: String, input: OrderedJSON)
    }

    let writer: any ResponseSink
    let model: String
    let stream: Bool
    let promptTokens: Int
    let deferMessageStart: Bool
    let id = "msg_" + randomHex(24)

    private var messageStartSent = false
    private var openBlock: OpenBlock?
    private var openThinkingHasher: SHA256?
    private var nextBlockIndex = 0
    private var toolCallCount = 0
    private var openCollectedKind: OpenCollectedKind?
    private var openCollectedText = ""
    private var openCollectedToolUse: (id: String, name: String, arguments: String)?
    private var collected: [CollectedBlock] = []

    /// Creates a response writer for one `/v1/messages` request.
    public init(
        writer: any ResponseSink, model: String, stream: Bool, promptTokens: Int,
        deferMessageStart: Bool = false
    ) {
        self.writer = writer
        self.model = model
        self.stream = stream
        self.promptTokens = promptTokens
        self.deferMessageStart = deferMessageStart
    }

    /// Sends SSE headers immediately; emits `message_start` now unless deferred until the cache plan runs.
    public func start() async {
        await writer.head(
            status: 200,
            headers: [("content-type", "text/event-stream"), ("cache-control", "no-cache")])
        if !deferMessageStart {
            await emitMessageStart(expectedReusedTokens: 0)
        }
    }

    /// Emits `message_start` with the expected cache reuse split computed inside the engine lock.
    public func onCachePlan(reusedTokens: Int) async {
        guard stream else { return }
        await emitMessageStart(expectedReusedTokens: reusedTokens)
    }

    /// Sends the Anthropic `message_start` event at most once with the expected cached/uncached split.
    public func emitMessageStart(expectedReusedTokens: Int) async {
        guard stream, !messageStartSent else { return }
        messageStartSent = true
        let clampedReused = min(max(0, expectedReusedTokens), promptTokens)
        let uncachedInput = max(0, promptTokens - clampedReused)
        let message: OrderedJSON = .object([
            "id": .string(id),
            "type": "message",
            "role": "assistant",
            "content": .array([]),
            "model": .string(model),
            "stop_reason": .null,
            "stop_sequence": .null,
            "usage": .object([
                "input_tokens": .int(uncachedInput),
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": .int(clampedReused),
                "output_tokens": 0,
            ]),
        ])
        await sendEvent("message_start", payload: .object(["type": "message_start", "message": message]))
    }

    /// Sends Anthropic `ping` events every `interval` while the request waits in the queue or reads a long prompt.
    public func keepAlive(interval: Duration = .seconds(15), pollInterval: Duration = .seconds(5)) async {
        while !Task.isCancelled {
            try? await Task.sleep(for: pollInterval)
            if Task.isCancelled { return }
            if await writer.lastWrite.duration(to: .now) >= interval {
                await sendEvent("ping", payload: .object(["type": "ping"]))
            }
        }
    }

    /// Converts one engine event into Anthropic content blocks or SSE deltas.
    public func event(_ event: EngineEvent) async {
        if stream, !messageStartSent {
            await emitMessageStart(expectedReusedTokens: 0)
        }
        switch event {
        case .reasoning(let piece):
            if stream {
                await streamReasoning(piece)
            } else {
                appendCollectedReasoning(piece)
            }
        case .content(let piece), .contentWithLogprobs(let piece, _):
            if stream {
                await streamText(piece)
            } else {
                appendCollectedText(piece)
            }
        case .toolCall(let name, let arguments):
            let callID = "toolu_" + randomHex(24)
            let inputObject = Self.parseToolInputObject(arguments)
            toolCallCount += 1
            if stream {
                await closeOpenBlock()
                let index = nextBlockIndex
                nextBlockIndex += 1
                await sendEvent(
                    "content_block_start",
                    payload: .object([
                        "type": "content_block_start",
                        "index": .int(index),
                        "content_block": .object([
                            "type": "tool_use",
                            "id": .string(callID),
                            "name": .string(name),
                            "input": .object([:]),
                        ]),
                    ]))
                await sendEvent(
                    "content_block_delta",
                    payload: .object([
                        "type": "content_block_delta",
                        "index": .int(index),
                        "delta": .object([
                            "type": "input_json_delta",
                            "partial_json": .string(inputObject.serialized),
                        ]),
                    ]))
                await sendEvent(
                    "content_block_stop",
                    payload: .object(["type": "content_block_stop", "index": .int(index)]))
            } else {
                flushCollectedBlock()
                collected.append(.toolUse(id: callID, name: name, input: inputObject))
            }
        case .toolCallStart(_, let id, let name):
            let callID = id.hasPrefix("toolu_") ? id : "toolu_" + randomHex(24)
            toolCallCount += 1
            if stream {
                await closeOpenBlock()
                let index = nextBlockIndex
                nextBlockIndex += 1
                openBlock = .toolUse(index: index)
                await sendEvent(
                    "content_block_start",
                    payload: .object([
                        "type": "content_block_start",
                        "index": .int(index),
                        "content_block": .object([
                            "type": "tool_use",
                            "id": .string(callID),
                            "name": .string(name),
                            "input": .object([:]),
                        ]),
                    ]))
            } else {
                flushCollectedBlock()
                openCollectedToolUse = (callID, name, "")
            }
        case .toolCallArgumentsDelta(_, let delta):
            guard !delta.isEmpty else { return }
            if stream {
                if case .toolUse(let index) = openBlock {
                    await sendEvent(
                        "content_block_delta",
                        payload: .object([
                            "type": "content_block_delta",
                            "index": .int(index),
                            "delta": .object([
                                "type": "input_json_delta",
                                "partial_json": .string(delta),
                            ]),
                        ]))
                }
            } else if var openTool = openCollectedToolUse {
                openTool.arguments.append(delta)
                openCollectedToolUse = openTool
            }
        case .toolCallFinish:
            if stream {
                if case .toolUse = openBlock {
                    await closeOpenBlock()
                }
            } else if let openTool = openCollectedToolUse {
                openCollectedToolUse = nil
                collected.append(
                    .toolUse(
                        id: openTool.id, name: openTool.name,
                        input: Self.parseToolInputObject(openTool.arguments)))
            }
        }
    }

    /// Finishes the response with Anthropic stop_reason and split input/cache usage, returning the stop reason.
    @discardableResult
    public func finish(_ summary: GenerationSummary) async -> String {
        let matchedStop = toolCallCount == 0 ? summary.matchedStopSequence : nil
        let stopReason: String
        let stopSequenceJSON: OrderedJSON
        // A cut-off wins over tool calls, so that no client runs the calls of an unfinished response.
        if summary.isCutOff {
            stopReason = "max_tokens"
            stopSequenceJSON = .null
        } else if toolCallCount > 0 {
            stopReason = "tool_use"
            stopSequenceJSON = .null
        } else if let matchedStop {
            stopReason = "stop_sequence"
            stopSequenceJSON = .string(matchedStop)
        } else {
            stopReason = "end_turn"
            stopSequenceJSON = .null
        }
        // Anthropic reports uncached input, cache reads, and cache writes separately so total input is their sum.
        let uncachedInput = max(0, summary.promptTokens - summary.reusedTokens)
        let usage: OrderedJSON = .object([
            "input_tokens": .int(uncachedInput),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": .int(summary.reusedTokens),
            "output_tokens": .int(summary.generatedTokens),
        ])
        if stream {
            if !messageStartSent {
                await emitMessageStart(expectedReusedTokens: summary.reusedTokens)
            }
            await closeOpenBlock()
            var delta: OrderedObject = ["stop_reason": .string(stopReason), "stop_sequence": stopSequenceJSON]
            if let stopDetail = summary.stopDetail { delta["oiu_stop_detail"] = stopDetail }
            await sendEvent(
                "message_delta",
                payload: .object([
                    "type": "message_delta",
                    "delta": .object(delta),
                    "usage": usage,
                ]))
            await sendEvent("message_stop", payload: .object(["type": "message_stop"]))
            await writer.end()
            return stopReason
        }

        if summary.isCutOff { openCollectedToolUse = nil }
        flushCollectedBlock()
        let contentBlocks: [OrderedJSON] = collected.map { block in
            switch block {
            case .thinking(let text):
                return .object([
                    "type": "thinking",
                    "thinking": .string(text),
                    "signature": .string(Self.signature(for: text)),
                ])
            case .text(let text):
                return .object(["type": "text", "text": .string(text)])
            case .toolUse(let identifier, let name, let input):
                return .object([
                    "type": "tool_use",
                    "id": .string(identifier),
                    "name": .string(name),
                    "input": input,
                ])
            }
        }
        var message: OrderedObject = [
            "id": .string(id),
            "type": "message",
            "role": "assistant",
            "content": .array(contentBlocks),
            "model": .string(model),
            "stop_reason": .string(stopReason),
            "stop_sequence": stopSequenceJSON,
            "usage": usage,
        ]
        if let stopDetail = summary.stopDetail { message["oiu_stop_detail"] = stopDetail }
        await writer.json(status: 200, .object(message))
        return stopReason
    }

    /// Sends an Anthropic error either as an SSE `error` event (after headers went out) or as an HTTP error response.
    public func fail(_ error: APIError) async {
        if await writer.headSent {
            await sendEvent("error", payload: error.json(for: .anthropicMessages))
            await writer.end()
        } else {
            await writer.error(error, format: .anthropicMessages)
        }
    }

    /// Opens or extends a streaming `thinking` content block, hashing pieces incrementally for the closing signature.
    private func streamReasoning(_ piece: String) async {
        let index: Int
        if case .thinking(let openIndex) = openBlock {
            index = openIndex
            openThinkingHasher?.update(data: Data(piece.utf8))
        } else {
            await closeOpenBlock()
            index = nextBlockIndex
            nextBlockIndex += 1
            openBlock = .thinking(index: index)
            var hasher = SHA256()
            hasher.update(data: Data(piece.utf8))
            openThinkingHasher = hasher
            await sendEvent(
                "content_block_start",
                payload: .object([
                    "type": "content_block_start",
                    "index": .int(index),
                    "content_block": .object(["type": "thinking", "thinking": ""]),
                ]))
        }
        await sendEvent(
            "content_block_delta",
            payload: .object([
                "type": "content_block_delta",
                "index": .int(index),
                "delta": .object(["type": "thinking_delta", "thinking": .string(piece)]),
            ]))
    }

    /// Opens or extends a streaming `text` content block.
    private func streamText(_ piece: String) async {
        let index: Int
        if case .text(let openIndex) = openBlock {
            index = openIndex
        } else {
            await closeOpenBlock()
            index = nextBlockIndex
            nextBlockIndex += 1
            openBlock = .text(index: index)
            await sendEvent(
                "content_block_start",
                payload: .object([
                    "type": "content_block_start",
                    "index": .int(index),
                    "content_block": .object(["type": "text", "text": ""]),
                ]))
        }
        await sendEvent(
            "content_block_delta",
            payload: .object([
                "type": "content_block_delta",
                "index": .int(index),
                "delta": .object(["type": "text_delta", "text": .string(piece)]),
            ]))
    }

    /// Closes the open streaming block, emitting a `signature_delta` first when closing a `thinking` block.
    private func closeOpenBlock() async {
        guard let open = openBlock else { return }
        openBlock = nil
        switch open {
        case .thinking(let index):
            let hasher = openThinkingHasher ?? SHA256()
            openThinkingHasher = nil
            let signature = Data(hasher.finalize()).base64EncodedString()
            // uio and Anthropic replay validators require a non-empty signature on every thinking block.
            await sendEvent(
                "content_block_delta",
                payload: .object([
                    "type": "content_block_delta",
                    "index": .int(index),
                    "delta": .object(["type": "signature_delta", "signature": .string(signature)]),
                ]))
            await sendEvent(
                "content_block_stop", payload: .object(["type": "content_block_stop", "index": .int(index)]))
        case .text(let index), .toolUse(let index):
            await sendEvent(
                "content_block_stop", payload: .object(["type": "content_block_stop", "index": .int(index)]))
        }
    }

    /// Appends reasoning text in place to the open non-streaming thinking block.
    private func appendCollectedReasoning(_ piece: String) {
        if openCollectedKind != .thinking {
            flushCollectedBlock()
            openCollectedKind = .thinking
        }
        openCollectedText.append(piece)
    }

    /// Appends answer text in place to the open non-streaming text block.
    private func appendCollectedText(_ piece: String) {
        if openCollectedKind != .text {
            flushCollectedBlock()
            openCollectedKind = .text
        }
        openCollectedText.append(piece)
    }

    /// Moves any open non-streaming block buffer into `collected` before switching block kinds or finishing.
    private func flushCollectedBlock() {
        if let openTool = openCollectedToolUse {
            openCollectedToolUse = nil
            collected.append(
                .toolUse(
                    id: openTool.id, name: openTool.name,
                    input: Self.parseToolInputObject(openTool.arguments)))
        }
        guard let kind = openCollectedKind else { return }
        let text = openCollectedText
        openCollectedKind = nil
        openCollectedText = ""
        switch kind {
        case .thinking:
            collected.append(.thinking(text))
        case .text:
            collected.append(.text(text))
        }
    }

    /// Writes one named Server-Sent Event frame (`event:` followed by `data:`).
    private func sendEvent(_ name: String, payload: OrderedJSON) async {
        await writer.body("event: \(name)\ndata: \(payload.serialized)\n\n")
    }

    /// Produces a deterministic non-empty opaque signature for a thinking block so clients such as uio can replay turns.
    static func signature(for thinking: String) -> String {
        let digest = SHA256.hash(data: Data(thinking.utf8))
        return Data(digest).base64EncodedString()
    }

    /// Parses tool arguments into a JSON object, wrapping non-object JSON under `{"arguments": ...}` so Anthropic `tool_use.input` is always an object.
    static func parseToolInputObject(_ arguments: String) -> OrderedJSON {
        if let parsed = try? OrderedJSON.parse(arguments), parsed.object != nil {
            return parsed
        }
        return .object(["arguments": .string(arguments)])
    }
}
