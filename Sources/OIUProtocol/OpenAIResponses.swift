import Foundation

/// Parses stateless OpenAI Responses API requests (`POST /v1/responses`) into the shared template-ready `ChatRequest`.
public enum ResponsesRequest {
    /// Accumulates adjacent assistant-turn items (`reasoning`, assistant `message`, `function_call`) so templates see one assistant message per turn.
    private struct PendingAssistantTurn {
        var contentParts: [String] = []
        var reasoningParts: [String] = []
        var toolCalls: [OrderedJSON] = []

        var isEmpty: Bool {
            contentParts.isEmpty && reasoningParts.isEmpty && toolCalls.isEmpty
        }

        /// Converts the accumulated assistant items into one template-ready assistant message.
        func toMessage() -> OrderedJSON {
            var assistant: OrderedObject = [
                "role": "assistant",
                "content": .string(contentParts.joined()),
            ]
            if !reasoningParts.isEmpty {
                assistant["reasoning_content"] = .string(reasoningParts.joined(separator: "\n\n"))
            }
            if !toolCalls.isEmpty {
                assistant["tool_calls"] = .array(toolCalls)
            }
            return .object(assistant)
        }
    }

    /// Parses and validates an OpenAI Responses JSON body.
    public static func parse(_ body: Data) throws -> ChatRequest {
        let json: OrderedJSON
        do {
            json = try OrderedJSON.parse(body)
        } catch {
            throw APIError.invalidRequest("The request body is not valid JSON: \(error)")
        }
        return try parse(json)
    }

    /// Converts a parsed Responses JSON object into the shared `ChatRequest`.
    public static func parse(_ json: OrderedJSON) throws -> ChatRequest {
        guard json.object != nil else {
            throw APIError.invalidRequest("The request body must be a JSON object.")
        }
        guard let model = json["model"]?.string, !model.isEmpty else {
            throw APIError.invalidRequest("Missing \"model\".")
        }
        // oiu is stateless and never writes conversation text outside the token cache, so previous_response_id is refused.
        if let previous = json["previous_response_id"], previous != .null {
            throw APIError.invalidRequest(
                "\"previous_response_id\" is not supported. oiu is stateless; send the full \"input\" on each request.")
        }
        guard let rawInput = json["input"], rawInput != .null else {
            throw APIError.invalidRequest("Missing \"input\".")
        }

        var messages: [OrderedJSON] = []
        var images: [InlineImage] = []
        if let instructions = try ChatRequest.optionalString(json["instructions"], named: "instructions"),
            !instructions.isEmpty
        {
            messages.append(.object(["role": "system", "content": .string(instructions)]))
        }
        messages.append(contentsOf: try parseInput(rawInput, images: &images))
        try InlineImage.validateRequestPixelBudget(images)
        guard !messages.isEmpty else {
            throw APIError.invalidRequest("\"input\" must not be empty.")
        }

        var tools = try parseTools(json["tools"])
        let toolChoice = try ChatRequest.parseOpenAIToolChoice(json["tool_choice"], tools: tools)
        if toolChoice == .none {
            tools = nil
        }

        let (logprobs, topLogprobs) = try parseLogprobs(topLogprobs: json["top_logprobs"], include: json["include"])
        var structuredOutput: ChatRequest.StructuredOutputMode = .none
        if let textConfig = json["text"], textConfig != .null {
            guard textConfig.object != nil else {
                throw APIError.invalidRequest("\"text\" must be an object.")
            }
            structuredOutput = try ChatRequest.parseResponseFormat(textConfig["format"], fieldName: "text.format")
        }

        let stream = try ChatRequest.optionalBool(json["stream"], named: "stream") ?? false
        _ = try ChatRequest.optionalBool(json["store"], named: "store")

        let maxTokens = try ChatRequest.optionalInt(json["max_output_tokens"], named: "max_output_tokens")
        if let maxTokens, maxTokens < 1 {
            throw APIError.invalidRequest("\"max_output_tokens\" must be at least 1.")
        }

        let temperature = try ChatRequest.parseTemperature(json["temperature"])
        let topP = try ChatRequest.parseTopP(json["top_p"])
        let topK = try ChatRequest.parseTopK(json["top_k"])
        let minP = try ChatRequest.parseMinP(json["min_p"])
        let seed = try ChatRequest.parseSeed(json["seed"])
        let presencePenalty = try ChatRequest.parsePenalty(json["presence_penalty"], named: "presence_penalty")
        let frequencyPenalty = try ChatRequest.parsePenalty(json["frequency_penalty"], named: "frequency_penalty")
        let repetitionPenalty = try ChatRequest.parseRepetitionPenalty(json["repetition_penalty"])
        let stopSequences = try ChatRequest.parseStop(json["stop"], named: "stop", allowString: true)

        let (reasoningEffort, includeReasoningSummary) = try parseReasoning(json["reasoning"])
        let promptCacheKey = try ChatRequest.optionalString(json["prompt_cache_key"], named: "prompt_cache_key")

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
            seed: seed,
            presencePenalty: presencePenalty,
            frequencyPenalty: frequencyPenalty,
            repetitionPenalty: repetitionPenalty,
            stopSequences: stopSequences,
            templateArguments: OrderedObject(),
            reasoningEffort: reasoningEffort,
            promptCacheKey: promptCacheKey,
            includeReasoningSummary: includeReasoningSummary,
            logprobs: logprobs,
            topLogprobs: topLogprobs,
            images: images)
    }

    /// Converts Responses `input` (string or item array) into template-ready messages.
    private static func parseInput(_ value: OrderedJSON, images: inout [InlineImage]) throws -> [OrderedJSON] {
        if let text = value.string {
            return [.object(["role": "user", "content": .string(text)])]
        }
        guard let items = value.array, !items.isEmpty else {
            throw APIError.invalidRequest("\"input\" must be a string or a non-empty array of items.")
        }

        var messages: [OrderedJSON] = []
        var pendingAssistant = PendingAssistantTurn()

        /// Emits any buffered assistant turn before starting a non-assistant message.
        func flushAssistant() {
            guard !pendingAssistant.isEmpty else { return }
            messages.append(pendingAssistant.toMessage())
            pendingAssistant = PendingAssistantTurn()
        }

        for (index, item) in items.enumerated() {
            guard let object = item.object else {
                throw APIError.invalidRequest("Input item \(index) must be an object.")
            }
            let type = object["type"]?.string
            switch type {
            case "reasoning":
                if let text = try parseReasoningItemText(object, itemIndex: index), !text.isEmpty {
                    pendingAssistant.reasoningParts.append(text)
                }
            case "function_call":
                guard let callID = object["call_id"]?.string, !callID.isEmpty,
                    let name = object["name"]?.string, !name.isEmpty,
                    let arguments = object["arguments"]?.string
                else {
                    throw APIError.invalidRequest(
                        "Input item \(index) function_call needs \"call_id\", \"name\", and string \"arguments\".")
                }
                pendingAssistant.toolCalls.append(
                    .object([
                        "id": .string(callID),
                        "type": "function",
                        "function": .object([
                            "name": .string(name),
                            "arguments": .string(arguments),
                        ]),
                    ]))
            case "function_call_output":
                flushAssistant()
                guard let callID = object["call_id"]?.string, !callID.isEmpty else {
                    throw APIError.invalidRequest("Input item \(index) function_call_output needs \"call_id\".")
                }
                let output = try parseFunctionCallOutput(object["output"], itemIndex: index, images: &images)
                messages.append(
                    .object([
                        "role": "tool",
                        "tool_call_id": .string(callID),
                        "content": output,
                    ]))
            case "message", nil:
                guard let role = object["role"]?.string else {
                    throw APIError.invalidRequest("Input item \(index) needs a \"role\" or \"type\".")
                }
                guard ["system", "developer", "user", "assistant"].contains(role) else {
                    throw APIError.invalidRequest("Input item \(index) has an unsupported role.")
                }
                if role == "assistant" {
                    let content = try parseMessageContent(
                        object["content"], role: role, itemIndex: index, images: &images)
                    pendingAssistant.contentParts.append(content.string ?? "")
                } else {
                    flushAssistant()
                    let content = try parseMessageContent(
                        object["content"], role: role, itemIndex: index, images: &images)
                    messages.append(.object(["role": .string(role), "content": content]))
                }
            case "compaction", "compaction_trigger":
                throw APIError.invalidRequest("Input item \(index) compaction is not supported.")
            default:
                throw APIError.invalidRequest("Input item \(index) has an unsupported type.")
            }
        }
        flushAssistant()
        return messages
    }

    /// Extracts text and inline images from a Responses message item's `content`.
    private static func parseMessageContent(
        _ value: OrderedJSON?, role: String, itemIndex: Int, images: inout [InlineImage]
    ) throws -> OrderedJSON {
        guard let value, value != .null else { return .string("") }
        if let text = value.string {
            return .string(text)
        }
        guard let parts = value.array else {
            throw APIError.invalidRequest(
                "Input item \(itemIndex) \"content\" must be a string or an array of content parts.")
        }
        var chunks: [String] = []
        var contentParts: [OrderedJSON] = []
        var hasImages = false
        for part in parts {
            guard let partObject = part.object, let partType = partObject["type"]?.string else {
                throw APIError.invalidRequest("Input item \(itemIndex) has a content part without \"type\".")
            }
            switch partType {
            case "input_text", "output_text", "text":
                guard let text = partObject["text"]?.string else {
                    throw APIError.invalidRequest("Input item \(itemIndex) text part needs string \"text\".")
                }
                chunks.append(text)
                contentParts.append(.object(["type": "text", "text": .string(text)]))
            case "refusal":
                guard let refusal = partObject["refusal"]?.string else {
                    throw APIError.invalidRequest("Input item \(itemIndex) refusal part needs string \"refusal\".")
                }
                chunks.append(refusal)
                contentParts.append(.object(["type": "text", "text": .string(refusal)]))
            case "input_image":
                guard role == "user" else {
                    throw APIError.invalidRequest(
                        "Input item \(itemIndex) only supports input_image parts in user messages.")
                }
                let urlString = partObject["image_url"]?.string ?? partObject["image_url"]?.object?["url"]?.string
                guard let urlString, !urlString.isEmpty else {
                    throw APIError.invalidRequest(
                        "Input item \(itemIndex) input_image part needs a non-empty \"image_url\".")
                }
                images.append(try InlineImage.parseDataURL(urlString))
                contentParts.append(.object(["type": "image"]))
                hasImages = true
            case "input_file":
                throw APIError.invalidRequest(
                    "Input item \(itemIndex) has an unsupported content part type. Only text and input_image are supported."
                )
            default:
                throw APIError.invalidRequest("Input item \(itemIndex) has an unsupported content part type.")
            }
        }
        return hasImages ? .array(contentParts) : .string(chunks.joined())
    }

    /// Extracts text and inline images from a `function_call_output` item's `output`.
    private static func parseFunctionCallOutput(
        _ value: OrderedJSON?, itemIndex: Int, images: inout [InlineImage]
    ) throws -> OrderedJSON {
        guard let value, value != .null else { return .string("") }
        if let text = value.string {
            return .string(text)
        }
        guard let parts = value.array else {
            throw APIError.invalidRequest(
                "Input item \(itemIndex) function_call_output \"output\" must be a string or an array of parts.")
        }
        var chunks: [String] = []
        var contentParts: [OrderedJSON] = []
        var hasImages = false
        for part in parts {
            guard let partObject = part.object, let partType = partObject["type"]?.string else {
                throw APIError.invalidRequest("Input item \(itemIndex) output part needs a \"type\".")
            }
            switch partType {
            case "input_text", "output_text", "text":
                guard let text = partObject["text"]?.string else {
                    throw APIError.invalidRequest(
                        "Input item \(itemIndex) function_call_output text part needs string \"text\".")
                }
                chunks.append(text)
                if !contentParts.isEmpty {
                    contentParts.append(.object(["type": "text", "text": .string("\n\n" + text)]))
                } else {
                    contentParts.append(.object(["type": "text", "text": .string(text)]))
                }
            case "input_image":
                let urlString = partObject["image_url"]?.string ?? partObject["image_url"]?.object?["url"]?.string
                guard let urlString, !urlString.isEmpty else {
                    throw APIError.invalidRequest(
                        "Input item \(itemIndex) function_call_output input_image needs a non-empty \"image_url\".")
                }
                images.append(try InlineImage.parseDataURL(urlString))
                contentParts.append(.object(["type": "image"]))
                hasImages = true
            default:
                throw APIError.invalidRequest(
                    "Input item \(itemIndex) function_call_output only supports text and input_image output parts.")
            }
        }
        return hasImages ? .array(contentParts) : .string(chunks.joined(separator: "\n\n"))
    }

    /// Reads readable reasoning text from a replayed `reasoning` item, preferring `content` over `summary` to avoid duplicating text.
    private static func parseReasoningItemText(
        _ object: OrderedObject, itemIndex: Int
    ) throws -> String? {
        if let rawContent = object["content"], rawContent != .null {
            guard let parts = rawContent.array else {
                throw APIError.invalidRequest("Input item \(itemIndex) reasoning \"content\" must be an array.")
            }
            let texts = parts.compactMap { part -> String? in
                guard part["type"]?.string == "reasoning_text" || part["type"]?.string == "text" else { return nil }
                return part["text"]?.string
            }.filter { !$0.isEmpty }
            if !texts.isEmpty {
                return texts.joined(separator: "\n\n")
            }
        }
        if let rawSummary = object["summary"], rawSummary != .null {
            guard let parts = rawSummary.array else {
                throw APIError.invalidRequest("Input item \(itemIndex) reasoning \"summary\" must be an array.")
            }
            let texts = parts.compactMap { part -> String? in
                guard part["type"]?.string == "summary_text" || part["type"]?.string == "text" else { return nil }
                return part["text"]?.string
            }.filter { !$0.isEmpty }
            if !texts.isEmpty {
                return texts.joined(separator: "\n\n")
            }
        }
        return nil
    }

    /// Converts flat Responses function tools into the OpenAI Chat function tool shape while keeping `parameters` key order.
    private static func parseTools(_ value: OrderedJSON?) throws -> [OrderedJSON]? {
        guard let value, value != .null else { return nil }
        guard let rawTools = value.array else {
            throw APIError.invalidRequest("\"tools\" must be an array.")
        }
        if rawTools.isEmpty { return nil }
        var converted: [OrderedJSON] = []
        for (index, rawTool) in rawTools.enumerated() {
            guard let toolObject = rawTool.object, let type = toolObject["type"]?.string else {
                throw APIError.invalidRequest("Tool \(index) needs a \"type\".")
            }
            switch type {
            case "function":
                converted.append(try convertFunctionTool(toolObject, index: index))
            case "namespace":
                guard let nested = toolObject["tools"]?.array else {
                    throw APIError.invalidRequest("Namespace tool \(index) needs a \"tools\" array.")
                }
                for (nestedIndex, nestedTool) in nested.enumerated() {
                    guard let nestedObject = nestedTool.object else {
                        throw APIError.invalidRequest("Nested tool \(nestedIndex) must be an object.")
                    }
                    converted.append(try convertFunctionTool(nestedObject, index: nestedIndex))
                }
            default:
                throw APIError.invalidRequest(
                    "Tool \(index) has an unsupported type. Only function tools are supported.")
            }
        }
        return converted.isEmpty ? nil : converted
    }

    /// Converts one flat function tool (`{type: "function", name, description?, parameters?}`) into `{type: "function", function: {...}}`.
    private static func convertFunctionTool(
        _ toolObject: OrderedObject, index: Int
    ) throws -> OrderedJSON {
        guard let name = toolObject["name"]?.string, !name.isEmpty else {
            throw APIError.invalidRequest("Tool \(index) needs a non-empty \"name\".")
        }
        var function: OrderedObject = ["name": .string(name)]
        if let description = toolObject["description"], description != .null {
            guard let text = description.string else {
                throw APIError.invalidRequest("Tool \(index) \"description\" must be a string.")
            }
            function["description"] = .string(text)
        }
        if let parameters = toolObject["parameters"], parameters != .null {
            guard parameters.object != nil else {
                throw APIError.invalidRequest("Tool \(index) \"parameters\" must be an object.")
            }
            function["parameters"] = parameters
        }
        return .object(["type": "function", "function": .object(function)])
    }

    /// Reads `reasoning.effort` and `reasoning.summary` into family-agnostic request fields.
    private static func parseReasoning(_ value: OrderedJSON?) throws -> (
        effort: String?, includeSummary: Bool
    ) {
        guard let value, value != .null else {
            return (nil, false)
        }
        guard value.object != nil else {
            throw APIError.invalidRequest("\"reasoning\" must be an object.")
        }
        let effort = try ChatRequest.optionalString(value["effort"], named: "reasoning.effort")
        let summary = try ChatRequest.optionalString(value["summary"], named: "reasoning.summary")
        let includeSummary = summary.map { !$0.isEmpty && $0 != "none" } ?? false
        return (effort, includeSummary)
    }

    /// Parses optional Responses `top_logprobs` (`0...20`) and `include` (`message.output_text.logprobs`).
    private static func parseLogprobs(
        topLogprobs: OrderedJSON?, include: OrderedJSON?
    ) throws -> (enabled: Bool, topLogprobs: Int?) {
        var includeLogprobs = false
        if let include, include != .null {
            guard let items = include.array else {
                throw APIError.invalidRequest("\"include\" must be an array of strings.")
            }
            for item in items {
                guard let name = item.string else {
                    throw APIError.invalidRequest("\"include\" entries must be strings.")
                }
                if name == "message.output_text.logprobs" {
                    includeLogprobs = true
                }
            }
        }
        let topCount = try ChatRequest.optionalInt(topLogprobs, named: "top_logprobs")
        if let topCount {
            guard (0...20).contains(topCount) else {
                throw APIError.invalidRequest("\"top_logprobs\" must be an integer between 0 and 20.")
            }
            return (true, topCount)
        }
        return (includeLogprobs, includeLogprobs ? 0 : nil)
    }
}

/// Turns engine events into an OpenAI Responses API response: Server-Sent Events when streaming, or one `response` JSON object when not.
public actor OpenAIResponsesResponse: GenerationResponse {
    /// Tracks the currently open streaming output item so transitions close it before starting the next item.
    /// The accumulated text lives in `openItemText` so tokens append in place without quadratic copies.
    private enum OpenItem {
        case reasoning(outputIndex: Int, itemID: String)
        case message(outputIndex: Int, itemID: String)
        case toolCall(outputIndex: Int, itemID: String, callID: String, name: String)
    }

    let writer: any ResponseSink
    let model: String
    let stream: Bool
    let includeReasoningSummary: Bool
    let includeLogprobs: Bool
    let id = "resp_" + randomHex(24)
    let createdAt = Int(Date().timeIntervalSince1970)

    private var openItem: OpenItem?
    private var openItemText = ""
    private var openItemLogprobs: [TokenLogProbability] = []
    private var nextOutputIndex = 0
    private var sequenceNumber = 0
    private var toolCallCount = 0
    private var finishedOutput: [OrderedJSON] = []

    /// Creates a response writer for one `POST /v1/responses` request.
    public init(
        writer: any ResponseSink,
        model: String,
        stream: Bool,
        includeReasoningSummary: Bool,
        includeLogprobs: Bool = false
    ) {
        self.writer = writer
        self.model = model
        self.stream = stream
        self.includeReasoningSummary = includeReasoningSummary
        self.includeLogprobs = includeLogprobs
    }

    /// Sends SSE headers, `response.created`, and `response.in_progress` immediately after admission.
    public func start() async {
        await writer.head(
            status: 200,
            headers: [("content-type", "text/event-stream"), ("cache-control", "no-cache")])
        let initial = responseObject(
            status: "in_progress", output: [], incompleteDetails: .null, usage: .null, error: .null)
        await sendEvent("response.created", fields: ["response": initial])
        await sendEvent("response.in_progress", fields: ["response": initial])
    }

    /// Sends SSE keep-alive comments every `interval` while the request waits in the queue or reads a long prompt.
    public func keepAlive(interval: Duration = .seconds(15), pollInterval: Duration = .seconds(5)) async {
        while !Task.isCancelled {
            try? await Task.sleep(for: pollInterval)
            if Task.isCancelled { return }
            if await writer.lastWrite.duration(to: .now) >= interval {
                await writer.body(": waiting\n\n")
            }
        }
    }

    /// Converts one engine event into Responses output items or streaming deltas.
    public func event(_ event: EngineEvent) async {
        switch event {
        case .reasoning(let piece):
            await handleReasoning(piece)
        case .content(let piece):
            await handleContent(piece, logprobs: [])
        case .contentWithLogprobs(let piece, let entries):
            await handleContent(piece, logprobs: entries)
        case .toolCall(let name, let arguments):
            await closeOpenItem()
            let outputIndex = nextOutputIndex
            nextOutputIndex += 1
            let itemID = "fc_" + randomHex(24)
            let callID = "call_" + randomHex(24)
            let validArguments = Self.validJSONArguments(arguments)
            toolCallCount += 1

            let completedItem: OrderedJSON = .object([
                "id": .string(itemID),
                "type": "function_call",
                "status": "completed",
                "call_id": .string(callID),
                "name": .string(name),
                "arguments": .string(validArguments),
            ])
            if stream {
                let initialItem: OrderedJSON = .object([
                    "id": .string(itemID),
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": .string(callID),
                    "name": .string(name),
                    "arguments": "",
                ])
                await sendEvent(
                    "response.output_item.added",
                    fields: ["output_index": .int(outputIndex), "item": initialItem])
                await sendEvent(
                    "response.function_call_arguments.delta",
                    fields: [
                        "item_id": .string(itemID), "output_index": .int(outputIndex), "delta": .string(validArguments),
                    ])
                await sendEvent(
                    "response.function_call_arguments.done",
                    fields: [
                        "item_id": .string(itemID),
                        "output_index": .int(outputIndex),
                        "name": .string(name),
                        "arguments": .string(validArguments),
                    ])
                await sendEvent(
                    "response.output_item.done",
                    fields: ["output_index": .int(outputIndex), "item": completedItem])
            }
            finishedOutput.append(completedItem)
        case .toolCallStart(_, let id, let name):
            await closeOpenItem()
            let outputIndex = nextOutputIndex
            nextOutputIndex += 1
            let itemID = "fc_" + randomHex(24)
            toolCallCount += 1
            openItem = .toolCall(outputIndex: outputIndex, itemID: itemID, callID: id, name: name)
            openItemText = ""
            if stream {
                let initialItem: OrderedJSON = .object([
                    "id": .string(itemID),
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": .string(id),
                    "name": .string(name),
                    "arguments": "",
                ])
                await sendEvent(
                    "response.output_item.added",
                    fields: ["output_index": .int(outputIndex), "item": initialItem])
            }
        case .toolCallArgumentsDelta(_, let delta):
            guard !delta.isEmpty, case .toolCall(let outputIndex, let itemID, _, _) = openItem else { return }
            openItemText.append(delta)
            if stream {
                await sendEvent(
                    "response.function_call_arguments.delta",
                    fields: [
                        "item_id": .string(itemID),
                        "output_index": .int(outputIndex),
                        "delta": .string(delta),
                    ])
            }
        case .toolCallFinish:
            if case .toolCall = openItem {
                await closeOpenItem()
            }
        }
    }

    /// Finishes the response with `completed` or `incomplete` (`max_output_tokens`) and usage counters.
    @discardableResult
    public func finish(_ summary: GenerationSummary) async -> String {
        let isIncomplete = summary.isCutOff
        if isIncomplete, case .toolCall = openItem {
            // Clients run a call when its item is done, so an unfinished call gets no `done` events and no place in the output.
            openItem = nil
            openItemText = ""
        }
        await closeOpenItem()
        // uio requires at least one output item in a completed response, so emit an empty assistant message if nothing was generated.
        if finishedOutput.isEmpty && !isIncomplete {
            await emitEmptyAssistantMessage()
        }

        let usage: OrderedJSON = .object([
            "input_tokens": .int(summary.promptTokens),
            "output_tokens": .int(summary.generatedTokens),
            "total_tokens": .int(summary.promptTokens + summary.generatedTokens),
            "input_tokens_details": .object(["cached_tokens": .int(summary.reusedTokens)]),
            "output_tokens_details": .object(["reasoning_tokens": .int(summary.reasoningTokens)]),
        ])
        let status = isIncomplete ? "incomplete" : "completed"
        var incompleteDetails: OrderedJSON = .null
        if isIncomplete {
            var details: OrderedObject = ["reason": "max_output_tokens"]
            if let stopDetail = summary.stopDetail { details["oiu_stop_detail"] = stopDetail }
            incompleteDetails = .object(details)
        }
        let finalResponse = responseObject(
            status: status, output: finishedOutput, incompleteDetails: incompleteDetails, usage: usage, error: .null)

        if stream {
            let terminalEvent = isIncomplete ? "response.incomplete" : "response.completed"
            await sendEvent(terminalEvent, fields: ["response": finalResponse])
            await writer.end()
        } else {
            await writer.json(status: 200, finalResponse)
        }
        return isIncomplete ? "length" : toolCallCount > 0 ? "tool_calls" : "stop"
    }

    /// Sends a Responses error either as a `response.failed` SSE event (after headers went out) or as an OpenAI HTTP error response.
    public func fail(_ error: APIError) async {
        if await writer.headSent {
            let errorObject: OrderedJSON = .object([
                "code": .string(error.code ?? error.type),
                "message": .string(error.message),
            ])
            let failedResponse = responseObject(
                status: "failed", output: finishedOutput, incompleteDetails: .null, usage: .null, error: errorObject)
            await sendEvent("response.failed", fields: ["response": failedResponse])
            await writer.end()
        } else {
            await writer.error(error, format: .openAIResponses)
        }
    }

    /// Opens or extends a `reasoning` output item, appending in place to `openItemText`.
    private func handleReasoning(_ piece: String) async {
        let outputIndex: Int
        let itemID: String
        if case .reasoning(let existingIndex, let existingID) = openItem {
            outputIndex = existingIndex
            itemID = existingID
            openItemText.append(piece)
        } else {
            await closeOpenItem()
            outputIndex = nextOutputIndex
            nextOutputIndex += 1
            itemID = "rs_" + randomHex(24)
            openItem = .reasoning(outputIndex: outputIndex, itemID: itemID)
            openItemText = piece
            if stream {
                let initialItem: OrderedJSON = .object([
                    "id": .string(itemID),
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": .array([]),
                    "content": .array([]),
                ])
                await sendEvent(
                    "response.output_item.added",
                    fields: ["output_index": .int(outputIndex), "item": initialItem])
            }
        }
        if stream {
            await sendEvent(
                "response.reasoning_text.delta",
                fields: [
                    "item_id": .string(itemID),
                    "output_index": .int(outputIndex),
                    "content_index": 0,
                    "delta": .string(piece),
                ])
            if includeReasoningSummary {
                await sendEvent(
                    "response.reasoning_summary_text.delta",
                    fields: [
                        "item_id": .string(itemID),
                        "output_index": .int(outputIndex),
                        "summary_index": 0,
                        "delta": .string(piece),
                    ])
            }
        }
    }

    /// Opens or extends an assistant `message` output item, appending in place to `openItemText`.
    private func handleContent(_ piece: String, logprobs: [TokenLogProbability]) async {
        let outputIndex: Int
        let itemID: String
        if case .message(let existingIndex, let existingID) = openItem {
            outputIndex = existingIndex
            itemID = existingID
            openItemText.append(piece)
            if includeLogprobs {
                openItemLogprobs.append(contentsOf: logprobs)
            }
        } else {
            await closeOpenItem()
            outputIndex = nextOutputIndex
            nextOutputIndex += 1
            itemID = "msg_" + randomHex(24)
            openItem = .message(outputIndex: outputIndex, itemID: itemID)
            openItemText = piece
            openItemLogprobs = includeLogprobs ? logprobs : []
            if stream {
                let initialItem: OrderedJSON = .object([
                    "id": .string(itemID),
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": .array([]),
                ])
                var initialPart: OrderedObject = ["type": "output_text", "text": "", "annotations": .array([])]
                if includeLogprobs {
                    initialPart["logprobs"] = .array([])
                }
                await sendEvent(
                    "response.output_item.added",
                    fields: ["output_index": .int(outputIndex), "item": initialItem])
                await sendEvent(
                    "response.content_part.added",
                    fields: [
                        "item_id": .string(itemID),
                        "output_index": .int(outputIndex),
                        "content_index": 0,
                        "part": .object(initialPart),
                    ])
            }
        }
        if stream {
            var deltaFields: OrderedObject = [
                "item_id": .string(itemID),
                "output_index": .int(outputIndex),
                "content_index": 0,
                "delta": .string(piece),
            ]
            if includeLogprobs {
                deltaFields["logprobs"] = .array(logprobs.map(\.json))
            }
            await sendEvent("response.output_text.delta", fields: deltaFields)
        }
    }

    /// Finalizes the currently open item, emitting its `.done` events when streaming and appending it to `finishedOutput`.
    private func closeOpenItem() async {
        guard let current = openItem else { return }
        openItem = nil
        let text = openItemText
        openItemText = ""
        let logprobs = openItemLogprobs
        openItemLogprobs = []
        switch current {
        case .reasoning(let outputIndex, let itemID):
            let summaryArray: [OrderedJSON] =
                includeReasoningSummary ? [.object(["type": "summary_text", "text": .string(text)])] : []
            let completedItem: OrderedJSON = .object([
                "id": .string(itemID),
                "type": "reasoning",
                "status": "completed",
                "summary": .array(summaryArray),
                "content": .array([.object(["type": "reasoning_text", "text": .string(text)])]),
            ])
            if stream {
                await sendEvent(
                    "response.reasoning_text.done",
                    fields: [
                        "item_id": .string(itemID),
                        "output_index": .int(outputIndex),
                        "content_index": 0,
                        "text": .string(text),
                    ])
                if includeReasoningSummary {
                    await sendEvent(
                        "response.reasoning_summary_text.done",
                        fields: [
                            "item_id": .string(itemID),
                            "output_index": .int(outputIndex),
                            "summary_index": 0,
                            "text": .string(text),
                        ])
                }
                await sendEvent(
                    "response.output_item.done",
                    fields: ["output_index": .int(outputIndex), "item": completedItem])
            }
            finishedOutput.append(completedItem)
        case .message(let outputIndex, let itemID):
            var partObject: OrderedObject = [
                "type": "output_text",
                "text": .string(text),
                "annotations": .array([]),
            ]
            if includeLogprobs {
                partObject["logprobs"] = .array(logprobs.map(\.json))
            }
            let part: OrderedJSON = .object(partObject)
            let completedItem: OrderedJSON = .object([
                "id": .string(itemID),
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": .array([part]),
            ])
            if stream {
                var doneFields: OrderedObject = [
                    "item_id": .string(itemID),
                    "output_index": .int(outputIndex),
                    "content_index": 0,
                    "text": .string(text),
                ]
                if includeLogprobs {
                    doneFields["logprobs"] = .array(logprobs.map(\.json))
                }
                await sendEvent("response.output_text.done", fields: doneFields)
                await sendEvent(
                    "response.content_part.done",
                    fields: [
                        "item_id": .string(itemID),
                        "output_index": .int(outputIndex),
                        "content_index": 0,
                        "part": part,
                    ])
                await sendEvent(
                    "response.output_item.done",
                    fields: ["output_index": .int(outputIndex), "item": completedItem])
            }
            finishedOutput.append(completedItem)
        case .toolCall(let outputIndex, let itemID, let callID, let name):
            let validArguments = Self.validJSONArguments(text)
            let completedItem: OrderedJSON = .object([
                "id": .string(itemID),
                "type": "function_call",
                "status": "completed",
                "call_id": .string(callID),
                "name": .string(name),
                "arguments": .string(validArguments),
            ])
            if stream {
                await sendEvent(
                    "response.function_call_arguments.done",
                    fields: [
                        "item_id": .string(itemID),
                        "output_index": .int(outputIndex),
                        "name": .string(name),
                        "arguments": .string(validArguments),
                    ])
                await sendEvent(
                    "response.output_item.done",
                    fields: ["output_index": .int(outputIndex), "item": completedItem])
            }
            finishedOutput.append(completedItem)
        }
    }

    /// Emits a single empty assistant `message` item when the model produced no reasoning, text, or tool calls.
    private func emitEmptyAssistantMessage() async {
        let outputIndex = nextOutputIndex
        nextOutputIndex += 1
        let itemID = "msg_" + randomHex(24)
        let part: OrderedJSON = .object(["type": "output_text", "text": "", "annotations": .array([])])
        let completedItem: OrderedJSON = .object([
            "id": .string(itemID),
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": .array([part]),
        ])
        if stream {
            let initialItem: OrderedJSON = .object([
                "id": .string(itemID),
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": .array([]),
            ])
            await sendEvent(
                "response.output_item.added",
                fields: ["output_index": .int(outputIndex), "item": initialItem])
            await sendEvent(
                "response.output_item.done",
                fields: ["output_index": .int(outputIndex), "item": completedItem])
        }
        finishedOutput.append(completedItem)
    }

    /// Builds a top-level OpenAI `response` JSON object with consistent fields.
    private func responseObject(
        status: String, output: [OrderedJSON], incompleteDetails: OrderedJSON, usage: OrderedJSON, error: OrderedJSON
    ) -> OrderedJSON {
        .object([
            "id": .string(id),
            "object": "response",
            "created_at": .int(createdAt),
            "status": .string(status),
            "error": error,
            "incomplete_details": incompleteDetails,
            "model": .string(model),
            "store": .bool(false),
            "output": .array(output),
            "usage": usage,
        ])
    }

    /// Writes one named Server-Sent Event frame (`event:` followed by `data:`) with a monotonic `sequence_number`.
    private func sendEvent(_ type: String, fields: OrderedObject) async {
        var payload: OrderedObject = [
            "type": .string(type),
            "sequence_number": .int(sequenceNumber),
        ]
        sequenceNumber += 1
        payload.merge(fields) { _, new in new }
        await writer.body("event: \(type)\ndata: \(OrderedJSON.object(payload).serialized)\n\n")
    }

    /// Ensures `function_call.arguments` is valid JSON so replay validators such as uio accept the item.
    static func validJSONArguments(_ arguments: String) -> String {
        if (try? OrderedJSON.parse(arguments)) != nil {
            return arguments
        }
        return OrderedJSON.object(["arguments": .string(arguments)]).serialized
    }
}
