import Foundation

/// A parsed and checked generation request, from any of the APIs.
///
/// The messages are already in the shape the chat template expects, so the
/// renderer does not need to know about the OpenAI format.
public struct ChatRequest: Sendable {
    /// Tool-choice mode parsed across Chat Completions, Responses, and Anthropic Messages.
    public enum ToolChoice: Equatable, Sendable {
        case auto
        case none
        case required
        case named(String)
    }

    /// Structured-output constraint parsed from `response_format` or `text.format`.
    public enum StructuredOutputMode: Equatable, Sendable {
        case none
        case jsonObject
        case jsonSchema(name: String, schema: OrderedJSON, strict: Bool)
    }

    public var model: String
    public var messages: [OrderedJSON]
    public var tools: [OrderedJSON]?
    public var toolChoice: ToolChoice = .auto
    public var structuredOutput: StructuredOutputMode = .none
    public var stream: Bool
    public var includeUsage: Bool
    public var maxTokens: Int?
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    public var minP: Double?
    public var seed: UInt64?
    public var presencePenalty: Double?
    public var frequencyPenalty: Double?
    public var repetitionPenalty: Double?
    /// Non-empty stop strings supplied by the client (`stop` or `stop_sequences`).
    public var stopSequences: [String] = []
    /// Optional hard token budget for reasoning spans (Anthropic `thinking.budget_tokens`).
    public var thinkingBudgetTokens: Int? = nil
    /// Explicit thinking on/off override requested by the API (such as Anthropic `thinking.type`),
    /// independent of model-family template variable names.
    public var thinkingRequested: Bool? = nil
    /// Extra template variables supplied explicitly; model-family thinking variables are derived
    /// during rendering by the checkpoint's `ModelFamily`.
    public var templateArguments: OrderedObject
    /// The request's reasoning effort as sent (`none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
    public var reasoningEffort: String?
    public var promptCacheKey: String?
    /// True when a Responses API caller requested `reasoning.summary`, so reasoning output items populate `summary`.
    public var includeReasoningSummary: Bool = false
    /// True when the caller requested per-token log-probabilities (`logprobs: true`).
    public var logprobs: Bool = false
    /// Optional number of top alternative tokens to return per position (`0...20`, requires `logprobs: true`).
    public var topLogprobs: Int? = nil
    /// Validated inline images extracted from the request messages, in exact prompt order.
    public var images: [InlineImage] = []
    /// The text to continue without a chat template, from `/v1/completions`. `messages` is empty when this is set.
    public var rawPrompt: String? = nil
    /// The text after the gap that the model fills, when `rawPrompt` is the text before it.
    public var rawSuffix: String? = nil

    public static func parse(_ body: Data) throws -> ChatRequest {
        let json: OrderedJSON
        do {
            json = try OrderedJSON.parse(body)
        } catch {
            throw APIError.invalidRequest("The request body is not valid JSON: \(error)")
        }
        return try parse(json)
    }

    /// Parses and validates a chat completion request from a JSON object.
    public static func parse(_ json: OrderedJSON) throws -> ChatRequest {
        guard json.object != nil else { throw APIError.invalidRequest("The request body must be a JSON object.") }
        guard let model = json["model"]?.string, !model.isEmpty else {
            throw APIError.invalidRequest("Missing \"model\".")
        }
        guard let rawMessages = json["messages"]?.array, !rawMessages.isEmpty else {
            throw APIError.invalidRequest("\"messages\" must be a non-empty array.")
        }
        var images: [InlineImage] = []
        let messages = try rawMessages.enumerated().map {
            try validateMessage($0.element, index: $0.offset, images: &images)
        }
        try InlineImage.validateRequestPixelBudget(images)

        var tools: [OrderedJSON]? = nil
        if let rawTools = json["tools"], rawTools != .null {
            guard let array = rawTools.array else { throw APIError.invalidRequest("\"tools\" must be an array.") }
            tools = array.isEmpty ? nil : array
        }
        let toolChoice = try parseOpenAIToolChoice(json["tool_choice"], tools: tools)
        if toolChoice == .none {
            tools = nil
        }

        try refuseUnsupportedChoiceCount(json["n"])
        let (logprobs, topLogprobs) = try parseLogprobs(logprobs: json["logprobs"], topLogprobs: json["top_logprobs"])
        let structuredOutput = try parseResponseFormat(json["response_format"], fieldName: "response_format")

        let stream = try optionalBool(json["stream"], named: "stream") ?? false
        let includeUsage = try parseIncludeUsage(json["stream_options"])

        let maxCompletionTokens = try optionalInt(json["max_completion_tokens"], named: "max_completion_tokens")
        let legacyMaxTokens = try optionalInt(json["max_tokens"], named: "max_tokens")
        let maxTokens = maxCompletionTokens ?? legacyMaxTokens
        if let maxTokens, maxTokens < 1 { throw APIError.invalidRequest("\"max_tokens\" must be at least 1.") }

        let temperature = try parseTemperature(json["temperature"])
        let topP = try parseTopP(json["top_p"])
        let topK = try parseTopK(json["top_k"])
        let minP = try parseMinP(json["min_p"])
        let seed = try parseSeed(json["seed"])
        let presencePenalty = try parsePenalty(json["presence_penalty"], named: "presence_penalty")
        let frequencyPenalty = try parsePenalty(json["frequency_penalty"], named: "frequency_penalty")
        let repetitionPenalty = try parseRepetitionPenalty(json["repetition_penalty"])
        let stopSequences = try parseStop(json["stop"], named: "stop", allowString: true)

        let reasoningEffort = try optionalString(json["reasoning_effort"], named: "reasoning_effort")
        let promptCacheKey = try optionalString(json["prompt_cache_key"], named: "prompt_cache_key")

        return ChatRequest(
            model: model,
            messages: messages,
            tools: tools,
            toolChoice: toolChoice,
            structuredOutput: structuredOutput,
            stream: stream,
            includeUsage: includeUsage,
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
            logprobs: logprobs,
            topLogprobs: topLogprobs,
            images: images)
    }

    /// Parses OpenAI `tool_choice` (`"auto"`, `"none"`, `"required"`, `"any"`, or a named function object)
    /// and validates that required or named choices match the request's `tools`.
    static func parseOpenAIToolChoice(_ value: OrderedJSON?, tools: [OrderedJSON]?) throws -> ToolChoice {
        guard let value, value != .null else { return .auto }
        let availableNames = toolNames(in: tools)
        if let choice = value.string {
            switch choice {
            case "auto": return .auto
            case "none": return .none
            case "required", "any":
                guard !availableNames.isEmpty else {
                    throw APIError.invalidRequest("\"tool_choice\" is \"\(choice)\" but no \"tools\" were provided.")
                }
                return .required
            default:
                throw APIError.invalidRequest(
                    "\"tool_choice\" must be \"auto\", \"none\", \"required\", or a function object.")
            }
        }
        guard let object = value.object else {
            throw APIError.invalidRequest("\"tool_choice\" must be a string or an object.")
        }
        if let type = object["type"]?.string {
            switch type {
            case "auto": return .auto
            case "none": return .none
            case "required", "any":
                guard !availableNames.isEmpty else {
                    throw APIError.invalidRequest("\"tool_choice\" requires non-empty \"tools\".")
                }
                return .required
            case "function":
                let name = object["function"]?["name"]?.string ?? object["name"]?.string
                guard let name, !name.isEmpty else {
                    throw APIError.invalidRequest("\"tool_choice\" function requires a non-empty \"name\".")
                }
                guard availableNames.contains(name) else {
                    throw APIError.invalidRequest("\"tool_choice\" names unknown tool \"\(name)\".")
                }
                return .named(name)
            default:
                break
            }
        }
        throw APIError.invalidRequest(
            "\"tool_choice\" must be \"auto\", \"none\", \"required\", or a function object.")
    }

    /// Extracts declared function tool names from an OpenAI or flat `tools` array.
    static func toolNames(in tools: [OrderedJSON]?) -> Set<String> {
        guard let tools else { return [] }
        var names: Set<String> = []
        for tool in tools {
            if let name = tool["function"]?["name"]?.string ?? tool["name"]?.string, !name.isEmpty {
                names.insert(name)
            }
        }
        return names
    }

    /// Returns the JSON Schema object for the named function tool's parameters, or `nil` when
    /// the tool is absent or declares no object schema.
    public func toolParametersSchema(named toolName: String) -> OrderedJSON? {
        guard let tools else { return nil }
        for tool in tools {
            if let function = tool["function"], function["name"]?.string == toolName {
                if let parameters = function["parameters"], case .object = parameters {
                    return parameters
                }
                return nil
            }
            if tool["name"]?.string == toolName {
                if let parameters = tool["parameters"] ?? tool["input_schema"], case .object = parameters {
                    return parameters
                }
                return nil
            }
        }
        return nil
    }

    /// Refuses values other than 1 for `n`, or for another field that asks for several choices, with HTTP 400.
    static func refuseUnsupportedChoiceCount(_ value: OrderedJSON?, named name: String = "n") throws {
        guard let count = try optionalInt(value, named: name) else { return }
        if count != 1 {
            throw APIError.invalidRequest("\"\(name)\" must be 1; generating multiple choices is not supported.")
        }
    }

    /// Reads `include_usage` from the `stream_options` object.
    static func parseIncludeUsage(_ streamOptions: OrderedJSON?) throws -> Bool {
        guard let streamOptions, streamOptions != .null else { return false }
        guard streamOptions.object != nil else {
            throw APIError.invalidRequest("\"stream_options\" must be an object.")
        }
        return try optionalBool(streamOptions["include_usage"], named: "stream_options.include_usage") ?? false
    }

    /// Parses and validates OpenAI Chat Completions `logprobs` and `top_logprobs`.
    static func parseLogprobs(logprobs: OrderedJSON?, topLogprobs: OrderedJSON?) throws -> (Bool, Int?) {
        let enabled = try optionalBool(logprobs, named: "logprobs") ?? false
        let topCount = try optionalInt(topLogprobs, named: "top_logprobs")
        if let topCount {
            guard enabled else {
                throw APIError.invalidRequest("\"top_logprobs\" requires \"logprobs\" to be true.")
            }
            guard (0...20).contains(topCount) else {
                throw APIError.invalidRequest("\"top_logprobs\" must be an integer between 0 and 20.")
            }
        }
        return (enabled, topCount)
    }

    /// Parses `response_format` (Chat Completions) or `text.format` (Responses), supporting `"text"`,
    /// `"json_object"`, and `"json_schema"` with schema validation.
    static func parseResponseFormat(_ value: OrderedJSON?, fieldName: String) throws -> StructuredOutputMode {
        guard let value, value != .null else { return .none }
        guard let object = value.object, let type = object["type"]?.string else {
            throw APIError.invalidRequest("\"\(fieldName)\" must be an object with a \"type\".")
        }
        switch type {
        case "text":
            return .none
        case "json_object":
            return .jsonObject
        case "json_schema":
            // Chat Completions nests under `json_schema`; Responses places `name` and `schema` directly on `text.format`.
            let container = object["json_schema"]?.object ?? object
            guard let schema = container["schema"], schema.object != nil else {
                throw APIError.invalidRequest("\"\(fieldName)\" json_schema requires a \"schema\" object.")
            }
            let name = container["name"]?.string ?? "response"
            let strict = try optionalBool(container["strict"], named: "\(fieldName).strict") ?? false
            try validateJSONSchemaNode(schema, root: schema, fieldName: fieldName, depth: 0)
            return .jsonSchema(name: name, schema: schema, strict: strict)
        default:
            throw APIError.invalidRequest(
                "\"\(fieldName)\" only supports types \"text\", \"json_object\", and \"json_schema\".")
        }
    }

    /// Validates that a JSON Schema node is well-formed and uses supported schema constructs.
    private static func validateJSONSchemaNode(
        _ node: OrderedJSON, root: OrderedJSON, fieldName: String, depth: Int
    ) throws {
        guard depth <= 32 else {
            throw APIError.invalidRequest("\"\(fieldName)\" schema nesting exceeds maximum depth.")
        }
        guard let object = node.object else {
            throw APIError.invalidRequest("\"\(fieldName)\" schema nodes must be JSON objects.")
        }
        if let ref = object["$ref"]?.string {
            guard ref.hasPrefix("#/") else {
                throw APIError.invalidRequest("\"\(fieldName)\" only supports local \"#/\" $ref pointers.")
            }
            let target = resolveJSONPointer(ref, in: root)
            guard target != nil else {
                throw APIError.invalidRequest("\"\(fieldName)\" has unresolved $ref \"\(ref)\".")
            }
        }
        if let typeValue = object["type"], typeValue != .null {
            let allowedTypes: Set<String> = ["object", "array", "string", "integer", "number", "boolean", "null"]
            if let single = typeValue.string {
                guard allowedTypes.contains(single) else {
                    throw APIError.invalidRequest("\"\(fieldName)\" has unsupported schema type \"\(single)\".")
                }
            } else if let list = typeValue.array, !list.isEmpty {
                for item in list {
                    guard let name = item.string, allowedTypes.contains(name) else {
                        throw APIError.invalidRequest("\"\(fieldName)\" has unsupported schema type in \"type\" array.")
                    }
                }
            } else {
                throw APIError.invalidRequest("\"\(fieldName)\" schema \"type\" must be a string or array of strings.")
            }
        }
        if let properties = object["properties"], properties != .null {
            guard let propObj = properties.object else {
                throw APIError.invalidRequest("\"\(fieldName)\" schema \"properties\" must be an object.")
            }
            for (_, child) in propObj {
                try validateJSONSchemaNode(child, root: root, fieldName: fieldName, depth: depth + 1)
            }
        }
        if let items = object["items"], items != .null {
            try validateJSONSchemaNode(items, root: root, fieldName: fieldName, depth: depth + 1)
        }
        for key in ["anyOf", "oneOf"] {
            if let variants = object[key], variants != .null {
                guard let array = variants.array, !array.isEmpty else {
                    throw APIError.invalidRequest("\"\(fieldName)\" schema \"\(key)\" must be a non-empty array.")
                }
                for variant in array {
                    try validateJSONSchemaNode(variant, root: root, fieldName: fieldName, depth: depth + 1)
                }
            }
        }
        if let enumValues = object["enum"], enumValues != .null {
            guard let array = enumValues.array, !array.isEmpty else {
                throw APIError.invalidRequest("\"\(fieldName)\" schema \"enum\" must be a non-empty array.")
            }
        }
    }

    /// Resolves a local RFC 6901 JSON Pointer (`#/$defs/Foo`) inside `root`.
    public static func resolveJSONPointer(_ pointer: String, in root: OrderedJSON) -> OrderedJSON? {
        guard pointer.hasPrefix("#/") else { return nil }
        let segments = pointer.dropFirst(2).split(separator: "/", omittingEmptySubsequences: false).map {
            String($0).replacingOccurrences(of: "~1", with: "/").replacingOccurrences(of: "~0", with: "~")
        }
        var current: OrderedJSON = root
        for segment in segments {
            guard let next = current[segment] else { return nil }
            current = next
        }
        return current
    }

    /// Parses and validates `temperature`.
    static func parseTemperature(_ value: OrderedJSON?) throws -> Double? {
        let temperature = try optionalDouble(value, named: "temperature")
        if let temperature, temperature < 0 || !temperature.isFinite {
            throw APIError.invalidRequest("\"temperature\" must be a finite number of at least 0.")
        }
        return temperature
    }

    /// Parses and validates `top_p`.
    static func parseTopP(_ value: OrderedJSON?) throws -> Double? {
        let topP = try optionalDouble(value, named: "top_p")
        if let topP, topP < 0 || topP > 1 || !topP.isFinite {
            throw APIError.invalidRequest("\"top_p\" must be a finite number between 0 and 1.")
        }
        return topP
    }

    /// Parses and validates `top_k` (integer >= 0; 0 disables top-k filtering).
    static func parseTopK(_ value: OrderedJSON?) throws -> Int? {
        let topK = try optionalInt(value, named: "top_k")
        if let topK, topK < 0 {
            throw APIError.invalidRequest("\"top_k\" must be an integer of at least 0.")
        }
        return topK
    }

    /// Parses and validates `min_p` (finite number in 0...1).
    static func parseMinP(_ value: OrderedJSON?) throws -> Double? {
        let minP = try optionalDouble(value, named: "min_p")
        if let minP, minP < 0 || minP > 1 || !minP.isFinite {
            throw APIError.invalidRequest("\"min_p\" must be a finite number between 0 and 1.")
        }
        return minP
    }

    /// Parses and validates `seed` (non-negative integer).
    static func parseSeed(_ value: OrderedJSON?) throws -> UInt64? {
        guard let value, value != .null else { return nil }
        guard let integer = value.int, integer >= 0 else {
            throw APIError.invalidRequest("\"seed\" must be a non-negative integer.")
        }
        return UInt64(integer)
    }

    /// Parses and validates `presence_penalty` or `frequency_penalty` (finite number in -2...2).
    static func parsePenalty(_ value: OrderedJSON?, named name: String) throws -> Double? {
        let penalty = try optionalDouble(value, named: name)
        if let penalty, penalty < -2 || penalty > 2 || !penalty.isFinite {
            throw APIError.invalidRequest("\"\(name)\" must be a finite number between -2 and 2.")
        }
        return penalty
    }

    /// Parses and validates `repetition_penalty` (finite number > 0).
    static func parseRepetitionPenalty(_ value: OrderedJSON?) throws -> Double? {
        let penalty = try optionalDouble(value, named: "repetition_penalty")
        if let penalty, penalty <= 0 || !penalty.isFinite {
            throw APIError.invalidRequest("\"repetition_penalty\" must be a finite number greater than 0.")
        }
        return penalty
    }

    /// Parses `stop` (string or string array) or `stop_sequences` (string array), filtering empty strings.
    static func parseStop(_ value: OrderedJSON?, named name: String, allowString: Bool) throws -> [String] {
        guard let value, value != .null else { return [] }
        if allowString, let single = value.string {
            return single.isEmpty ? [] : [single]
        }
        guard let items = value.array else {
            let expected = allowString ? "a string or an array of strings" : "an array of strings"
            throw APIError.invalidRequest("\"\(name)\" must be \(expected).")
        }
        var result: [String] = []
        result.reserveCapacity(items.count)
        for item in items {
            guard let text = item.string else {
                throw APIError.invalidRequest("\"\(name)\" entries must be strings.")
            }
            if !text.isEmpty {
                result.append(text)
            }
        }
        return result
    }

    /// Reads an optional boolean field, refusing non-boolean JSON values with HTTP 400.
    static func optionalBool(_ value: OrderedJSON?, named name: String) throws -> Bool? {
        guard let value, value != .null else { return nil }
        guard let result = value.bool else {
            throw APIError.invalidRequest("\"\(name)\" must be a boolean.")
        }
        return result
    }

    /// Reads an optional integer field, refusing floats, strings, and other types with HTTP 400.
    static func optionalInt(_ value: OrderedJSON?, named name: String) throws -> Int? {
        guard let value, value != .null else { return nil }
        guard let result = value.int else {
            throw APIError.invalidRequest("\"\(name)\" must be an integer.")
        }
        return result
    }

    /// Reads an optional floating-point field, refusing strings and booleans with HTTP 400.
    static func optionalDouble(_ value: OrderedJSON?, named name: String) throws -> Double? {
        guard let value, value != .null else { return nil }
        guard let result = value.double else {
            throw APIError.invalidRequest("\"\(name)\" must be a number.")
        }
        return result
    }

    /// Reads an optional string field, refusing non-string JSON values with HTTP 400.
    static func optionalString(_ value: OrderedJSON?, named name: String) throws -> String? {
        guard let value, value != .null else { return nil }
        guard let result = value.string else {
            throw APIError.invalidRequest("\"\(name)\" must be a string.")
        }
        return result
    }

    /// Validates one OpenAI message without applying model-family-specific mutations and without
    /// echoing client-provided strings into error messages. Inline `image_url` parts in user messages
    /// are decoded into `images` and replaced with `{"type": "image"}` for chat templates.
    static func validateMessage(_ message: OrderedJSON, index: Int, images: inout [InlineImage]) throws -> OrderedJSON {
        guard var object = message.object, let role = object["role"]?.string else {
            throw APIError.invalidRequest("Message \(index) needs a \"role\".")
        }
        guard ["system", "developer", "user", "assistant", "tool"].contains(role) else {
            throw APIError.invalidRequest("Message \(index) has an unsupported role.")
        }

        if let parts = object["content"]?.array {
            var normalizedParts: [OrderedJSON] = []
            var textParts: [String] = []
            var hasImages = false
            normalizedParts.reserveCapacity(parts.count)
            for part in parts {
                let type = part["type"]?.string ?? "text"
                switch type {
                case "text":
                    guard let text = part["text"]?.string else {
                        throw APIError.invalidRequest("Message \(index) text part needs string \"text\".")
                    }
                    textParts.append(text)
                    normalizedParts.append(part)
                case "image_url":
                    guard role == "user" else {
                        throw APIError.invalidRequest(
                            "Message \(index) only supports image_url parts in user messages.")
                    }
                    let urlString = part["image_url"]?.object?["url"]?.string ?? part["image_url"]?.string
                    guard let urlString, !urlString.isEmpty else {
                        throw APIError.invalidRequest(
                            "Message \(index) image_url part needs a non-empty \"url\".")
                    }
                    images.append(try InlineImage.parseDataURL(urlString))
                    normalizedParts.append(.object(["type": "image"]))
                    hasImages = true
                default:
                    throw APIError.invalidRequest(
                        "Message \(index) has an unsupported content part type. Only text and image_url are supported."
                    )
                }
            }
            // Flatten text-only content arrays into one string, matching Anthropic and Responses,
            // because some templates expect a string for system and tool messages.
            object["content"] = hasImages ? .array(normalizedParts) : .string(textParts.joined())
        }
        return .object(object)
    }
}
