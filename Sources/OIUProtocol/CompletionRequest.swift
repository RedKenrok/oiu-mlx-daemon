import Foundation

/// Parses requests to `/v1/completions`, which continue raw text instead of a conversation.
///
/// The result is a `ChatRequest` with `rawPrompt` set and no messages, so that the queue, the engine and the sampling checks are shared with the chat APIs.
public enum CompletionRequest {
    /// The number of tokens to generate when the request sends no `max_tokens`, as in OpenAI's API.
    static let defaultMaxTokens = 16

    /// Parses and validates a completion request from a JSON body.
    public static func parse(_ body: Data) throws -> ChatRequest {
        let json: OrderedJSON
        do {
            json = try OrderedJSON.parse(body)
        } catch {
            throw APIError.invalidRequest("The request body is not valid JSON: \(error)")
        }
        return try parse(json)
    }

    /// Parses and validates a completion request from a JSON object.
    public static func parse(_ json: OrderedJSON) throws -> ChatRequest {
        guard json.object != nil else { throw APIError.invalidRequest("The request body must be a JSON object.") }
        guard let model = json["model"]?.string, !model.isEmpty else {
            throw APIError.invalidRequest("Missing \"model\".")
        }
        let prompt = try parsePrompt(json["prompt"])
        let suffix = try ChatRequest.optionalString(json["suffix"], named: "suffix") ?? ""
        // At the start of a file there is no text before the cursor, only after it.
        guard !(prompt.isEmpty && suffix.isEmpty) else {
            throw APIError.invalidRequest("\"prompt\" must not be empty.")
        }
        if try ChatRequest.optionalBool(json["echo"], named: "echo") == true {
            throw APIError.invalidRequest("\"echo\" must be false; repeating the prompt is not supported.")
        }
        try ChatRequest.refuseUnsupportedChoiceCount(json["n"])
        try ChatRequest.refuseUnsupportedChoiceCount(json["best_of"], named: "best_of")
        let topLogprobs = try ChatRequest.optionalInt(json["logprobs"], named: "logprobs")
        if let topLogprobs, !(0...5).contains(topLogprobs) {
            throw APIError.invalidRequest("\"logprobs\" must be an integer between 0 and 5.")
        }
        let maxTokens = try ChatRequest.optionalInt(json["max_tokens"], named: "max_tokens") ?? defaultMaxTokens
        guard maxTokens >= 1 else { throw APIError.invalidRequest("\"max_tokens\" must be at least 1.") }

        return ChatRequest(
            model: model,
            messages: [],
            stream: try ChatRequest.optionalBool(json["stream"], named: "stream") ?? false,
            includeUsage: try ChatRequest.parseIncludeUsage(json["stream_options"]),
            maxTokens: maxTokens,
            temperature: try ChatRequest.parseTemperature(json["temperature"]),
            topP: try ChatRequest.parseTopP(json["top_p"]),
            topK: try ChatRequest.parseTopK(json["top_k"]),
            minP: try ChatRequest.parseMinP(json["min_p"]),
            seed: try ChatRequest.parseSeed(json["seed"]),
            presencePenalty: try ChatRequest.parsePenalty(json["presence_penalty"], named: "presence_penalty"),
            frequencyPenalty: try ChatRequest.parsePenalty(json["frequency_penalty"], named: "frequency_penalty"),
            repetitionPenalty: try ChatRequest.parseRepetitionPenalty(json["repetition_penalty"]),
            stopSequences: try ChatRequest.parseStop(json["stop"], named: "stop", allowString: true),
            templateArguments: OrderedObject(),
            promptCacheKey: try ChatRequest.optionalString(json["prompt_cache_key"], named: "prompt_cache_key"),
            logprobs: topLogprobs != nil,
            topLogprobs: topLogprobs,
            rawPrompt: prompt,
            rawSuffix: suffix.isEmpty ? nil : suffix)
    }

    /// Reads `prompt`, which is a string or a list with one string.
    private static func parsePrompt(_ value: OrderedJSON?) throws -> String {
        var text = value?.string
        if let items = value?.array {
            guard items.count == 1 else {
                throw APIError.invalidRequest(
                    "\"prompt\" must hold exactly one string; several prompts are not supported.")
            }
            text = items[0].string
        }
        guard let text else {
            throw APIError.invalidRequest(
                "\"prompt\" must be a string or a list with one string; token numbers are not supported.")
        }
        return text
    }
}
