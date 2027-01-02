import Foundation

/// Wire protocol handled by an HTTP endpoint, controlling request parsing, response streaming, and error envelopes.
public enum APIFormat: Sendable, Equatable {
    case openAIChat
    case openAICompletions
    case openAIResponses
    case anthropicMessages
}

/// An HTTP error returned by the server, formatted for either OpenAI or Anthropic clients.
public struct APIError: Error, Equatable, CustomStringConvertible {
    public var status: Int
    public var type: String
    public var code: String?
    public var message: String
    /// Seconds a client should wait before it tries again, for 429 and 503.
    public var retryAfter: Int?

    public init(status: Int, type: String, code: String? = nil, message: String, retryAfter: Int? = nil) {
        self.status = status
        self.type = type
        self.code = code
        self.message = message
        self.retryAfter = retryAfter
    }

    public var description: String { "\(status) \(code ?? type): \(message)" }

    public static func invalidRequest(_ message: String) -> APIError {
        APIError(status: 400, type: "invalid_request_error", code: "invalid_request_error", message: message)
    }

    public static func contextLengthExceeded(promptTokens: Int, contextWindow: Int) -> APIError {
        APIError(
            status: 400, type: "invalid_request_error", code: "context_length_exceeded",
            message: "The prompt has \(promptTokens) tokens, but the context window is \(contextWindow) tokens.")
    }

    public static func modelNotFound(_ model: String) -> APIError {
        APIError(
            status: 404, type: "invalid_request_error", code: "model_not_found", message: "Unknown model: \(model)")
    }

    /// A 404 error for every model name after the last model is gone. The reason names local folders, so only the log and `oiu doctor` show it.
    public static let noModels = APIError(
        status: 404, type: "invalid_request_error", code: "model_not_found",
        message: "The daemon has no models to serve now. Run `oiu doctor` on its Mac to see the reason.")

    /// Returns a 400 error for a short model name that more than one owner uses, with the full names to choose from.
    public static func ambiguousModel(_ model: String, names: [String]) -> APIError {
        APIError(
            status: 400, type: "invalid_request_error", code: "ambiguous_model",
            message: "The name \(model) fits more than one model. Use one of: \(names.joined(separator: ", ")).")
    }

    public static let invalidAPIKey = APIError(
        status: 401, type: "invalid_request_error", code: "invalid_api_key", message: "Missing or wrong API key.")

    /// Returns a 403 error when a plain HTTP browser guard refuses a request.
    public static func forbidden(_ message: String) -> APIError {
        APIError(status: 403, type: "invalid_request_error", code: "forbidden", message: message)
    }

    public static let notFound = APIError(
        status: 404, type: "invalid_request_error", code: "not_found", message: "Unknown path.")

    public static let queueFull = APIError(
        status: 429, type: "rate_limit_error", code: "queue_full",
        message: "Too many requests are waiting. Try again shortly.", retryAfter: 5)

    /// The daemon stops for critical memory pressure. launchd starts it again for the retry.
    public static let memoryPressure = APIError(
        status: 503, type: "server_error", code: "memory_pressure",
        message: "The Mac is critically short of memory, so the server is restarting. Try again shortly.",
        retryAfter: 5)

    /// The daemon was asked to stop, for example by `oiu unload`, before this request started.
    /// launchd starts the daemon again for the retry.
    public static let shuttingDown = APIError(
        status: 503, type: "server_error", code: "server_shutting_down",
        message: "The server is stopping and will start again for the next request. Try again shortly.",
        retryAfter: 1)

    /// The prompt needs more memory than the Mac has left. Waiting can help, because
    /// other programs may give memory back.
    public static func insufficientMemory(neededMB: Int, availableMB: Int) -> APIError {
        APIError(
            status: 503, type: "server_error", code: "insufficient_memory",
            message: "The prompt needs about \(neededMB) MB, but only about \(availableMB) MB are free.",
            retryAfter: 30)
    }

    /// The GPU ran out of memory during the request. Unlike `insufficientMemory`, the daemon only
    /// finds out while it runs the model, so the answer may already have started. A retry only
    /// helps when other programs give memory back, so it gets no retry time.
    public static func gpuOutOfMemory(promptTokens: Int) -> APIError {
        APIError(
            status: 503, type: "server_error", code: "insufficient_memory",
            message:
                "The GPU ran out of memory for a prompt of \(promptTokens) tokens. Use a shorter prompt, or run "
                + "`oiu calibrate` to set a context window that fits.")
    }

    /// The GPU ran out of memory while loading a model's weights.
    public static func modelLoadOutOfMemory() -> APIError {
        APIError(
            status: 503, type: "server_error", code: "insufficient_memory",
            message:
                "The GPU ran out of memory while loading the model. Close other programs or choose a smaller model."
        )
    }

    /// The checkpoint could not be loaded, for example because its layout is not supported.
    public static func modelLoadFailed(_ model: String) -> APIError {
        server("Could not load the model \"\(model)\". The log and `oiu status` show the reason.")
    }

    public static func server(_ message: String) -> APIError {
        APIError(status: 500, type: "server_error", code: "server_error", message: message)
    }

    /// The OpenAI JSON body: {"error": {"message", "type", "code"}}.
    public var json: OrderedJSON {
        var error: OrderedObject = ["message": .string(message), "type": .string(type)]
        error["code"] = code.map(OrderedJSON.string) ?? .null
        return .object(["error": .object(error)])
    }

    /// Formats this error in the envelope expected by `format`.
    public func json(for format: APIFormat) -> OrderedJSON {
        switch format {
        case .openAIChat, .openAICompletions, .openAIResponses:
            return json
        case .anthropicMessages:
            let anthropicType: String
            switch status {
            case 400, 413:
                anthropicType = "invalid_request_error"
            case 401:
                anthropicType = "authentication_error"
            case 403:
                anthropicType = "permission_error"
            case 404:
                anthropicType = "not_found_error"
            case 429:
                anthropicType = "rate_limit_error"
            case 503:
                anthropicType = "overloaded_error"
            default:
                anthropicType = "api_error"
            }
            // Anthropic clients and uio recognize context-window errors from "prompt is too long" in the message.
            let anthropicMessage = code == "context_length_exceeded" ? "prompt is too long: \(message)" : message
            var errorObject: OrderedObject = [
                "type": .string(anthropicType),
                "message": .string(anthropicMessage),
            ]
            // Preserve the machine-readable code for critical memory pressure so Anthropic stream clients
            // such as uio can distinguish it from generic overload and retry the interrupted turn.
            if code == "memory_pressure" {
                errorObject["code"] = .string("memory_pressure")
            }
            return .object([
                "type": "error",
                "error": .object(errorObject),
            ])
        }
    }
}
