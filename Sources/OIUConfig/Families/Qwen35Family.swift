import Foundation
import OIUProtocol

/// Model family conventions for Qwen3.5, Qwen3.8, and earlier Qwen chat checkpoints.
///
/// Qwen chat templates accept a system message only at index 0 and iterate over tool-call arguments
/// as objects. They toggle reasoning through the `enable_thinking` template variable and `<think>`
/// tags, and share `Qwen3VLProcessor` for vision inputs.
public struct Qwen35Family: ModelFamily, Equatable, Sendable {
    /// Creates a Qwen3.5 / Qwen3.8 model family instance.
    public init() {}

    public var identifier: String { "qwen35" }
    public var displayName: String { "Qwen3.5 / Qwen3.8" }
    public var reasoningDelimiters: ReasoningDelimiters? { ReasoningDelimiters(start: "<think>", end: "</think>") }
    public var preferredToolCallFormat: String { "qwen3_5" }
    public var fillInMiddle: FillInMiddleTokens? { .qwen }

    /// Returns the Qwen3.5 XML opening tool-call prefix for forced `tool_choice`.
    public func forcedToolCallPrefix(named toolName: String?) -> String {
        if let toolName {
            return "<tool_call>\n<function=\(toolName)>\n"
        }
        return "<tool_call>\n<function="
    }
    public var auxiliaryMTPFiles: [String] { ["optiq/mtp.safetensors"] }
    /// Nearly every product of these models is dense and large enough to gain.
    public var int8PrefillPaths: Set<Int8PrefillPath> { [.dense] }

    /// Maps `developer` at index 0 to `system`, later `system`/`developer` messages to `user`, and
    /// parses JSON string tool-call arguments into ordered objects.
    public func normalizeMessage(_ message: OrderedJSON, index: Int) -> OrderedJSON {
        Self.normalizeQwenMessage(message, index: index)
    }

    /// Maps `reasoningEffort` or `thinkingRequested` onto Qwen's `enable_thinking` template boolean.
    public func templateArguments(for request: ChatRequest, templateSource: String) -> TemplateThinkingResult {
        let requestedEnable: Bool?
        if let thinking = request.thinkingRequested {
            requestedEnable = thinking
        } else if let effort = request.reasoningEffort {
            requestedEnable = ModelFamilyRegistry.effortEnablesThinking(effort)
        } else {
            requestedEnable = nil
        }
        guard let requestedEnable else { return TemplateThinkingResult() }
        var arguments = OrderedObject()
        arguments["enable_thinking"] = .bool(requestedEnable)
        let warning =
            templateSource.contains("enable_thinking")
            ? nil
            : "chat template for \(identifier) does not reference enable_thinking; reasoning_effort may be ignored"
        return TemplateThinkingResult(arguments: arguments, warning: warning)
    }

    /// Returns the checkpoint's Qwen3-VL image size rule when vision processor config is present.
    public func imageSizeRule(in modelDirectory: URL) -> any ImageSizeRule {
        ModelFamilyRegistry.loadQwenImageSizeRule(in: modelDirectory) ?? FallbackImageSizeRule.claudeHigh
    }

    /// Qwen3.5 and Qwen3.8 checkpoints support reasoning natively.
    public func hasBuiltinReasoning(templateSource: String?) -> Bool {
        true
    }

    /// Shared Qwen message normalization used by both `Qwen35Family` and `Qwen4Family`.
    static func normalizeQwenMessage(_ message: OrderedJSON, index: Int) -> OrderedJSON {
        guard var object = message.object, let role = object["role"]?.string else { return message }
        // Qwen templates only accept a system message at the start. uio sends later
        // notices (for example after an interrupted run) as system messages, so
        // those become user messages instead of failing the whole conversation.
        if role == "developer" || (role == "system" && index > 0) {
            object["role"] = .string(index == 0 ? "system" : "user")
        }
        if let calls = object["tool_calls"]?.array {
            object["tool_calls"] = .array(calls.map(normalizeQwenToolCall))
        }
        return .object(object)
    }

    /// Converts OpenAI JSON-string tool-call arguments into an object so Qwen templates can iterate keys.
    static func normalizeQwenToolCall(_ call: OrderedJSON) -> OrderedJSON {
        guard var object = call.object, var function = object["function"]?.object else { return call }
        if let text = function["arguments"]?.string {
            if let parsed = try? OrderedJSON.parse(text), parsed.object != nil {
                function["arguments"] = parsed
            } else {
                function["arguments"] = .object(["arguments": .string(text)])
            }
        }
        object["function"] = .object(function)
        return .object(object)
    }
}
