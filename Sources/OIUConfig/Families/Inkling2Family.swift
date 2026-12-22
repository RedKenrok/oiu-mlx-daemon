import Foundation
import OIUProtocol

/// Model family conventions for Inkling 2 checkpoints.
///
/// Inkling 2 uses message frames (`<|content_thinking|>` closed by `<|end_message|>`), JSON tool
/// invocations in `<|content_invoke_tool_json|>` frames, and native-patch vision blocks. Its
/// template accepts system messages at any position, but refuses the `developer` role and tool-call
/// arguments that are still a JSON string.
public struct Inkling2Family: ModelFamily, Equatable, Sendable {
    /// Creates an Inkling 2 model family instance.
    public init() {}

    public var identifier: String { "inkling2" }
    public var displayName: String { "Inkling 2" }
    public var reasoningDelimiters: ReasoningDelimiters? {
        ReasoningDelimiters(start: "<|content_thinking|>", end: "<|end_message|>")
    }
    public var preferredToolCallFormat: String { "inkling" }
    /// The model checks two tokens at almost twice the cost of one, which the accepted drafts do not repay.
    public var draftsByDefault: Bool { false }

    /// Maps `developer` to `system`, and parses JSON string tool-call arguments into ordered objects.
    public func normalizeMessage(_ message: OrderedJSON, index: Int) -> OrderedJSON {
        guard var object = message.object else { return message }
        if object["role"]?.string == "developer" {
            object["role"] = .string("system")
        }
        if let calls = object["tool_calls"]?.array {
            object["tool_calls"] = .array(calls.map(Qwen35Family.normalizeQwenToolCall))
        }
        return .object(object)
    }

    /// Maps an effort string to a level that Inkling 2's template knows, or `nil` for an unknown one.
    static func templateEffort(_ effort: String) -> String? {
        switch effort {
        case "none", "off": return "none"
        case "minimal", "low", "medium", "high", "xhigh", "max": return effort
        default: return nil
        }
    }

    /// Passes `reasoning_effort`, or `enable_thinking` for a template that reads that instead.
    public func templateArguments(for request: ChatRequest, templateSource: String) -> TemplateThinkingResult {
        if templateSource.contains("reasoning_effort") {
            var arguments = OrderedObject()
            if let effort = request.reasoningEffort {
                // The template raises an error for an unknown level, so its default applies instead.
                if let level = Self.templateEffort(effort) {
                    arguments["reasoning_effort"] = .string(level)
                }
            } else if request.thinkingRequested == false {
                arguments["reasoning_effort"] = .string("none")
            }
            return TemplateThinkingResult(arguments: arguments)
        }
        let requestedEnable: Bool?
        if let thinking = request.thinkingRequested {
            requestedEnable = thinking
        } else if let effort = request.reasoningEffort {
            requestedEnable = ModelFamilyRegistry.effortEnablesThinking(effort)
        } else {
            requestedEnable = nil
        }
        guard let requestedEnable else { return TemplateThinkingResult() }
        guard templateSource.contains("enable_thinking") else {
            return TemplateThinkingResult(
                warning:
                    "chat template for \(identifier) does not declare a thinking toggle; ignoring reasoning effort")
        }
        var arguments = OrderedObject()
        arguments["enable_thinking"] = .bool(requestedEnable)
        return TemplateThinkingResult(arguments: arguments)
    }

    /// Reads Inkling 2's native patch and adapter merge sizes from `config.json`.
    public func imageSizeRule(in modelDirectory: URL) -> any ImageSizeRule {
        let configURL = modelDirectory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configURL),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let vision = root["vision_config"] as? [String: Any]
        else {
            return FallbackImageSizeRule.claudeHigh
        }
        let patchSize = (vision["native_patch_size"] as? NSNumber)?.intValue ?? 20
        let mergeSize = (vision["adapter_merge_size"] as? NSNumber)?.intValue ?? 2
        return Inkling2ImageSizeRule(patchSize: patchSize, mergeSize: mergeSize)
    }

    /// Inkling 2 checkpoints support frame-based reasoning natively.
    public func hasBuiltinReasoning(templateSource: String?) -> Bool {
        true
    }
}
