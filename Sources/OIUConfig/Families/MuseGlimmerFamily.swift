import Foundation
import OIUProtocol

/// Model family conventions for Muse Glimmer checkpoints.
///
/// Muse Glimmer writes each message as a frame with a recipient: `to=self` holds private reasoning, `to=user` the answer, and `to=NAME` a tool call in ATEM tags. Its template accepts `system` and `developer` messages at any position, but refuses tool-call arguments that are still a JSON string.
public struct MuseGlimmerFamily: ModelFamily, Equatable, Sendable {
    /// Creates a Muse Glimmer model family instance.
    public init() {}

    public var identifier: String { "muse_glimmer" }
    public var displayName: String { "Muse Glimmer" }
    public var reasoningDelimiters: ReasoningDelimiters? {
        ReasoningDelimiters(start: "to=self<|message|>", end: "<|eom|>")
    }
    public var preferredToolCallFormat: String { "atem" }
    public var hasSlidingWindowLayers: Bool { true }
    public var writesRecipientFrames: Bool { true }
    public var toolParserRejectsMissingNullableArguments: Bool { true }
    /// The large dense products. Those with 5-bit weights stay 16-bit, because MLX's kernel does not read them.
    public var int8PrefillPaths: Set<Int8PrefillPath> { [.dense] }

    /// Parses JSON string tool-call arguments into ordered objects.
    public func normalizeMessage(_ message: OrderedJSON, index: Int) -> OrderedJSON {
        guard var object = message.object, let calls = object["tool_calls"]?.array else { return message }
        object["tool_calls"] = .array(calls.map(Qwen35Family.normalizeQwenToolCall))
        return .object(object)
    }

    /// Maps an effort string to a level that the template knows, or `nil` for an unknown one.
    static func templateEffort(_ effort: String) -> String? {
        switch effort {
        // The model has no level without reasoning, so the lowest one stands in for it.
        case "none", "off", "minimal", "low": return "low"
        case "medium", "high", "xhigh": return effort
        case "max": return "xhigh"
        default: return nil
        }
    }

    /// Passes `reasoning_effort`, and the JSON schema of a structured answer, which the template writes into the system message.
    public func templateArguments(for request: ChatRequest, templateSource: String) -> TemplateThinkingResult {
        var arguments = OrderedObject()
        if let effort = request.reasoningEffort {
            // The template raises an error for an unknown level, so its default applies instead.
            if let level = Self.templateEffort(effort) {
                arguments["reasoning_effort"] = .string(level)
            }
        } else if request.thinkingRequested == false {
            arguments["reasoning_effort"] = .string("low")
        }
        if case .jsonSchema(let name, let schema, _) = request.structuredOutput {
            arguments["response_format"] = .object([
                "type": "json_schema",
                "json_schema": .object(["name": .string(name), "schema": schema]),
            ])
        }
        return TemplateThinkingResult(arguments: arguments)
    }

    /// Reads the patch size, the merge size and the token limit of an image from `processor_config.json`.
    public func imageSizeRule(in modelDirectory: URL) -> any ImageSizeRule {
        let configURL = modelDirectory.appendingPathComponent("processor_config.json")
        let root =
            (try? Data(contentsOf: configURL))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
        let processor = root["image_processor"] as? [String: Any] ?? [:]
        let defaults = MuseGlimmerImageSizeRule()
        /// Returns a positive integer setting, or `fallback`.
        func setting(_ key: String, _ fallback: Int) -> Int {
            guard let value = (processor[key] as? NSNumber)?.intValue, value > 0 else { return fallback }
            return value
        }
        return MuseGlimmerImageSizeRule(
            patchSize: setting("patch_size", defaults.patchSize),
            mergeSize: setting("merge_size", defaults.mergeSize),
            maxImageTokens: setting("max_image_tokens", defaults.maxImageTokens))
    }

    /// Muse Glimmer always reasons in its own frame.
    public func hasBuiltinReasoning(templateSource: String?) -> Bool {
        true
    }
}
