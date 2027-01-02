import Foundation
import OIUProtocol

/// Model family conventions for Mistral 5 checkpoints, such as Mistral 5 Nano.
///
/// The template writes reasoning between `[THINK]` and `[/THINK]` and a tool call as `[TOOL_CALLS]NAME[ARGS]{...}`. It accepts `system` messages at any position, and leaves out a message whose role it does not know.
public struct Mistral5Family: ModelFamily, Equatable, Sendable {
    /// Creates a Mistral 5 model family instance.
    public init() {}

    public var identifier: String { "mistral5" }
    public var displayName: String { "Mistral 5" }
    public var reasoningDelimiters: ReasoningDelimiters? { ReasoningDelimiters(start: "[THINK]", end: "[/THINK]") }
    public var preferredToolCallFormat: String { "mistral" }
    /// The sparse attention reads single rows of the cache, which MLX's own attention does not do.
    public var eightBitCacheNeedsSpeedPatches: Bool { true }
    /// Nothing has measured yet what 8 bits do to the answers and the speed of this model.
    public var choosesEightBitCache: Bool { false }
    /// The model marks the end of each row of an image, which `ImagePlaceholderGeometry` does not write.
    public var readsImages: Bool { false }
    /// The head takes 1.8 GB that experts could use, makes a prompt take more passes, and replaces copies from the conversation. Nothing has measured yet whether its drafts are worth that.
    public var choosesOwnMTPHead: Bool { false }
    /// The image encoder.
    public var unusedWeightNames: [String] { ["vision_tower.", "multi_modal_projector."] }
    public var streamsExperts: Bool { true }
    /// Steps of 512 to 8,192 tokens took at most 0.75 MB per extra token. The 16-bit cache takes 10,240 bytes per token.
    public var promptStepMemory: PromptStepMemory? {
        PromptStepMemory(bytesPerStepToken: 800_000, cacheBytesPerToken: 11_000)
    }

    /// Returns the start of a tool call, up to its JSON arguments when the tool is known.
    public func forcedToolCallPrefix(named toolName: String?) -> String {
        toolName.map { "[TOOL_CALLS]\($0)[ARGS]" } ?? "[TOOL_CALLS]"
    }

    /// A tool call has no end marker, so the end of the answer closes it.
    public var forcedJSONToolArgumentsSuffix: String? { "</s>" }

    /// Maps `developer` to `system`, because the template would leave the message out.
    public func normalizeMessage(_ message: OrderedJSON, index: Int) -> OrderedJSON {
        guard var object = message.object, object["role"]?.string == "developer" else { return message }
        object["role"] = .string("system")
        return .object(object)
    }

    /// Maps an effort string to one of the model's three levels, or `nil` for an unknown one.
    public static func templateEffort(_ effort: String) -> String? {
        switch effort {
        // The model has no level without reasoning, so the lowest one stands in for it.
        case "none", "off", "minimal", "low": return "low"
        case "medium", "high": return "high"
        case "xhigh", "max": return "max"
        default: return nil
        }
    }

    /// Passes `reasoning_effort`. Without one, the default of the template applies.
    public func templateArguments(for request: ChatRequest, templateSource: String) -> TemplateThinkingResult {
        var arguments = OrderedObject()
        if let effort = request.reasoningEffort {
            if let level = Self.templateEffort(effort) { arguments["reasoning_effort"] = .string(level) }
        } else if let thinking = request.thinkingRequested {
            arguments["reasoning_effort"] = .string(thinking ? "high" : "low")
        }
        return TemplateThinkingResult(arguments: arguments)
    }

    /// Mistral 5 always reasons.
    public func hasBuiltinReasoning(templateSource: String?) -> Bool {
        true
    }
}
