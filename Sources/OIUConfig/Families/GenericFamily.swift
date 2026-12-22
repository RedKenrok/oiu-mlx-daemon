import Foundation
import OIUProtocol

/// Default model family for checkpoints that do not match a specialized family (such as Llama,
/// Mistral, Pixtral, SmolVLM2, or DeepSeek).
///
/// Messages are passed untouched, `enable_thinking` is supplied only when the chat template
/// references it, and images use uio's `claude-high` fallback rule before MLXVLM's own processor.
public struct GenericFamily: ModelFamily, Equatable, Sendable {
    /// Creates a generic fallback model family instance.
    public init() {}

    public var identifier: String { "generic" }
    public var displayName: String { "Generic" }
    public var reasoningDelimiters: ReasoningDelimiters? { ReasoningDelimiters(start: "<think>", end: "</think>") }
    public var preferredToolCallFormat: String { "json" }
    public var auxiliaryMTPFiles: [String] { ["optiq/mtp.safetensors"] }

    /// Passes `enable_thinking` only when the checkpoint's template explicitly reads it.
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
        guard templateSource.contains("enable_thinking") else {
            return TemplateThinkingResult(
                warning:
                    "chat template does not declare enable_thinking; ignoring reasoning effort")
        }
        var arguments = OrderedObject()
        arguments["enable_thinking"] = .bool(requestedEnable)
        return TemplateThinkingResult(arguments: arguments)
    }
}
