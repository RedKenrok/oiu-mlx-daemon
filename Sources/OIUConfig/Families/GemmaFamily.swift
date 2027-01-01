import Foundation
import OIUProtocol

/// Model family conventions for Gemma 3 and Gemma 4 checkpoints.
///
/// Gemma checkpoints use `<start_of_turn>` / `<end_of_turn>` turn markers and sliding-window
/// attention layers (stored via snapshots because rotating KV caches cannot be trimmed back).
/// Gemma 4 adds labeled reasoning channels (`<|channel>` / `<channel|>`), toggled through
/// `enable_thinking`, Gemma 4 function-call markers (`<|tool_call>` / `<tool_call|>`), and
/// aspect-ratio-preserving soft-token image sizing.
public struct GemmaFamily: ModelFamily, Equatable, Sendable {
    /// True for Gemma 4 checkpoints (which have native channel reasoning, `gemma4` tool format, and aspect-preserving vision).
    public let isGemma4: Bool

    /// Creates a Gemma model family instance for either Gemma 4 or earlier Gemma checkpoints.
    public init(isGemma4: Bool = false) {
        self.isGemma4 = isGemma4
    }

    public var identifier: String { isGemma4 ? "gemma4" : "gemma" }
    public var displayName: String { isGemma4 ? "Gemma 4" : "Gemma" }

    public var reasoningDelimiters: ReasoningDelimiters? {
        isGemma4 ? ReasoningDelimiters(start: "<|channel>", end: "<channel|>") : nil
    }

    public var preferredToolCallFormat: String {
        isGemma4 ? "gemma4" : "gemma"
    }

    /// Returns the Gemma function-call prefix for forced `tool_choice`.
    public func forcedToolCallPrefix(named toolName: String?) -> String {
        if isGemma4 {
            if let toolName {
                return "<|tool_call>call:\(toolName){"
            }
            return "<|tool_call>call:"
        }
        if let toolName {
            return "<tool_call>\n{\"name\": \"\(toolName)\", \"arguments\": "
        }
        return "<tool_call>\n{\"name\": \""
    }

    /// Gemma 3 and Gemma 4 interleave sliding-window attention layers (`RotatingKVCache`) with global layers.
    public var hasSlidingWindowLayers: Bool { true }

    /// Gemma 4 calls the separate quantized products itself, and its heads are too large for the fast kernels.
    public var usesFastEightBitAttention: Bool { !isGemma4 }

    /// Warns at renderer initialization when a Gemma 4 template omits its `enable_thinking` toggle.
    public func validateTemplate(_ templateSource: String, modelName: String) -> [String] {
        guard isGemma4, !templateSource.contains("enable_thinking") else { return [] }
        return [
            "prompt renderer: chat template for \(modelName) does not declare enable_thinking for Gemma 4 reasoning"
        ]
    }

    /// Maps reasoning requests onto `enable_thinking` when the template supports it.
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
                    "chat template for \(identifier) does not declare enable_thinking; ignoring reasoning effort")
        }
        var arguments = OrderedObject()
        arguments["enable_thinking"] = .bool(requestedEnable)
        return TemplateThinkingResult(arguments: arguments)
    }

    /// Returns Gemma 4's aspect-ratio-preserving image size rule when vision config is present, or uio's fallback rule.
    public func imageSizeRule(in modelDirectory: URL) -> any ImageSizeRule {
        guard isGemma4 else { return FallbackImageSizeRule.claudeHigh }
        let preprocessorURL = modelDirectory.appendingPathComponent("preprocessor_config.json")
        let processorURL = modelDirectory.appendingPathComponent("processor_config.json")
        let configURL = modelDirectory.appendingPathComponent("config.json")
        let processorRaw =
            ((try? Data(contentsOf: preprocessorURL)) ?? (try? Data(contentsOf: processorURL)))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let modelConfig =
            (try? Data(contentsOf: configURL))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        guard modelConfig?["vision_config"] is [String: Any] || processorRaw != nil else {
            return FallbackImageSizeRule.claudeHigh
        }
        let imageConfig = (processorRaw?["image_processor"] as? [String: Any]) ?? processorRaw ?? [:]
        let vision = modelConfig?["vision_config"] as? [String: Any] ?? [:]
        let patchSize =
            (imageConfig["patch_size"] as? NSNumber)?.intValue
            ?? (vision["patch_size"] as? NSNumber)?.intValue
            ?? 16
        let poolingKernelSize =
            (imageConfig["pooling_kernel_size"] as? NSNumber)?.intValue
            ?? (vision["pooling_kernel_size"] as? NSNumber)?.intValue
            ?? 3
        let maxSoftTokens =
            (imageConfig["max_soft_tokens"] as? NSNumber)?.intValue
            ?? (imageConfig["image_seq_length"] as? NSNumber)?.intValue
            ?? 280
        return Gemma4ImageSizeRule(
            patchSize: patchSize, poolingKernelSize: poolingKernelSize, maxSoftTokens: maxSoftTokens)
    }

    /// Gemma 4 checkpoints have native reasoning channels; Gemma 3 relies on its chat template.
    public func hasBuiltinReasoning(templateSource: String?) -> Bool {
        if isGemma4 { return true }
        guard let templateSource else { return false }
        return templateSource.contains("<think>") || templateSource.contains("enable_thinking")
    }
}
