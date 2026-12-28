import Foundation
import OIUProtocol

/// Model family conventions for Qwen4 checkpoints.
///
/// Qwen4 shares Qwen message normalization, `<think>` delimiters, `Qwen3VLProcessor` vision rules,
/// and the `optiq/mtp.safetensors` auxiliary drafter fallback, while adding four-level
/// `reasoning_effort` (`off`, `low`, `high`, `xhigh`) and primed-cache verify warm-up.
public struct Qwen4Family: ModelFamily, Equatable, Sendable {
    /// Creates a Qwen4 model family instance.
    public init() {}

    public var identifier: String { "qwen4" }
    public var displayName: String { "Qwen4" }
    public var reasoningDelimiters: ReasoningDelimiters? { ReasoningDelimiters(start: "<think>", end: "</think>") }
    public var preferredToolCallFormat: String { "qwen3_5" }
    /// The tokenizer has Qwen's tokens for this, but the model repeats text from before the gap and writes on past its end.
    public var fillInMiddle: FillInMiddleTokens? { nil }

    /// Returns the Qwen4 XML opening tool-call prefix for forced `tool_choice`.
    public func forcedToolCallPrefix(named toolName: String?) -> String {
        if let toolName {
            return "<tool_call>\n<function=\(toolName)>\n"
        }
        return "<tool_call>\n<function="
    }
    public var auxiliaryMTPFiles: [String] { ["optiq/mtp.safetensors"] }
    public var warmUpNeedsPrimedCache: Bool { true }
    /// The routed experts, and the large projections of the attention. The router, the indexer, the
    /// hyper-connections and the shared expert are too small to gain, so they stay 16-bit.
    public var int8PrefillPaths: Set<Int8PrefillPath> { [.dense, .experts] }
    /// The sparse attention reads single rows of the cache, which MLX's own attention does not do.
    public var eightBitCacheNeedsSpeedPatches: Bool { true }
    /// Only this family has its expert layers split at the router (`qwen4/expert-streaming`).
    public var streamsExperts: Bool { true }
    /// Steps of 2,048 to 16,384 tokens took 0.71 to 0.86 MB per token. The 16-bit cache takes 23,200 bytes per token, rounded up for the MTP head.
    public var promptStepMemory: PromptStepMemory? {
        PromptStepMemory(bytesPerStepToken: 900_000, cacheBytesPerToken: 25_000)
    }

    /// Maps `developer` at index 0 to `system`, later `system`/`developer` to `user`, and tool-call
    /// argument JSON strings to ordered objects.
    public func normalizeMessage(_ message: OrderedJSON, index: Int) -> OrderedJSON {
        Qwen35Family.normalizeQwenMessage(message, index: index)
    }

    /// Returns true when `templateSource` declares Qwen4's four effort names alongside `reasoning_effort`.
    public static func detectsQwen4Effort(in templateSource: String) -> Bool {
        templateSource.contains("reasoning_effort")
            && ["xhigh", "high", "low", "off"].allSatisfy { templateSource.contains($0) }
    }

    /// Maps an OpenAI or uio effort string to Qwen4's four levels (`off`, `low`, `high`, `xhigh`).
    public static func templateEffort(_ effort: String) -> String? {
        switch effort {
        case "none", "off", "minimal": return "off"
        case "low": return "low"
        case "medium", "high": return "high"
        case "xhigh", "max": return "xhigh"
        default: return nil
        }
    }

    /// Warns at renderer initialization when a Qwen4 template lacks Qwen4's `reasoning_effort` levels.
    public func validateTemplate(_ templateSource: String, modelName: String) -> [String] {
        guard !Self.detectsQwen4Effort(in: templateSource) else { return [] }
        return [
            "prompt renderer: chat template for \(modelName) does not declare Qwen4 reasoning_effort levels, falling back to enable_thinking"
        ]
    }

    /// Maps effort onto Qwen4's `reasoning_effort` when the template declares it, or falls back to `enable_thinking`.
    public func templateArguments(for request: ChatRequest, templateSource: String) -> TemplateThinkingResult {
        var arguments = OrderedObject()
        if Self.detectsQwen4Effort(in: templateSource) {
            if let effort = request.reasoningEffort {
                // Qwen4's template refuses enable_thinking next to a disagreeing reasoning_effort.
                if let level = Self.templateEffort(effort) {
                    arguments["reasoning_effort"] = .string(level)
                }
            } else if let thinking = request.thinkingRequested {
                arguments["reasoning_effort"] = .string(thinking ? "high" : "off")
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
        if let requestedEnable {
            arguments["enable_thinking"] = .bool(requestedEnable)
        }
        return TemplateThinkingResult(arguments: arguments)
    }

    /// Returns the checkpoint's Qwen3-VL image size rule when vision processor config is present.
    public func imageSizeRule(in modelDirectory: URL) -> any ImageSizeRule {
        ModelFamilyRegistry.loadQwenImageSizeRule(in: modelDirectory) ?? FallbackImageSizeRule.claudeHigh
    }

    /// Qwen4 checkpoints support reasoning natively.
    public func hasBuiltinReasoning(templateSource: String?) -> Bool {
        true
    }
}
