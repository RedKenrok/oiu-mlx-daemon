import Foundation
import OIUProtocol

/// Start and end markers that bound a model family's reasoning block inside rendered prompts and output.
public struct ReasoningDelimiters: Equatable, Sendable {
    public let start: String
    public let end: String

    /// Creates a reasoning delimiter pair.
    public init(start: String, end: String) {
        self.start = start
        self.end = end
    }
}

/// The special tokens with which a model writes the text between two pieces of a file.
public struct FillInMiddleTokens: Equatable, Sendable {
    /// Marks the text before the gap.
    public let prefix: String
    /// Marks the text after the gap.
    public let suffix: String
    /// Marks the place where the model begins to write.
    public let middle: String
    /// Tokens that can only come after the gap, such as the start of another file. The answer ends at them.
    public let ends: [String]

    /// Creates the tokens of one model family.
    public init(prefix: String, suffix: String, middle: String, ends: [String]) {
        self.prefix = prefix
        self.suffix = suffix
        self.middle = middle
        self.ends = ends
    }

    /// The tokens of the Qwen models.
    public static let qwen = FillInMiddleTokens(
        prefix: "<|fim_prefix|>", suffix: "<|fim_suffix|>", middle: "<|fim_middle|>",
        ends: [
            "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>",
            "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
        ])

    /// Builds the prompt that asks for the text between `before` and `after`.
    public func prompt(before: String, after: String) -> String { prefix + before + suffix + after + middle }

    /// Whether the tokenizer files in `directory` name all three tokens. This only searches the files, because the catalog reads them for every model at startup.
    func areNamed(in directory: URL) -> Bool {
        ["tokenizer_config.json", "tokenizer.json"].contains { name in
            guard let data = try? Data(contentsOf: directory.appendingPathComponent(name), options: .mappedIfSafe)
            else { return false }
            return [prefix, suffix, middle].allSatisfy { data.range(of: Data("\"\($0)\"".utf8)) != nil }
        }
    }
}

/// Template variables computed by a `ModelFamily` for one request, plus an optional warning when
/// the template lacks a feature the family or request asked for.
public struct TemplateThinkingResult: Equatable, Sendable {
    public let arguments: OrderedObject
    public let warning: String?

    /// Creates a template thinking result.
    public init(arguments: OrderedObject = OrderedObject(), warning: String? = nil) {
        self.arguments = arguments
        self.warning = warning
    }
}

/// The products of a prompt step that `prefill_bits = 8` runs with 8-bit activations. The raw value is part
/// of the disk cache fingerprint.
public enum Int8PrefillPath: String, Equatable, Sendable {
    /// The routed experts, with oiu's kernel (`qwen4/int8-prefill-experts`).
    case experts
    /// The large dense products, with MLX's own kernel (`patches/mlx/int8-dense-products`).
    case dense

    /// The products in words, for the log.
    public var summary: String {
        switch self {
        case .experts: "routed experts"
        case .dense: "dense products"
        }
    }
}

/// What reading a prompt adds to memory, measured on a real checkpoint.
public struct PromptStepMemory: Equatable, Sendable {
    /// The temporary memory of a step, per token of the step.
    public let bytesPerStepToken: Int
    /// The growth of the caches per token, used until a request has measured it.
    public let cacheBytesPerToken: Int
}

/// Encapsulates all model-family-specific conventions so adding a new family is one file plus tests.
///
/// Selected once from the checkpoint's `config.json` (`model_type` and `architectures`) and logged
/// at model load (`model family: ...`).
public protocol ModelFamily: Sendable {
    /// Short stable identifier logged at load (for example `"qwen35"`, `"qwen4"`, `"muse_glimmer"`, `"gemma"`, `"generic"`).
    var identifier: String { get }
    /// Human-readable family name used in user-facing descriptions.
    var displayName: String { get }
    /// Start and end reasoning markers used to detect primed reasoning blocks in rendered prompts.
    var reasoningDelimiters: ReasoningDelimiters? { get }
    /// Default tool-call format identifier written by this family (matches `MLXLMCommon.ToolCallFormat.rawValue`).
    var preferredToolCallFormat: String { get }
    /// Auxiliary relative MTP weight paths checked inside a checkpoint folder when `mtp_file` is absent.
    var auxiliaryMTPFiles: [String] { get }
    /// Whether speculative verify warm-up should run after a short 16-token prompt instead of an empty cache.
    var warmUpNeedsPrimedCache: Bool { get }
    /// The products that `prefill_bits = 8` runs with 8-bit activations. Empty keeps 16-bit prefill.
    var int8PrefillPaths: Set<Int8PrefillPath> { get }
    /// Whether `kv_bits = 8` needs the speed patches, because only their kernels read 8-bit rows for this family.
    var eightBitCacheNeedsSpeedPatches: Bool { get }
    /// Whether `kv_bits = "auto"` may give 8 bits for this family.
    var choosesEightBitCache: Bool { get }
    /// Whether the attention of this family can use the fast kernels for an 8-bit cache.
    var usesFastEightBitAttention: Bool { get }
    /// Whether oiu can prepare images for this family.
    var readsImages: Bool { get }
    /// Whether oiu drafts with the MTP head in a checkpoint of this family when `drafting` is not set.
    var choosesOwnMTPHead: Bool { get }
    /// Parts of the names of the weights that oiu does not load for this family.
    var unusedWeightNames: [String] { get }
    /// Whether `expert_memory` works for this family.
    var streamsExperts: Bool { get }
    /// Part of the names of the lookup tables that can stay in the checkpoint file, or nil without such tables.
    var lookupTableName: String? { get }
    /// The memory that reading a prompt needs, for families that stream experts.
    var promptStepMemory: PromptStepMemory? { get }
    /// Whether this family uses sliding-window attention layers that need snapshots in caches instead of cutback.
    var hasSlidingWindowLayers: Bool { get }

    /// Normalizes one validated OpenAI-shape message into the shape this family's chat template expects.
    func normalizeMessage(_ message: OrderedJSON, index: Int) -> OrderedJSON

    /// Maps a request's `reasoningEffort` and `thinkingRequested` onto template variables for `templateSource`.
    func templateArguments(for request: ChatRequest, templateSource: String) -> TemplateThinkingResult

    /// Checks `templateSource` at renderer initialization and returns warnings for expected features that are absent.
    func validateTemplate(_ templateSource: String, modelName: String) -> [String]

    /// Returns the `ImageSizeRule` for a checkpoint in `modelDirectory`, falling back to uio's `claude-high` rule.
    func imageSizeRule(in modelDirectory: URL) -> any ImageSizeRule

    /// Whether checkpoints in this family support reasoning even when the template does not mention `<think>`.
    func hasBuiltinReasoning(templateSource: String?) -> Bool

    /// Returns the opening text prefix that begins a tool call in this family's native tool-call format,
    /// optionally fixing the target function `toolName` when `tool_choice` names a specific tool.
    func forcedToolCallPrefix(named toolName: String?) -> String

    /// Closing suffix emitted after a schema-constrained JSON arguments object for a forced named
    /// tool call, or `nil` when this family does not place raw JSON arguments directly after
    /// `forcedToolCallPrefix(named:)`.
    var forcedJSONToolArgumentsSuffix: String? { get }

    /// True when this family emits Qwen XML tool calls (`<tool_call>\n<function=NAME>\n<parameter=KEY>...`)
    /// so forced named tool calls can constrain parameter tags and typed values against the tool schema.
    var supportsQwenXMLToolSchema: Bool { get }

    /// True when this family addresses every message to a recipient (`to=user<|message|>...`), so a
    /// forced tool call or structured answer must start after the header of the right frame.
    var writesRecipientFrames: Bool { get }

    /// True when the family's tool-call parser refuses a call that leaves out a required field, even
    /// when the field accepts `null`.
    var toolParserRejectsMissingNullableArguments: Bool { get }

    /// The tokens for completing in the middle of a text, or nil when the family was not trained for it.
    var fillInMiddle: FillInMiddleTokens? { get }
}

extension ModelFamily {
    /// Normalizes every message in `request` for this model family.
    public func adapt(_ request: ChatRequest) -> ChatRequest {
        var adapted = request
        adapted.messages = request.messages.enumerated().map { index, message in
            normalizeMessage(message, index: index)
        }
        return adapted
    }

    /// Default message normalization leaves messages untouched.
    public func normalizeMessage(_ message: OrderedJSON, index: Int) -> OrderedJSON {
        message
    }

    /// Default auxiliary MTP paths list is empty.
    public var auxiliaryMTPFiles: [String] { [] }

    /// Default warm-up does not require a primed prefix before verify steps.
    public var warmUpNeedsPrimedCache: Bool { false }

    /// No path: a family uses INT8 prefill only after its drift has been measured.
    public var int8PrefillPaths: Set<Int8PrefillPath> { [] }

    /// Most families read an 8-bit cache with MLX's own attention.
    public var eightBitCacheNeedsSpeedPatches: Bool { false }

    /// For most families, measurements show that 8 bits are a good default.
    public var choosesEightBitCache: Bool { true }

    /// Most families share the attention that picks a fast kernel.
    public var usesFastEightBitAttention: Bool { true }

    /// oiu prepares images for most families with a vision encoder.
    public var readsImages: Bool { true }

    /// For most families, measurements show that drafting with the head is a good default.
    public var choosesOwnMTPHead: Bool { true }

    /// oiu loads all weights of most families.
    public var unusedWeightNames: [String] { [] }

    /// Most families keep all of their weights in memory.
    public var streamsExperts: Bool { false }

    /// Most families have no tables that can stay in the checkpoint file.
    public var lookupTableName: String? { nil }

    /// Only measured for families that stream experts.
    public var promptStepMemory: PromptStepMemory? { nil }

    /// Default families do not require sliding-window snapshot handling beyond standard `KVCache.isTrimmable`.
    public var hasSlidingWindowLayers: Bool { false }

    /// Default template validation produces no warnings.
    public func validateTemplate(_ templateSource: String, modelName: String) -> [String] {
        []
    }

    /// Default image size rule is uio's `claude-high` fallback.
    public func imageSizeRule(in modelDirectory: URL) -> any ImageSizeRule {
        FallbackImageSizeRule.claudeHigh
    }

    /// Default reasoning check looks for common reasoning markers or variables in the chat template.
    public func hasBuiltinReasoning(templateSource: String?) -> Bool {
        guard let templateSource else { return false }
        return templateSource.contains("<think>")
            || templateSource.contains("<|thought>")
            || templateSource.contains("enable_thinking")
            || templateSource.contains("reasoning_effort")
    }

    /// Default Hermes JSON tool-call prefix for forced `tool_choice`.
    public func forcedToolCallPrefix(named toolName: String?) -> String {
        if let toolName {
            return "<tool_call>\n{\"name\": \"\(toolName)\", \"arguments\": "
        }
        return "<tool_call>\n{\"name\": \""
    }

    /// Default closing suffix for families whose forced tool-call prefix opens a Hermes JSON object.
    public var forcedJSONToolArgumentsSuffix: String? {
        (preferredToolCallFormat == "json" || preferredToolCallFormat == "gemma") ? "}\n</tool_call>" : nil
    }

    /// Most families write the answer and tool calls without a recipient.
    public var writesRecipientFrames: Bool { false }

    /// Most tool-call parsers accept a call without all required fields.
    public var toolParserRejectsMissingNullableArguments: Bool { false }

    /// A family completes in the middle only after its tokens and its answers have been checked.
    public var fillInMiddle: FillInMiddleTokens? { nil }

    /// True for Qwen XML families (`qwen3_5`), whose forced named tool calls accept Qwen XML parameter constraints.
    public var supportsQwenXMLToolSchema: Bool {
        preferredToolCallFormat == "qwen3_5"
    }
}

/// Selects the `ModelFamily` once from a checkpoint's `config.json` (`model_type` and `architectures`).
public enum ModelFamilyRegistry {
    /// Reads `config.json` in `directory` and returns the matching `ModelFamily`.
    public static func detect(in directory: URL) -> any ModelFamily {
        let configuration =
            (try? Data(contentsOf: directory.appendingPathComponent("config.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
        let modelType = (configuration["model_type"] as? String) ?? ""
        let architectures = (configuration["architectures"] as? [String]) ?? []
        return detect(modelType: modelType, architectures: architectures)
    }

    /// Returns the matching `ModelFamily` for `modelType` and `architectures`.
    public static func detect(modelType: String, architectures: [String] = []) -> any ModelFamily {
        let normalizedType = modelType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let normalizedArchitectures = architectures.map { $0.lowercased() }

        if normalizedType.hasPrefix("qwen4")
            || normalizedArchitectures.contains(where: { $0.contains("qwen4") })
        {
            return Qwen4Family()
        }
        if normalizedType.hasPrefix("qwen")
            || normalizedArchitectures.contains(where: { $0.contains("qwen") })
        {
            return Qwen35Family()
        }
        // Not `muse` alone: other Muse models do not share these conventions.
        if normalizedType.hasPrefix("muse_glimmer")
            || normalizedArchitectures.contains(where: { $0.contains("museglimmer") })
        {
            return MuseGlimmerFamily()
        }
        // Not `mistral` alone: older Mistral models do not share these conventions.
        if normalizedType.hasPrefix("mistral_large5")
            || normalizedArchitectures.contains(where: { $0.contains("mistrallarge5") })
        {
            return Mistral5Family()
        }
        if normalizedType.hasPrefix("gemma")
            || normalizedType == "diffusion_gemma"
            || normalizedArchitectures.contains(where: { $0.contains("gemma") })
        {
            let isGemma4 =
                normalizedType.hasPrefix("gemma4")
                || normalizedType == "diffusion_gemma"
                || normalizedArchitectures.contains(where: { $0.contains("gemma4") })
            return GemmaFamily(isGemma4: isGemma4)
        }
        return GenericFamily()
    }

    /// Reads a `QwenVLImageSizeRule` from `preprocessor_config.json` or `processor_config.json` when present.
    static func loadQwenImageSizeRule(in modelDirectory: URL) -> QwenVLImageSizeRule? {
        let preprocessorURL = modelDirectory.appendingPathComponent("preprocessor_config.json")
        let processorURL = modelDirectory.appendingPathComponent("processor_config.json")
        guard let processorData = (try? Data(contentsOf: preprocessorURL)) ?? (try? Data(contentsOf: processorURL)),
            let raw = (try? JSONSerialization.jsonObject(with: processorData)) as? [String: Any]
        else { return nil }
        let config = (raw["image_processor"] as? [String: Any]) ?? raw
        guard let patchSize = (config["patch_size"] as? NSNumber)?.intValue,
            let mergeSize = (config["merge_size"] as? NSNumber)?.intValue,
            patchSize > 0, mergeSize > 0
        else { return nil }
        let size = config["size"] as? [String: Any]
        let minPixels =
            (config["min_pixels"] as? NSNumber)?.intValue
            ?? (size?["min_pixels"] as? NSNumber)?.intValue
            ?? (size?["shortest_edge"] as? NSNumber)?.intValue
            ?? (4 * 28 * 28)
        let maxPixels =
            (config["max_pixels"] as? NSNumber)?.intValue
            ?? (size?["max_pixels"] as? NSNumber)?.intValue
            ?? (size?["longest_edge"] as? NSNumber)?.intValue
            ?? (16_384 * 28 * 28)
        let factor = patchSize * mergeSize
        let budgetedMaxPixels = QwenVLImageSizeRule.defaultVisionTokenBudgetPixels(
            factor: factor, ceiling: maxPixels)
        return QwenVLImageSizeRule(
            patchSize: patchSize, mergeSize: mergeSize,
            minPixels: minPixels, maxPixels: budgetedMaxPixels)
    }

    /// Determines whether an effort string requests thinking (`true`) or disables it (`false`).
    static func effortEnablesThinking(_ effort: String) -> Bool {
        !["none", "off", "minimal"].contains(effort)
    }
}
