import Foundation
import OIUProtocol

/// Scan once so discovery and request routing agree until the next daemon start.
public struct ModelCatalog: Sendable {
    public let models: [Configuration]
    private let modelCapabilities: [String: ModelCapabilities]

    /// Use the exact folder name for configuration and, unless an alias is set, for clients.
    public init(_ configuration: Configuration) throws {
        let resolvedModels: [Configuration]
        if let path = configuration.modelsDirectory {
            let root = URL(fileURLWithPath: path)
            let folders: [URL]
            do {
                folders = try FileManager.default.contentsOfDirectory(
                    at: root, includingPropertiesForKeys: [.isDirectoryKey], options: .skipsHiddenFiles)
            } catch {
                throw Self.nothingFound(in: path)
            }
            var found: [Configuration] = []
            var remaining = Set(configuration.profiles.keys)
            for folder in folders.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                let name = folder.lastPathComponent
                let settings = configuration.profiles[name] ?? [:]
                remaining.remove(name)
                guard let enabled = Bool(settings["enabled"] ?? "true") else {
                    throw ConfigurationError(message: "models.\(name).enabled must be true or false")
                }
                if !enabled { continue }
                guard Self.isCheckpoint(folder) else {
                    if !settings.isEmpty { throw ConfigurationError(message: "incomplete checkpoint: \(folder.path)") }
                    continue
                }
                var model = configuration
                model.model = folder.path
                model.modelsDirectory = nil
                found.append(try Self.configure(model, folder: folder))
            }
            if let missing = remaining.sorted().first {
                throw ConfigurationError(message: "missing model folder: \(missing)")
            }
            guard !found.isEmpty else { throw Self.nothingFound(in: path) }
            // A name that could select two checkpoints would make routing depend on the folder order.
            var owners: [String: String] = [:]
            for model in found {
                for name in model.acceptedNames {
                    if let other = owners[name], other != model.folderName {
                        throw ConfigurationError(
                            message: "ambiguous model name \(name): it matches \(other) and \(model.folderName)")
                    }
                    owners[name] = model.folderName
                }
            }
            resolvedModels = found
        } else {
            resolvedModels = [try Self.configure(configuration, folder: URL(fileURLWithPath: configuration.model))]
        }
        models = resolvedModels
        var capabilitiesMap: [String: ModelCapabilities] = [:]
        for model in resolvedModels {
            capabilitiesMap[model.resolvedModelID] = Self.capabilities(for: model)
        }
        modelCapabilities = capabilitiesMap
    }

    /// Returns the cached startup capabilities snapshot for `model`.
    public func capabilities(for model: Configuration) -> ModelCapabilities {
        modelCapabilities[model.resolvedModelID] ?? Self.capabilities(for: model)
    }

    /// One warning for each `memory_cache` that is larger than the memory of this Mac, because older conversations could then push everything else out of memory.
    public func memoryCacheWarnings(totalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) -> [String] {
        models.filter { $0.memoryCache.bytes > totalMemory }.map { model in
            String(
                format: "memory_cache (%@) for %@ is larger than the memory of this Mac (%.1f GB)",
                model.memoryCache.description, model.resolvedModelID, Double(totalMemory) / 1e9)
        }
    }

    /// Name the searched path and the fix, because a new user may not know discovery exists.
    public static func nothingFound(in path: String) -> ConfigurationError {
        ConfigurationError(
            message:
                "no enabled MLX checkpoints in \(path). Put a checkpoint folder there, or run: oiu settings set models_directory DIR"
        )
    }

    /// Validates all per-model profile settings through `SettingDescriptor` without touching the filesystem.
    /// Shared by `Settings.edit`, `ModelCatalog.configure`, `install`, `doctor`, and `serve`.
    public static func validateProfileSettings(folderName name: String, settings: [String: String]) throws {
        for (key, value) in settings {
            guard let descriptor = SettingDescriptor.descriptor(for: key, isProfile: true) else {
                throw ConfigurationError(message: "invalid setting models.\(name).\(key)")
            }
            try descriptor.valueType.validate(value, key: "models.\(name).\(key)")
        }
    }

    /// Apply the checkpoint's profile, cap the context window and record where each value came from.
    public static func configure(_ base: Configuration, folder: URL) throws -> Configuration {
        var model = base
        let name = folder.lastPathComponent
        let settings = base.profiles[name] ?? [:]
        try validateProfileSettings(folderName: name, settings: settings)
        model.profiles = [:]
        if model.modelID == nil, let alias = settings["model_id"] {
            model.modelID = alias
        }
        if let templatePath = settings["chat_template"] {
            model.chatTemplate = Configuration.expand(templatePath)
            model.sources["chat_template"] = "profile"
        }
        if let draftPath = settings["draft_model"] {
            model.draftModel = Configuration.expand(draftPath)
            model.sources["draft_model"] = "profile"
        }
        let fields: [String: WritableKeyPath<Configuration, Int>] = [
            "context_window": \.contextWindow, "max_output_tokens": \.maxOutputTokens,
            "prefill_step_size": \.prefillStepSize,
            "snapshot_interval": \.snapshotInterval,
        ]
        let sizes: [String: WritableKeyPath<Configuration, ByteSize>] = [
            "memory_cache": \.memoryCache, "disk_cache": \.diskCache,
        ]
        let times: [String: WritableKeyPath<Configuration, TimeSpan>] = [
            "keep_warm": \.keepWarm, "unload_after": \.unloadAfter,
        ]
        for (key, value) in settings where !["enabled", "model_id", "chat_template", "draft_model"].contains(key) {
            if key == "temperature", let number = Double(value) {
                if base.sources[key] != "flag" {
                    model.temperature = number
                    model.sources[key] = "profile"
                }
                continue
            }
            if key == "expert_memory", let memory = ExpertMemory(value) {
                if base.sources[key] != "flag" {
                    model.expertMemory = memory
                    model.sources[key] = "profile"
                }
                continue
            }
            if ["mtp_expert_streaming", "wire_memory", "keep_warm_on_battery", "preload"].contains(key),
                let flag = Bool(value)
            {
                if base.sources[key] != "flag" {
                    switch key {
                    case "mtp_expert_streaming": model.mtpExpertStreaming = flag
                    case "wire_memory": model.wireMemory = flag
                    case "keep_warm_on_battery": model.keepWarmOnBattery = flag
                    default: model.preload = flag
                    }
                    model.sources[key] = "profile"
                }
                continue
            }
            if key == "embedding_storage", let mode = EmbeddingStorageMode(rawValue: value) {
                if base.sources[key] != "flag" {
                    model.embeddingStorage = mode
                    model.sources[key] = "profile"
                }
                continue
            }
            if key == "mtp_drafts", let number = Int(value) {
                if base.sources[key] != "flag" {
                    model.mtpDrafts = number
                    model.sources[key] = "profile"
                }
                continue
            }
            if key == "kv_bits" {
                if base.sources[key] != "flag" {
                    // `auto` is no number, so it undoes a global number.
                    model.kvBits = Int(value)
                    model.sources[key] = "profile"
                }
                continue
            }
            if key == "prefill_bits", let number = Int(value) {
                if base.sources[key] != "flag" {
                    model.prefillBits = number
                    model.sources[key] = "profile"
                }
                continue
            }
            if key == "drafting" {
                let methods = try Configuration.parseAllowedList(
                    value, allowed: Configuration.allDraftingMethods, key: "models.\(name).drafting")
                if base.sources[key] != "flag" {
                    model.drafting = methods
                    model.sources[key] = "profile"
                }
                continue
            }
            if key == "prompt_kernels" {
                let kernels = try Configuration.parseAllowedList(
                    value, allowed: Configuration.allPromptKernels, key: "models.\(name).prompt_kernels")
                if base.sources[key] != "flag" {
                    model.promptKernels = kernels
                    model.sources[key] = "profile"
                }
                continue
            }
            if let field = sizes[key], let size = ByteSize(value), base.sources[key] != "flag" {
                model[keyPath: field] = size
                model.sources[key] = "profile"
            }
            if let field = times[key], let time = TimeSpan(value), base.sources[key] != "flag" {
                model[keyPath: field] = time
                model.sources[key] = "profile"
            }
            if let field = fields[key], let number = Int(value), base.sources[key] != "flag" {
                model[keyPath: field] = number
                model.sources[key] = "profile"
            }
        }
        guard model.exitAfter >= model.unloadAfter else {
            throw ConfigurationError(
                message:
                    "exit_after (\(model.exitAfter)) must be at least models.\(name).unload_after (\(model.unloadAfter))"
            )
        }
        // The declared limit is what the model was trained for. It says nothing about
        // how many tokens fit in memory, so it only ever lowers the setting.
        if let limit = declaredContextLimit(folder), limit < model.contextWindow {
            model.contextWindow = limit
            model.sources["context_window"] = "checkpoint"
        }
        // Only the built-in default follows the model. A value that the user set always wins.
        if (model.sources["prefill_step_size"] ?? "default") == "default", isLargeDenseModel(folder),
            model.prefillStepSize > Configuration.largeDensePrefillStepSize
        {
            model.prefillStepSize = Configuration.largeDensePrefillStepSize
            model.sources["prefill_step_size"] = "large dense model"
        }
        // A draft model that the user set is a choice for drafts.
        if (model.sources["drafting"] ?? "default") == "default", model.draftModel == nil,
            !ModelFamilyRegistry.detect(in: folder).choosesOwnMTPHead
        {
            model.drafting.removeAll { $0 == "mtp" }
            model.sources["drafting"] = "default for this model"
        }
        if model.mtp, (model.sources["mtp_drafts"] ?? "default") == "default", let draftPath = model.draftModel,
            let drafts = declaredDraftsPerBlock(URL(fileURLWithPath: Configuration.expand(draftPath)))
        {
            model.mtpDrafts = min(drafts, 15)
            model.sources["mtp_drafts"] = "draft_model"
        }
        if model.kvBits == nil {
            model.kvBits = Configuration.automaticKVBits(for: ModelFamilyRegistry.detect(in: folder))
            model.sources["kv_bits"] = "auto"
        }
        if model.temperature == nil {
            let fallback = declaredTemperature(modelDirectory: folder)
            model.sources["temperature"] = fallback == nil ? "default" : "generation_config.json"
        }
        return model
    }

    /// The tokens that a DFlash 2 draft model writes at once, from its `config.json`, or nil for any other draft model. The first token of the block is the last token of the answer.
    static func declaredDraftsPerBlock(_ folder: URL) -> Int? {
        guard let data = try? Data(contentsOf: folder.appendingPathComponent("config.json")),
            let values = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let draft = values["dflash_config"] as? [String: Any],
            let block = ((values["block_size"] ?? draft["block_size"]) as? NSNumber)?.intValue, block > 1
        else { return nil }
        return block - 1
    }

    /// Reads the default temperature declared in `generation_config.json`, or nil when absent.
    public static func declaredTemperature(modelDirectory: URL) -> Double? {
        guard let data = try? Data(contentsOf: modelDirectory.appending(path: "generation_config.json")),
            let values = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        return (values["temperature"] as? NSNumber)?.doubleValue
    }

    /// Reads the text model's position limit from config.json.
    public static func declaredContextLimit(_ folder: URL) -> Int? {
        declaredTextNumber("max_position_embeddings", folder)
    }

    /// Whether every token passes through the same wide layers: a hidden size of at least 5,120 and no experts.
    ///
    /// The products of such a model take far more than four times as long for 2,048 rows as for 512 rows. The experts of a mixture-of-experts model are the opposite case, because a longer prompt step gives each expert more rows.
    static func isLargeDenseModel(_ folder: URL) -> Bool {
        guard let hiddenSize = declaredTextNumber("hidden_size", folder), hiddenSize >= 5120 else { return false }
        return ["num_experts", "num_local_experts", "n_routed_experts", "num_experts_per_tok"]
            .allSatisfy { declaredTextNumber($0, folder) == nil }
    }

    /// The heads of the attention of a text model.
    public struct AttentionShape: Sendable {
        /// The number of values in each head.
        public var headDimension: Int
        /// The number of query heads.
        public var heads: Int
        /// The number of key heads, which the query heads share.
        public var keyHeads: Int

        /// Takes the three numbers, so a caller can also describe a model that has no folder.
        public init(headDimension: Int, heads: Int, keyHeads: Int) {
            (self.headDimension, self.heads, self.keyHeads) = (headDimension, heads, keyHeads)
        }
    }

    /// Reads the shape of the attention from config.json, or nil when the file does not declare it.
    public static func declaredAttentionShape(_ folder: URL) -> AttentionShape? {
        guard let heads = declaredTextNumber("num_attention_heads", folder),
            let headDimension = declaredTextNumber("head_dim", folder)
                ?? declaredTextNumber("hidden_size", folder).map({ $0 / heads })
        else { return nil }
        return AttentionShape(
            headDimension: headDimension, heads: heads,
            keyHeads: declaredTextNumber("num_key_value_heads", folder) ?? heads)
    }

    /// Reads a positive number of the text model from config.json, which multimodal checkpoints keep in text_config.
    private static func declaredTextNumber(_ key: String, _ folder: URL) -> Int? {
        guard let data = try? Data(contentsOf: folder.appendingPathComponent("config.json")),
            let values = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        let text = values["text_config"] as? [String: Any]
        let number = (text?[key] ?? values[key]) as? NSNumber
        return number.map(\.intValue).flatMap { $0 > 0 ? $0 : nil }
    }

    /// Requests may use the alias, the folder name or its lowercase spelling.
    public func model(named name: String) -> Configuration? {
        models.first { $0.acceptedNames.contains(name) }
    }

    /// Whether `folder` contains a supported tokenizer definition (`tokenizer.json` or `tiktoken.model`).
    public static func hasSupportedTokenizerFiles(in folder: URL) -> Bool {
        let fileManager = FileManager.default
        return fileManager.fileExists(atPath: folder.appendingPathComponent("tokenizer.json").path)
            || fileManager.fileExists(atPath: folder.appendingPathComponent("tiktoken.model").path)
    }

    /// Directory discovery must work without reading model weights into memory.
    public static func isCheckpoint(_ folder: URL) -> Bool {
        guard let files = try? FileManager.default.contentsOfDirectory(atPath: folder.path) else { return false }
        return files.contains("config.json") && hasSupportedTokenizerFiles(in: folder)
            && files.contains { $0.hasSuffix(".safetensors") }
    }

    /// Resolves where a checkpoint's MTP drafter comes from without loading weights.
    public static func resolveDrafterSource(
        for directory: URL, configuredDraftModel: String?, mtpEnabled: Bool
    ) -> DrafterSource {
        guard mtpEnabled else { return .disabled }
        if let configuredDraftModel, !configuredDraftModel.isEmpty {
            return .configured(directory: URL(fileURLWithPath: Configuration.expand(configuredDraftModel)))
        }
        if hasTopLevelMTPWeights(directory) {
            return .embedded(directory: directory)
        }
        if let auxiliary = auxiliaryMTPFile(in: directory) {
            return .auxiliaryFile(directory: directory, relativePath: auxiliary)
        }
        return .none
    }

    /// Whether the checkpoint holds MTP head tensors in its top-level weight files or an auxiliary
    /// file such as `optiq/mtp.safetensors`.
    public static func hasMTPHead(_ directory: URL) -> Bool {
        hasTopLevelMTPWeights(directory) || auxiliaryMTPFile(in: directory) != nil
    }

    /// Whether any top-level `.safetensors` file of `directory` holds tensors of an MTP head.
    private static func hasTopLevelMTPWeights(_ directory: URL) -> Bool {
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "safetensors" }.contains { safetensorsContainsMTPTensors($0) }
    }

    /// Returns the relative path of an auxiliary MTP weight file inside `directory` (for example
    /// `mtp_file` from `config.json` or the model family's auxiliary paths such as `optiq/mtp.safetensors`),
    /// or nil when none is present.
    public static func auxiliaryMTPFile(in directory: URL) -> String? {
        var candidates: [String] = []
        if let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let configured = root["mtp_file"] as? String,
            isSafeRelativePath(configured)
        {
            candidates.append(configured)
        }
        let family = ModelFamilyRegistry.detect(in: directory)
        for fallbackPath in family.auxiliaryMTPFiles where !candidates.contains(fallbackPath) {
            candidates.append(fallbackPath)
        }
        for relativePath in candidates {
            let fileURL = directory.appendingPathComponent(relativePath)
            if FileManager.default.fileExists(atPath: fileURL.path), safetensorsContainsMTPTensors(fileURL) {
                return relativePath
            }
        }
        return nil
    }

    /// Rejects absolute paths or parent-directory traversals for `mtp_file` from `config.json`.
    private static func isSafeRelativePath(_ path: String) -> Bool {
        guard !path.isEmpty, !path.hasPrefix("/") else { return false }
        let components = path.split(separator: "/")
        return !components.isEmpty && !components.contains("..")
    }

    /// Returns whether `folder` holds an embedding checkpoint loadable by `MLXEmbedders` without loading weights.
    public static func isEmbeddingCheckpoint(_ folder: URL) -> Bool {
        let config =
            (try? Data(contentsOf: folder.appendingPathComponent("config.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
        let modelType = (config["model_type"] as? String)?.lowercased() ?? ""
        let pureEmbeddingTypes: Set<String> = [
            "bert", "roberta", "xlm-roberta", "distilbert", "nomic_bert",
            "embedding_gemma2", "embedding_gemma2_text",
        ]
        if pureEmbeddingTypes.contains(modelType) {
            return true
        }
        let manager = FileManager.default
        if manager.fileExists(atPath: folder.appendingPathComponent("modules.json").path)
            || manager.fileExists(atPath: folder.appendingPathComponent("1_Pooling/config.json").path)
        {
            return true
        }
        let architectures = (config["architectures"] as? [String]) ?? []
        let hasCausalArchitecture = architectures.contains {
            $0.contains("ForCausalLM") || $0.contains("ForConditionalGeneration")
        }
        if !hasCausalArchitecture {
            let encoderArchitectures = [
                "BertModel", "RobertaModel", "XLMRobertaModel", "DistilBertModel",
                "NomicBertModel", "Qwen3Model", "EmbeddingGemma",
            ]
            if architectures.contains(where: { arch in encoderArchitectures.contains(where: { arch.contains($0) }) }) {
                return true
            }
        }
        // MLX conversions of Qwen3-Embedding keep the chat architecture name and drop the pooling files.
        return modelType == "qwen3" && tokenizerAppendsToken(folder)
    }

    /// Returns whether the tokenizer ends every input with a special token. Last-token embedding models
    /// need that token, because its state becomes the vector. Chat tokenizers do not add one, because
    /// it would end the text that the model must continue.
    private static func tokenizerAppendsToken(_ folder: URL) -> Bool {
        // Every daemon start checks this, so it must not parse the whole vocabulary.
        let file = folder.appendingPathComponent("tokenizer.json")
        guard let postProcessor = JSONFieldReader.value(of: "post_processor", in: file) as? [String: Any]
        else { return false }
        let steps = (postProcessor["processors"] as? [[String: Any]]) ?? [postProcessor]
        return steps.contains { step in
            guard step["type"] as? String == "TemplateProcessing",
                let template = step["single"] as? [[String: Any]]
            else { return false }
            return template.last?["SpecialToken"] != nil
        }
    }

    /// Inspects a checkpoint's files without loading weights to determine its advertised API capabilities.
    public static func capabilities(for model: Configuration) -> ModelCapabilities {
        let folder = URL(fileURLWithPath: model.model)
        let isEmbedding = isEmbeddingCheckpoint(folder)
        if isEmbedding {
            return ModelCapabilities(
                vision: false, tools: false, reasoning: false, mtp: false, embeddings: true)
        }
        let config =
            (try? Data(contentsOf: folder.appendingPathComponent("config.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
        let family = ModelFamilyRegistry.detect(in: folder)
        let vision = config["vision_config"] is [String: Any] && family.readsImages
        let templateSource = loadChatTemplateSource(folder: folder, configuredPath: model.chatTemplate)
        let tools =
            templateSource.map { $0.contains("tools") || $0.contains("tool_call") } ?? false
        let reasoning = family.hasBuiltinReasoning(templateSource: templateSource)
        let drafterSource = resolveDrafterSource(
            for: folder, configuredDraftModel: model.draftModel, mtpEnabled: model.mtp)
        let mtp: Bool
        switch drafterSource {
        case .configured, .auxiliaryFile, .embedded:
            mtp = true
        case .disabled, .none:
            mtp = false
        }
        let imageSize = vision ? family.imageSizeRule(in: folder).capabilityDescriptor : nil
        return ModelCapabilities(
            vision: vision, tools: tools, reasoning: reasoning, mtp: mtp, embeddings: false,
            fillInMiddle: family.fillInMiddle?.areNamed(in: folder) ?? false, imageSize: imageSize)
    }

    /// Reads the raw chat template string for capability inspection without evaluating Jinja.
    private static func loadChatTemplateSource(folder: URL, configuredPath: String?) -> String? {
        if let configuredPath, !configuredPath.isEmpty,
            let source = try? String(contentsOfFile: configuredPath, encoding: .utf8)
        {
            return source
        }
        let templateFile = folder.appendingPathComponent("chat_template.jinja")
        if let source = try? String(contentsOf: templateFile, encoding: .utf8) {
            return source
        }
        let tokenizerConfigFile = folder.appendingPathComponent("tokenizer_config.json")
        if let data = try? Data(contentsOf: tokenizerConfigFile),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let source = root["chat_template"] as? String
        {
            return source
        }
        return nil
    }

    /// Checks whether a single `.safetensors` file header lists MTP head tensors.
    private static func safetensorsContainsMTPTensors(_ file: URL) -> Bool {
        safetensorsHeader(file).keys.contains { name in
            ["mtp.", "model.mtp.", "language_model.mtp."].contains { name.hasPrefix($0) }
        }
    }

    /// The header of a `.safetensors` file, keyed by tensor name, or empty when the file is not valid.
    /// Only the header is read: 8 bytes of length, then a JSON object.
    private static func safetensorsHeader(_ file: URL) -> [String: Any] {
        guard let handle = try? FileHandle(forReadingFrom: file) else { return [:] }
        defer { try? handle.close() }
        guard let size = try? handle.read(upToCount: 8), size.count == 8 else { return [:] }
        let length = size.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
        guard length < 512 * 1024 * 1024, let header = try? handle.read(upToCount: Int(length)) else { return [:] }
        return (try? JSONSerialization.jsonObject(with: header) as? [String: Any]) ?? [:]
    }

    /// The size of the weights that the loader reads from `directory`, without the tensors whose name contains one of `excludedNames`.
    public static func weightBytes(in directory: URL, excluding excludedNames: [String] = []) -> Int {
        weightFiles(in: directory).reduce(0) { total, file in
            safetensorsHeader(file).reduce(total) { sum, tensor in
                guard !excludedNames.contains(where: { tensor.key.contains($0) }),
                    let offsets = (tensor.value as? [String: Any])?["data_offsets"] as? [Int], offsets.count == 2,
                    offsets[0] >= 0, offsets[1] >= offsets[0]
                else { return sum }
                // A damaged header can hold any numbers. The loader reports it later.
                let (bytes, overflow) = sum.addingReportingOverflow(offsets[1] - offsets[0])
                return overflow ? Int.max : bytes
            }
        }
    }

    /// The weight files that `model.safetensors.index.json` names when all of them exist, otherwise every top-level `.safetensors` file, as the loader chooses them.
    private static func weightFiles(in directory: URL) -> [URL] {
        if let data = try? Data(contentsOf: directory.appendingPathComponent("model.safetensors.index.json")),
            let index = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let names = (index["weight_map"] as? [String: String]).map({ Set($0.values) }), !names.isEmpty
        {
            let files = names.sorted().map { directory.appendingPathComponent($0) }
            if files.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) { return files }
        }
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "safetensors" }
    }
}

/// Advertised capabilities of one checkpoint, computed without loading weights.
public struct ModelCapabilities: Equatable, Sendable {
    public let vision: Bool
    public let tools: Bool
    public let reasoning: Bool
    public let mtp: Bool
    public let embeddings: Bool
    /// Whether the model can write the text between two pieces of a file.
    public let fillInMiddle: Bool
    public let imageSize: ImageSizeDescriptor?

    /// Creates a capability summary for a checkpoint.
    public init(
        vision: Bool, tools: Bool, reasoning: Bool, mtp: Bool, embeddings: Bool,
        fillInMiddle: Bool = false, imageSize: ImageSizeDescriptor? = nil
    ) {
        self.vision = vision
        self.tools = tools
        self.reasoning = reasoning
        self.mtp = mtp
        self.embeddings = embeddings
        self.fillInMiddle = fillInMiddle
        self.imageSize = imageSize
    }
}

/// Where the engine gets the MTP drafter for a checkpoint, or why none is used.
public enum DrafterSource: Equatable, Sendable {
    /// `drafting` leaves out `mtp`.
    case disabled
    /// A separate drafter checkpoint folder set through `draft_model`.
    case configured(directory: URL)
    /// An auxiliary weight file inside the checkpoint, such as `optiq/mtp.safetensors`.
    case auxiliaryFile(directory: URL, relativePath: String)
    /// MTP tensors embedded in the checkpoint's top-level `.safetensors` files.
    case embedded(directory: URL)
    /// No drafter was configured or found in the checkpoint.
    case none
}
