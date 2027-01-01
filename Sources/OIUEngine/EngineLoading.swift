import CMLXConfiguration
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import OIUConfig
import OIUPrompt
import OIUProtocol
import Tokenizers

/// Loads the tokenizer with swift-transformers (or derives it from `tiktoken.model`) and adapts it to mlx-swift-lm.
struct TransformersTokenizerLoader: TokenizerLoader {
    var prepared: (any MLXLMCommon.Tokenizer)? = nil
    var cacheDirectory: URL? = nil

    /// Reuse the tokenizer that validated the first request before the weights were loaded.
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        if let prepared { return prepared }
        return TokenizerBridge(
            upstream: try await TiktokenTokenizer.load(from: directory, cacheDirectory: cacheDirectory))
    }
}

/// The daemon only loads checkpoints from local folders, so nothing may ever be downloaded.
struct LocalFilesOnly: Downloader {
    func download(
        id: String, revision: String?, matching patterns: [String], useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        throw ConfigurationError(message: "oiu loads models from local folders only, not \(id)")
    }
}

/// The same adapter the MLXHuggingFace macro generates, written out so the
/// daemon does not need the macro target or the Hugging Face downloader.
struct TokenizerBridge: MLXLMCommon.Tokenizer, PromptTokenizer {
    let upstream: any Tokenizers.Tokenizer

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }
    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try upstream.applyChatTemplate(messages: messages, tools: tools, additionalContext: additionalContext)
    }
}

/// Sampling values from the checkpoint's generation_config.json. Qwen models
/// repeat themselves with plain greedy decoding, so a request without its own
/// values gets the ones the model authors chose. A temperature from the settings
/// wins over the file, in single-model and directory mode alike.
struct SamplingDefaults: Sendable {
    var temperature: Float = 0.7
    var topP: Float = 1.0
    var topK = 0
    var minP: Float = 0
    var repetitionPenalty: Float?
    var presencePenalty: Float?
    var frequencyPenalty: Float?

    /// The request's own value comes first. This holds what applies when it sends none.
    init(modelDirectory: URL, temperature configured: Double? = nil) {
        defer { temperature = configured.map(Float.init) ?? temperature }
        guard let values = Self.generationConfig(modelDirectory) else { return }
        func float(_ key: String) -> Float? { (values[key] as? NSNumber)?.floatValue }
        temperature = float("temperature") ?? temperature
        topP = float("top_p") ?? topP
        topK = (values["top_k"] as? NSNumber)?.intValue ?? topK
        minP = float("min_p") ?? minP
        repetitionPenalty = float("repetition_penalty").flatMap { $0 == 1 ? nil : $0 }
        presencePenalty = float("presence_penalty").flatMap { $0 == 0 ? nil : $0 }
        frequencyPenalty = float("frequency_penalty").flatMap { $0 == 0 ? nil : $0 }
    }

    /// The request's value wins, including zero, which asks for greedy decoding.
    func temperature(for request: ChatRequest) -> Float {
        request.temperature.map(Float.init) ?? temperature
    }

    /// Combines request-level sampling overrides with checkpoint defaults into `GenerateParameters`.
    func parameters(
        for request: ChatRequest, maxTokens: Int, prefillStepSize: Int, kvBits: Int? = nil
    ) -> GenerateParameters {
        let resolvedRepetition: Float?
        if let value = request.repetitionPenalty {
            resolvedRepetition = value == 1 ? nil : Float(value)
        } else {
            resolvedRepetition = repetitionPenalty
        }
        let resolvedPresence: Float?
        if let value = request.presencePenalty {
            resolvedPresence = value == 0 ? nil : Float(value)
        } else {
            resolvedPresence = presencePenalty
        }
        let resolvedFrequency: Float?
        if let value = request.frequencyPenalty {
            resolvedFrequency = value == 0 ? nil : Float(value)
        } else {
            resolvedFrequency = frequencyPenalty
        }
        return GenerateParameters(
            maxTokens: maxTokens,
            kvBits: kvBits,
            kvGroupSize: 64,
            quantizedKVStart: 0,
            temperature: temperature(for: request),
            topP: request.topP.map(Float.init) ?? topP,
            topK: request.topK ?? topK,
            minP: request.minP.map(Float.init) ?? minP,
            logProbabilities: request.logprobs ? (request.topLogprobs ?? 0) : nil,
            repetitionPenalty: resolvedRepetition,
            presencePenalty: resolvedPresence,
            frequencyPenalty: resolvedFrequency,
            prefill: PrefillParameters(stepSize: prefillStepSize),
            seed: request.seed)
    }

    /// Lets `oiu settings` name the file as the source without loading the model.
    static func declaredTemperature(modelDirectory: URL) -> Double? {
        (generationConfig(modelDirectory)?["temperature"] as? NSNumber)?.doubleValue
    }

    /// A missing or broken file leaves the built-in defaults in place.
    static func generationConfig(_ modelDirectory: URL) -> [String: Any]? {
        guard let data = try? Data(contentsOf: modelDirectory.appending(path: "generation_config.json")) else {
            return nil
        }
        return try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    }
}

/// Adapts any `MLXLMCommon.Tokenizer` to `PromptTokenizer` for `PromptRenderer`.
struct MLXPromptTokenizer: PromptTokenizer {
    let base: any MLXLMCommon.Tokenizer

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? { base.convertTokenToId(token) }
    var bosToken: String? { base.bosToken }
    var eosToken: String? { base.eosToken }
    var unknownToken: String? { base.unknownToken }
}

/// Model loading, drafter discovery, embedding storage policy, and disk cache setup.
extension Engine {
    /// Loads a model, optional MTP drafter, disk cache, and runs warm-up through `MLXProcessSettings`
    /// and `EngineActor` so every MLX allocation and process-wide limit has one owner.
    public static func load(
        _ configuration: Configuration, renderer prepared: PromptRenderer? = nil,
        settings: MLXProcessSettings = .shared, keepsFewestExperts: Bool = false
    ) async throws -> Engine {
        let directory = URL(fileURLWithPath: configuration.model)
        let started: ContinuousClock.Instant = .now
        // A calibration stores the settings as the user wrote them, so it is compared with those.
        Calibration.checkRecord(for: configuration)
        let residentTokenLimit = Calibration.residentTokenLimit(for: configuration)
        var configuration = configuration
        configuration.expertMemory = expertMemory(for: configuration)
        await settings.applyWiring(enabled: configuration.wireMemory)
        let cacheDirectory = URL(fileURLWithPath: configuration.cacheDirectory)
        let preparedMLXTokenizer: (any MLXLMCommon.Tokenizer)? =
            if let upstream = (prepared?.tokenizer as? UpstreamPromptTokenizer)?.upstream {
                TokenizerBridge(upstream: upstream)
            } else {
                prepared?.tokenizer as? any MLXLMCommon.Tokenizer
            }
        let container = try await withMLXErrorMapping { _ in
            try await loadModelContainer(
                from: LocalFilesOnly(),
                using: TransformersTokenizerLoader(prepared: preparedMLXTokenizer, cacheDirectory: cacheDirectory),
                configuration: Engine.modelConfiguration(
                    directory: directory, embeddingStorage: configuration.embeddingStorage,
                    expertMemoryBytes: configuration.expertMemory == .all ? nil : 0))
        }
        let streamedExperts = await Engine.prepareExpertStreaming(
            container, requested: configuration.expertMemory != .all)
        let weightsLoaded: ContinuousClock.Instant = .now
        let backedTableBytes = try await container.memory().backed
        await settings.applyBackedTablesLimit(backedTableBytes: backedTableBytes)
        let tokenizer = await container.tokenizer
        let promptTokenizer: any PromptTokenizer =
            (tokenizer as? any PromptTokenizer) ?? MLXPromptTokenizer(base: tokenizer)
        let renderer =
            try prepared
            ?? PromptRenderer(
                modelDirectory: directory, tokenizer: promptTokenizer, chatTemplate: configuration.chatTemplate,
                modelName: configuration.resolvedModelID, settingsName: configuration.settingsName,
                cacheDirectory: cacheDirectory)
        log("model family: \(renderer.family.identifier)", category: .engine)
        let int8Prefill = resolveInt8Prefill(requested: configuration.prefillBits == 8, family: renderer.family)
        applyPromptKernels(
            configuration.promptKernels, isDefault: (configuration.sources["prompt_kernels"] ?? "default") == "default",
            int8Prefill: int8Prefill.contains(.experts))
        // Set on every load, because another model may have turned it on in this process.
        oiu_set_mlx_int8_products(int8Prefill.contains(.dense))
        let effectiveKVBits = resolveKVBits(requested: configuration.kvBits, family: renderer.family)
        #if !OIU_REQUIRED_PATCHES_ONLY
            if effectiveKVBits == 8, let shape = ModelCatalog.declaredAttentionShape(directory),
                !hasFastEightBitDecode(family: renderer.family, shape: shape)
            {
                log(
                    "no fast kernel reads the 8-bit KV cache of this model while it writes; long conversations write faster with kv_bits = 16",
                    category: .engine)
            }
        #endif
        let drafterContainer =
            configuration.mtp
            ? await loadDrafterContainer(
                directory: directory, draftModel: configuration.draftModel, container: container,
                tokenizer: tokenizer, cacheDirectory: cacheDirectory,
                streamsExperts: streamedExperts != nil && configuration.mtpExpertStreaming)
            : nil
        let headBytesPerSlot = await Engine.prepareHeadExpertStreaming(
            of: drafterContainer, configuration: configuration, modelStreams: streamedExperts != nil)
        let drafterLoaded: ContinuousClock.Instant = .now
        let hasDrafter = drafterContainer != nil
        let stepMemory = renderer.family.promptStepMemory
        let expertPlan = streamedExperts.map { experts in
            ExpertPlan(
                memory: configuration.expertMemory, expertsPerLayer: experts.perLayer, fewest: experts.fewest,
                // The head gets as many experts as a layer of the model, so it counts as one layer more.
                bytesPerSlot: experts.bytesPerSlot + (headBytesPerSlot ?? 0), isFixed: keepsFewestExperts,
                promptBytes: min(configuration.contextWindow, ExpertPlan.promptTokens)
                    * (stepMemory?.cacheBytesPerToken ?? 0),
                stepTokens: configuration.prefillStepSize,
                longestStepTokens: Engine.largestPrefillStepSize(for: configuration),
                bytesPerStepToken: stepMemory?.bytesPerStepToken ?? 0)
        }
        let runtime = try await EngineActor.build(
            container: container,
            drafterContainer: drafterContainer,
            configuration: configuration,
            modelDirectory: directory,
            cacheBudget: configuration.memoryCache.bytes,
            backedTableBytes: backedTableBytes,
            residentTokenLimit: residentTokenLimit,
            hasDrafter: hasDrafter,
            effectiveKVBits: effectiveKVBits,
            int8Prefill: int8Prefill,
            experts: expertPlan,
            family: renderer.family,
            settings: settings)
        let hasDiskCache = await runtime.hasDiskCache
        let engine = Engine(
            runtime: runtime,
            renderer: renderer,
            sampling: SamplingDefaults(modelDirectory: directory, temperature: configuration.temperature),
            prefillStepSize: configuration.prefillStepSize,
            backedTableBytes: backedTableBytes,
            hasDiskCache: hasDiskCache,
            hasDrafter: hasDrafter,
            kvBits: effectiveKVBits,
            keepWarm: configuration.keepWarm.duration,
            keepWarmOnBattery: configuration.keepWarmOnBattery)
        // The model is in memory with as few experts as possible, so the free memory shows how many fit.
        await runtime.growExperts(isLoading: true)
        // Warm-up runs the widest step inside `EngineActor`, measuring step peak and capping
        // MLX's buffer pool in one place through `EngineMemoryGovernor`.
        let warmUpStarted: ContinuousClock.Instant = .now
        try await runtime.warmUpAndConfigureMemory()
        log(
            String(
                format: "model load steps: weights %.1f s, draft head %.1f s, warm-up %.1f s",
                started.duration(to: weightsLoaded).secondsDouble,
                weightsLoaded.duration(to: drafterLoaded).secondsDouble,
                warmUpStarted.duration(to: .now).secondsDouble),
            category: .engine)
        engine.publish(await runtime.initialFacts())
        engine.lastActive.withLockedValue { $0 = .now }
        engine.startKeepingWarm()
        engine.scheduleExpertGrowth()
        return engine
    }

    /// Runs a model loading step or an embedding request under a scoped MLX error handler so any GPU memory error recorded by MLX takes precedence over secondary validation errors caused by reading zeroed arrays.
    ///
    /// - Parameter promptTokens: the size of the request, for its error message, or nil while a model loads.
    static func withMLXErrorMapping<Result>(
        promptTokens: Int? = nil, _ operation: (MLXFailure) async throws -> Result
    ) async throws -> Result {
        let failure = MLXFailure()
        let record: @Sendable (String) -> Void = { failure.record($0) }
        let result: Result
        do {
            result = try await withErrorHandler(record) {
                try await operation(failure)
            }
        } catch let mlxError as MLXError {
            // Prefer an earlier MLX failure if one happened before the inner scoped error.
            try failure.check(promptTokens: promptTokens)
            if case .caught(let message) = mlxError {
                throw MLXFailure.apiError(message, promptTokens: promptTokens)
            }
            throw mlxError
        } catch {
            // An earlier MLX failure leaves downstream arrays zeroed, which can trigger misleading config errors.
            try failure.check(promptTokens: promptTokens)
            throw error
        }
        try failure.check(promptTokens: promptTokens)
        return result
    }

    /// Resolves where a checkpoint's MTP drafter comes from without loading weights.
    static func resolveDrafterSource(
        for directory: URL, configuredDraftModel: String?, mtpEnabled: Bool
    ) -> DrafterSource {
        ModelCatalog.resolveDrafterSource(
            for: directory, configuredDraftModel: configuredDraftModel, mtpEnabled: mtpEnabled)
    }

    /// Loads and validates a compatible `MTPDrafterContainer` so `EngineActor` can extract its
    /// non-Sendable drafter model inside the MLX serial executor without any `@unchecked Sendable` wrapper.
    ///
    /// With `streamsExperts`, the drafter loads with the fewest experts that a token can use, as the model does. The load grows both together afterwards.
    static func loadDrafterContainer(
        directory: URL, draftModel: String? = nil, container: ModelContainer,
        tokenizer: (any MLXLMCommon.Tokenizer)? = nil, cacheDirectory: URL? = nil, streamsExperts: Bool = false
    ) async -> MTPDrafterContainer? {
        let source = resolveDrafterSource(for: directory, configuredDraftModel: draftModel, mtpEnabled: true)
        let sourceDirectory: URL
        let sourceDescription: String?
        switch source {
        case .configured(let configuredDirectory):
            sourceDirectory = configuredDirectory
            sourceDescription = configuredDirectory.path
        case .auxiliaryFile(let modelDirectory, let relativePath):
            sourceDirectory = modelDirectory
            sourceDescription = relativePath
        case .embedded(let modelDirectory):
            sourceDirectory = modelDirectory
            sourceDescription = nil
        case .disabled, .none:
            return nil
        }
        do {
            let isVLM = await container.perform { $0.model is any VLMModel }
            let primaryFactory = isVLM ? MTPDrafterModelFactory.visionLanguage : MTPDrafterModelFactory.shared
            var drafterConfiguration = ModelConfiguration(directory: sourceDirectory)
            #if !OIU_REQUIRED_PATCHES_ONLY
                if streamsExperts { drafterConfiguration.expertMemoryBytes = 0 }
            #endif
            let drafterContainer: MTPDrafterContainer
            do {
                drafterContainer = try await primaryFactory.loadContainer(
                    from: LocalFilesOnly(),
                    using: TransformersTokenizerLoader(prepared: tokenizer, cacheDirectory: cacheDirectory),
                    configuration: drafterConfiguration)
            } catch {
                guard isVLM else { throw error }
                drafterContainer = try await MTPDrafterModelFactory.shared.loadContainer(
                    from: LocalFilesOnly(),
                    using: TransformersTokenizerLoader(prepared: tokenizer, cacheDirectory: cacheDirectory),
                    configuration: drafterConfiguration)
            }
            let summary = try await drafterContainer.perform { drafterContext -> (valid: Bool, bytes: Int) in
                guard let resumable = drafterContext.model as? any ResumableMTPDrafterModel else {
                    return (false, 0)
                }
                var bytes = resumable.parameters().flattened().reduce(0) { $0 + $1.1.nbytes }
                #if !OIU_REQUIRED_PATCHES_ONLY
                    // The log line about the experts in memory counts these, and their number changes.
                    bytes -= expertStreaming(of: resumable)?.slotBytes ?? 0
                #endif
                let validateBox = NonSendableClosureBox { (targetContext: ModelContext) throws in
                    try resumable.validateCompatibility(with: targetContext.model)
                }
                try await container.perform { targetContext in
                    try validateBox.run(targetContext)
                }
                return (true, bytes)
            }
            guard summary.valid else {
                log("the MTP head of this checkpoint cannot continue across requests, so it is not used")
                return nil
            }
            let origin = sourceDescription.map { " from " + $0 } ?? ""
            log(String(format: "MTP head loaded%@, %.2f GB", origin, Double(summary.bytes) / 1e9))
            return drafterContainer
        } catch {
            if let sourceDescription {
                log("the MTP drafter from \(sourceDescription) is not used: \(error)")
            } else {
                log("the MTP head of this checkpoint is not used: \(error)")
            }
            return nil
        }
    }

    /// Whether the checkpoint holds MTP head tensors in its top-level weight files or an auxiliary
    /// file such as `optiq/mtp.safetensors`.
    static func hasMTPHead(_ directory: URL) -> Bool {
        ModelCatalog.hasMTPHead(directory)
    }

    /// Returns the relative path of an auxiliary MTP weight file inside `directory` (for example
    /// `mtp_file` from `config.json` or `optiq/mtp.safetensors`), or nil when none is present.
    static func auxiliaryMTPFile(in directory: URL) -> String? {
        ModelCatalog.auxiliaryMTPFile(in: directory)
    }

    /// Decides whether lookup-only tables (such as Qwen4's 12.8 GB n-gram table) stay in the checkpoint file
    /// or load into memory, honoring an explicit `embedding_storage` override or falling back to 75% of the GPU working set.
    static func embeddingStorage(
        for directory: URL, mode: EmbeddingStorageMode = .auto,
        workingSetBytes: Int? = GPU.maxRecommendedWorkingSetBytes()
    ) -> EmbeddingStoragePolicy {
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        let bytes = files.filter { $0.pathExtension == "safetensors" }.reduce(0) { total, file in
            let target = file.resolvingSymlinksInPath()
            return total + ((try? target.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        let policy: EmbeddingStoragePolicy
        switch mode {
        case .file:
            policy = .backed
        case .memory:
            policy = .resident
        case .auto:
            policy = workingSetBytes.map { bytes > $0 / 4 * 3 } == true ? .backed : .resident
        }
        let note = mode == .auto ? "" : " (\(mode.rawValue))"
        log(
            String(
                format: "weights %.1f GB, GPU working set %.1f GB, lookup tables %@%@", Double(bytes) / 1e9,
                Double(workingSetBytes ?? 0) / 1e9,
                policy == .backed ? "stay in the checkpoint file" : "load into memory", note))
        return policy
    }

    /// The memory for the routed experts: `expert_memory`, or `auto` when that setting asks for all experts and the weights are larger than the GPU working set.
    ///
    /// Loading such a model whole can use up the memory of the Mac.
    static func expertMemory(
        for configuration: Configuration, workingSetBytes: Int? = GPU.maxRecommendedWorkingSetBytes()
    ) -> ExpertMemory {
        #if OIU_REQUIRED_PATCHES_ONLY
            return configuration.expertMemory
        #else
            let directory = URL(fileURLWithPath: configuration.model)
            let family = ModelFamilyRegistry.detect(in: directory)
            guard configuration.expertMemory == .all, family.streamsExperts, let workingSetBytes else {
                return configuration.expertMemory
            }
            let bytes = configuration.weightBytesInMemory(family: family)
            guard bytes > workingSetBytes else { return .all }
            log(
                String(
                    format:
                        "the weights take %.1f GB and the GPU working set is %.1f GB, so some experts stay on the SSD, as with expert_memory = \"auto\"",
                    Double(bytes) / 1e9, Double(workingSetBytes) / 1e9), category: .engine)
            return .automatic
        #endif
    }

    /// What mlx-swift-lm needs to load `directory`: where its lookup tables stay, and how much memory its
    /// routed experts may take (`expertMemoryBytes`, nil when they never leave memory).
    ///
    /// Some models do not say themselves that they reason, such as DeepSeek-R1, and mlx-swift-lm knows them by their name. It takes the last two parts of the path as the name, which are `snapshots/COMMIT` for an entry of the Hugging Face cache. So the lookup happens here, with the name of the entry.
    static func modelConfiguration(
        directory: URL, embeddingStorage mode: EmbeddingStorageMode = .auto, expertMemoryBytes: Int? = nil
    ) -> ModelConfiguration {
        var configuration = ModelConfiguration(
            directory: directory, embeddingStorage: embeddingStorage(for: directory, mode: mode))
        let name = CheckpointName(path: directory.path).fullName
        let values = (try? Data(contentsOf: directory.appendingPathComponent("config.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0, options: .json5Allowed) as? [String: Any] }
        let type = values?["model_type"] as? String ?? ""
        configuration.toolCallFormat = ChatConventionsRegistry.shared.toolCallFormat(modelId: name, modelType: type)
        configuration.reasoningConfig = ChatConventionsRegistry.shared.reasoningConfig(modelId: name, modelType: type)
        if let expertMemoryBytes {
            #if OIU_REQUIRED_PATCHES_ONLY
                log(
                    "expert_memory needs the speed patches; this build keeps all experts in memory",
                    category: .engine)
            #else
                configuration.expertMemoryBytes = expertMemoryBytes
            #endif
        }
        return configuration
    }

    /// The longest prompt step for a model whose experts can leave memory. A step that the user chose always wins.
    static func largestPrefillStepSize(for configuration: Configuration) -> Int {
        (configuration.sources["prefill_step_size"] ?? "default") == "default"
            ? max(configuration.prefillStepSize, Configuration.largestStreamingPrefillStepSize)
            : configuration.prefillStepSize
    }

    /// Keeps a failed read of an expert outside a request from ending the process. A request sets its own handler, so that it fails with an error answer.
    ///
    /// Returns the experts per layer, the fewest that a layer can run with, and the size of one in every layer, or nil when the experts of this model never leave memory.
    @discardableResult
    static func prepareExpertStreaming(
        _ container: ModelContainer, requested: Bool
    ) async -> (perLayer: Int, fewest: Int, bytesPerSlot: Int)? {
        #if OIU_REQUIRED_PATCHES_ONLY
            return nil
        #else
            guard requested else { return nil }
            return await container.perform { context in
                guard let streaming = expertStreaming(of: context.model) else {
                    log("expert_memory is not used: all experts of this model are in memory", category: .engine)
                    return nil
                }
                streaming.onReadFailure = { log($0, category: .engine) }
                return (streaming.expertsPerLayer, streaming.fewestSlotsPerLayer, streaming.bytesPerSlot)
            }
        #endif
    }

    /// Prepares the streamed experts of the head as `prepareExpertStreaming` does for the model, and logs when `mtp_expert_streaming` was set but has no effect.
    ///
    /// Returns the size of one expert of the head, or nil when its experts never leave memory.
    static func prepareHeadExpertStreaming(
        of container: MTPDrafterContainer?, configuration: Configuration, modelStreams: Bool
    ) async -> Int? {
        #if OIU_REQUIRED_PATCHES_ONLY
            let head: (canStream: Bool, bytesPerSlot: Int)? = container.map { _ in (false, 0) }
        #else
            let head = await container?.perform { context -> (canStream: Bool, bytesPerSlot: Int) in
                let streaming = expertStreaming(of: context.model)
                streaming?.onReadFailure = { log($0, category: .engine) }
                return (canStreamExperts(of: context.model), streaming?.bytesPerSlot ?? 0)
            }
        #endif
        let isSet = (configuration.sources["mtp_expert_streaming"] ?? "default") != "default"
        if isSet,
            let reason = reasonHeadStreamingIsUnused(
                modelStreams: modelStreams, headCanStream: head?.canStream)
        {
            log("mtp_expert_streaming has no effect: \(reason)", category: .engine)
        }
        return head.flatMap { $0.bytesPerSlot > 0 ? $0.bytesPerSlot : nil }
    }

    /// Why `mtp_expert_streaming` changes nothing, or nil when it does. `headCanStream` is nil without a head.
    static func reasonHeadStreamingIsUnused(modelStreams: Bool, headCanStream: Bool?) -> String? {
        if !modelStreams { return "all experts of the model are in memory" }
        guard let headCanStream else { return "no MTP head is in use" }
        return headCanStream ? nil : "the draft model has no experts that can leave memory"
    }

    /// Configures the Qwen4 prompt-step Metal kernel switches from `names` and logs the active set.
    /// For the default list, only the kernels that are faster than MLX on this GPU run; a list the
    /// user sets runs as given, so a kernel can still be measured where it is not the default.
    /// `int8Prefill` adds the 8-bit expert kernel, which runs inside the `experts` kernel's path.
    static func applyPromptKernels(_ names: [String], isDefault: Bool = false, int8Prefill: Bool = false) {
        #if OIU_REQUIRED_PATCHES_ONLY
            log("prompt kernels: disabled (required-patches-only build)", category: .engine)
        #else
            var mask: Qwen4PromptKernels = []
            for name in names {
                switch name {
                case "hyper_connections": mask.insert(.hyperConnections)
                case "experts": mask.insert(.experts)
                case "attention": mask.insert(.attention)
                case "gated_delta_net": mask.insert(.gatedDeltaNet)
                case "expert_tiles": mask.insert(.expertTiles)
                default: break
                }
            }
            if isDefault { mask.formIntersection(.recommended) }
            if int8Prefill { mask.insert(.int8Experts) }
            Qwen4PromptKernels.enabled = mask
            let label = mask.names.isEmpty ? "none" : mask.names.joined(separator: ",")
            log("prompt kernels: \(label)", category: .engine)
        #endif
    }

    /// The products that run with 8-bit prompt activations for `family`: the user asked for them, the
    /// family names a path (`ModelFamily.int8PrefillPaths`), and the GPU has the integer path of tensor
    /// units (M5 and newer). Otherwise empty: the prompt stays 16-bit, with a log line that says why.
    static func resolveInt8Prefill(requested: Bool, family: any ModelFamily) -> Set<Int8PrefillPath> {
        guard requested else { return [] }
        #if OIU_REQUIRED_PATCHES_ONLY
            log("prefill_bits = 8 needs the speed patches; this build has only the required ones", category: .engine)
            return []
        #else
            let paths = family.int8PrefillPaths
            guard !paths.isEmpty else {
                log(
                    "prefill_bits = 8 is not measured for the \(family.displayName) family yet; using 16-bit prefill",
                    category: .engine)
                return []
            }
            guard TensorUnits.isAvailable else {
                log("prefill_bits = 8 needs an M5 or newer GPU; using 16-bit prefill", category: .engine)
                return []
            }
            log("INT8 prefill: on (\(paths.map(\.summary).sorted().joined(separator: ", ")))", category: .engine)
            return paths
        #endif
    }

    /// Resolves the effective KV cache bit width for `family`, or nil for 16 bits. Without a number, `Configuration.automaticKVBits` chooses. A family whose attention reads 8-bit rows
    /// only in the kernels of the speed patches keeps 16 bits in a build without them.
    static func resolveKVBits(requested: Int?, family: any ModelFamily) -> Int? {
        guard (requested ?? Configuration.automaticKVBits(for: family)) == 8 else { return nil }
        #if OIU_REQUIRED_PATCHES_ONLY
            if family.eightBitCacheNeedsSpeedPatches {
                log(
                    "kv_bits = 8 on \(family.displayName) needs the speed patches; using a 16-bit KV cache",
                    category: .engine)
                return nil
            }
        #endif
        log("KV cache quantization: 8-bit affine (group_size=64)", category: .engine)
        return 8
    }

    #if !OIU_REQUIRED_PATCHES_ONLY
        /// Whether a step of one token over a long 8-bit cache has a fast kernel. Without one, each step writes a score for every cached token, which gets slow in a long conversation. A family that needs the speed patches for its 8-bit cache has kernels of its own.
        static func hasFastEightBitDecode(
            family: any ModelFamily, shape: ModelCatalog.AttentionShape, hasTensorUnits: Bool = TensorUnits.isAvailable
        ) -> Bool {
            family.eightBitCacheNeedsSpeedPatches
                || family.usesFastEightBitAttention
                    && hasQuantizedCacheDecodeKernel(
                        headDim: shape.headDimension, heads: shape.heads, keyHeads: shape.keyHeads, rows: 1,
                        hasTensorUnits: hasTensorUnits)
        }
    #endif

    /// Allocates target KV cache layers for `model`, replacing plain `KVCacheSimple` layers with
    /// `QuantizedKVCache` from token zero when `kvBits` is configured so caches never change type
    /// mid-conversation and remain compatible with segmented SSD storage. A cache that must stay 16-bit
    /// next to such a layer, such as Qwen4's indexer keys, says so itself (`FullPrecisionKVCache`).
    static func newTargetCache(
        for model: any LanguageModel, parameters: GenerateParameters?, kvBits: Int?
    ) throws -> [any KVCache] {
        var layers = try model.newCache(parameters: parameters)
        guard let kvBits else { return layers }
        let groupSize = parameters?.kvGroupSize ?? 64
        for index in layers.indices where type(of: layers[index]) == KVCacheSimple.self {
            layers[index] = QuantizedKVCache(groupSize: groupSize, bits: kvBits)
        }
        #if !OIU_REQUIRED_PATCHES_ONLY
            quantizeListedKeyValueCaches(layers, groupSize: groupSize)
        #endif
        return layers
    }

    /// The disk cache for the model that `fingerprint` names, or nil when it is off or cannot store this
    /// model's cache layers.
    static func openDiskCache(
        _ configuration: Configuration, fingerprint: String?, container: ModelContainer, effectiveKVBits: Int? = nil
    ) async throws -> DiskCache? {
        guard configuration.diskCache != .zero else { return nil }
        let supported = try await container.perform { context in
            let layers = try Engine.newTargetCache(for: context.model, parameters: nil, kvBits: effectiveKVBits)
            return DiskCache.supports(layers, snapshotLayers: PromptCache.Entry(layers: layers).snapshotLayers)
        }
        guard supported else {
            log("the disk cache cannot store the cache layers of this model, so it is off")
            return nil
        }
        guard let fingerprint else {
            throw ConfigurationError(message: "the files of the model could not be read when it was loaded")
        }
        return try DiskCache(
            cacheDirectory: configuration.cacheDirectory, fingerprint: fingerprint, limit: configuration.diskCache.bytes
        )
    }

    /// The name of the disk cache folder for the model files as they are now, with everything else that decides what a saved prompt holds.
    static func diskCacheFingerprint(
        for configuration: Configuration, modelDirectory: URL, hasLoadedDrafter: Bool, effectiveKVBits: Int?,
        int8Prefill: Set<Int8PrefillPath>
    ) throws -> String {
        let drafterSource =
            hasLoadedDrafter
            ? resolveDrafterSource(
                for: modelDirectory, configuredDraftModel: configuration.draftModel, mtpEnabled: configuration.mtp)
            : .none
        let drafterDirectory: URL?
        let drafterAuxiliaryFile: String?
        var usesEmbeddedHead = false
        switch drafterSource {
        case .configured(let directory):
            drafterDirectory = directory
            drafterAuxiliaryFile = nil
        case .auxiliaryFile(_, let relativePath):
            drafterDirectory = nil
            drafterAuxiliaryFile = relativePath
        case .embedded:
            drafterDirectory = nil
            drafterAuxiliaryFile = nil
            usesEmbeddedHead = true
        case .disabled, .none:
            drafterDirectory = nil
            drafterAuxiliaryFile = nil
        }
        let chatTemplateFile = configuration.chatTemplate.flatMap {
            $0.isEmpty ? nil : URL(fileURLWithPath: Configuration.expand($0))
        }
        return try DiskCache.fingerprint(
            modelDirectory: modelDirectory, drafterDirectory: drafterDirectory,
            drafterAuxiliaryFile: drafterAuxiliaryFile, usesEmbeddedHead: usesEmbeddedHead,
            chatTemplateFile: chatTemplateFile, kvBits: effectiveKVBits, int8Prefill: int8Prefill)
    }
}
