import Foundation
import OIUProtocol

/// Scan once so discovery and request routing agree until the next scan.
public struct ModelCatalog: Sendable {
    public let models: [Configuration]
    /// The checkpoints in the directory that oiu does not serve, each with its reason.
    public let skipped: [DiscoveredModel]
    /// The names that fit more than one model, with the full names that a request can use instead.
    public let ambiguousNames: [String: [String]]
    /// The `[models."NAME"]` tables that apply to no model, each with the reason. The user did not cause this when the folder is a cache that other programs share, so it does not stop the daemon.
    public let unappliedTables: [String: String]
    /// The state of the folder just before the scan, or nil when the settings name the path of one model.
    public let directoryState: ModelsDirectoryState?
    /// Why the catalog has no models, or nil when it has some. Only a scan of a running daemon gives an empty catalog.
    public let emptyReason: String?
    /// The capabilities of each model by the path of its checkpoint.
    private let modelCapabilities: [String: ModelCapabilities]

    /// Finds the models, applies their settings and decides which names lead to them.
    ///
    /// A running daemon passes its `previous` catalog when it scans again. The new one then keeps to the versions in use as `ModelDiscovery` describes, and it is empty when no model is left. A folder that cannot be read is an error, because its disk can come back. Without `previous`, a folder without models is an error too.
    public init(_ configuration: Configuration, replacing previous: ModelCatalog? = nil) throws {
        // Read before the scan, so that a change during the scan shows up at the next comparison.
        directoryState = Self.directoryState(for: configuration)
        var resolvedModels: [Configuration] = []
        var skipped: [DiscoveredModel] = []
        var unappliedTables: [String: String] = [:]
        var emptyReason: String?
        if previous != nil, let directory = Self.searchedDirectory(for: configuration) {
            do {
                _ = try FileManager.default.contentsOfDirectory(atPath: directory)
            } catch {
                throw ConfigurationError(message: "cannot read \(directory): \(error.localizedDescription)")
            }
        }
        let versionsInUse = Set(previous?.models.flatMap { [$0.model, $0.draftModel].compactMap { $0 } } ?? [])
        if let path = configuration.modelsDirectory {
            let discovered = (try? ModelDiscovery.models(in: path, versionsInUse: versionsInUse)) ?? []
            skipped = discovered.filter { $0.skipReason != nil }
            let usable = discovered.filter { $0.skipReason == nil }
            let assigned = try Self.assignTables(
                configuration.profiles, to: usable.map(\.name), skipped: skipped)
            unappliedTables = assigned.unapplied
            var disabled: [String] = []
            for (found, table) in zip(usable, assigned.tables) {
                guard table.isEnabled else {
                    disabled.append(found.name.fullName)
                    continue
                }
                var model = configuration
                model.model = found.path
                model.modelsDirectory = nil
                model.warnings += [found.versionWarning].compactMap { $0 }
                resolvedModels.append(
                    try Self.configure(
                        model, folder: URL(fileURLWithPath: found.path), name: found.name, table: table,
                        versionsInUse: versionsInUse))
            }
            if resolvedModels.isEmpty {
                let error = Self.nothingFound(for: configuration, skipped: skipped, disabled: disabled)
                guard previous != nil else { throw error }
                emptyReason = error.message
            }
        } else {
            var model = configuration
            if let name = CheckpointName(setting: configuration.model) {
                do {
                    let version = try ModelDiscovery.folder(
                        of: name, in: configuration.searchDirectory, needsTokenizer: true,
                        versionsInUse: versionsInUse)
                    model.model = version.folder.path
                    model.warnings += [version.warning].compactMap { $0 }
                } catch let error as ConfigurationError where previous != nil {
                    emptyReason = error.message
                }
            }
            if emptyReason == nil {
                resolvedModels = [
                    try Self.configure(
                        model, folder: URL(fileURLWithPath: model.model), versionsInUse: versionsInUse)
                ]
            }
        }
        self.emptyReason = emptyReason
        ambiguousNames = try Self.assignNames(to: &resolvedModels)
        models = resolvedModels
        self.skipped = skipped
        self.unappliedTables = unappliedTables
        var capabilitiesMap: [String: ModelCapabilities] = [:]
        for model in resolvedModels {
            capabilitiesMap[model.model] = Self.capabilities(for: model)
        }
        modelCapabilities = capabilitiesMap
    }

    /// The present state of the folder in which `configuration` looks for models, or nil when it names the path of one model.
    public static func directoryState(for configuration: Configuration) -> ModelsDirectoryState? {
        searchedDirectory(for: configuration).map { ModelsDirectoryState(directory: $0) }
    }

    /// The folder in which `configuration` looks for models, or nil when it names the path of one model.
    private static func searchedDirectory(for configuration: Configuration) -> String? {
        if let directory = configuration.modelsDirectory { return directory }
        // A model that is selected by its name can get a new version too.
        return CheckpointName(setting: configuration.model) == nil ? nil : configuration.searchDirectory
    }

    /// The settings for one model, from its `[models."NAME"]` tables.
    struct SettingsTable {
        /// The name of the table, or nil when the file has none for this model.
        var name: String?
        /// The values by key.
        var settings: [String: String] = [:]
        /// The name of the table that each value comes from, by key. The file can have a table for both names.
        var sources: [String: String] = [:]
        /// Whether the user left the model on.
        var isEnabled = true

        /// Takes the table with the full name and the one with the short name. The full name is the more exact one, so its values win.
        init(name: CheckpointName, full: [String: String]?, short: [String: String]?) throws {
            self.name = full != nil ? name.fullName : short != nil ? name.shortName : nil
            settings = (short ?? [:]).merging(full ?? [:]) { $1 }
            sources = settings.keys.reduce(into: [:]) { $0[$1] = full?[$1] != nil ? name.fullName : name.shortName }
            guard let isEnabled = Bool(settings["enabled"] ?? "true") else {
                throw ConfigurationError(message: "models.\(sources["enabled"] ?? "").enabled must be true or false")
            }
            self.isEnabled = isEnabled
        }
    }

    /// Finds the table of each model in `names`, and the reason for each table that fits none.
    ///
    /// A full name always fits one model. A short name fits when only one model has it that is still on, so a user can turn off one of two owners and keep the short name for the other.
    private static func assignTables(
        _ profiles: [String: [String: String]], to names: [CheckpointName], skipped: [DiscoveredModel]
    ) throws -> (tables: [SettingsTable], unapplied: [String: String]) {
        var tables = try names.map { try SettingsTable(name: $0, full: profiles[$0.fullName], short: nil) }
        var unapplied: [String: String] = [:]
        let fullNames = Set(names.map(\.fullName))
        for (table, settings) in profiles where !fullNames.contains(table) {
            let named = names.indices.filter { names[$0].shortName == table }
            let fitting = named.filter { tables[$0].isEnabled }
            if fitting.count == 1, let index = fitting.first {
                tables[index] = try SettingsTable(
                    name: names[index], full: profiles[names[index].fullName], short: settings)
            } else if fitting.count > 1 {
                let owners = fitting.map { names[$0].fullName }.joined(separator: " and ")
                unapplied[table] = "the name fits \(owners), so use the full name"
            } else if settings == ["enabled": "false"],
                !named.isEmpty || skipped.contains(where: { [$0.name.fullName, $0.name.shortName].contains(table) })
            {
                // The user wants this model off, and it is.
                continue
            } else if !named.isEmpty {
                let owners = named.map { names[$0].fullName }.joined(separator: " and ")
                unapplied[table] = "enabled = false turns off \(owners)"
            } else if let model = skipped.first(where: { [$0.name.fullName, $0.name.shortName].contains(table) }) {
                unapplied[table] = "oiu does not serve this model (\(model.skipReason ?? ""))"
            } else {
                unapplied[table] = "no model has this name"
            }
        }
        return (tables, unapplied)
    }

    /// Decides which names lead to each model, and returns the names that fit several.
    ///
    /// Aliases come first, then full names, short names and lowercase names. A plain folder has no owner, so its short name is its full name, and wins over the short name of a cache entry. Two names that the user chose, an alias or a plain folder, must not clash, because the routing would then depend on the order. A cache entry can appear at any time, so it gives way and keeps its full name.
    private static func assignNames(to models: inout [Configuration]) throws -> [String: [String]] {
        let levels: [(Configuration) -> [String]] = [
            { $0.modelID.map { [$0] } ?? [] },
            { [$0.name.fullName] },
            { [$0.name.shortName] },
            { [$0.name.fullName.lowercased(), $0.name.shortName.lowercased()] },
        ]
        var holders: [String: Int] = [:]
        var ambiguous: [String: [String]] = [:]
        for names in levels {
            var claims: [String: [Int]] = [:]
            for index in models.indices {
                for name in Set(names(models[index])) { claims[name, default: []].append(index) }
            }
            for (name, claimants) in claims.sorted(by: { $0.key < $1.key }) where ambiguous[name] == nil {
                let all = Set(claimants + (holders[name].map { [$0] } ?? [])).sorted()
                let chosen = all.filter { models[$0].name.owner == nil || models[$0].modelID == name }
                if chosen.count > 1 {
                    throw ConfigurationError(
                        message:
                            "ambiguous model name \(name): it matches \(chosen.map { models[$0].name.fullName }.joined(separator: " and "))"
                    )
                }
                guard holders[name] == nil else { continue }
                if claimants.count == 1 {
                    holders[name] = claimants[0]
                } else {
                    ambiguous[name] = claimants.map { models[$0].name.fullName }.sorted()
                }
            }
        }
        for index in models.indices {
            let model = models[index]
            models[index].routedNames = model.acceptedNames.filter { holders[$0] == index }
            if holders[model.name.shortName] != index { models[index].listedName = model.name.fullName }
        }
        return ambiguous
    }

    /// What the log and `oiu doctor` report about tables and settings that do not apply.
    public var warnings: [String] {
        unappliedTables.sorted { $0.key < $1.key }.map { table, reason in
            "the settings in [models.\(OrderedJSON.string(table).serialized)] do not apply: \(reason)"
        } + models.flatMap(\.warnings)
    }

    /// Returns the cached startup capabilities snapshot for `model`.
    public func capabilities(for model: Configuration) -> ModelCapabilities {
        modelCapabilities[model.model] ?? Self.capabilities(for: model)
    }

    /// One warning for each `memory_cache` that is larger than the memory of this Mac, because older conversations could then push everything else out of memory.
    public func memoryCacheWarnings(totalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) -> [String] {
        models.filter { $0.memoryCache.bytes > totalMemory }.map { model in
            String(
                format: "memory_cache (%@) for %@ is larger than the memory of this Mac (%.1f GB)",
                model.memoryCache.description, model.resolvedModelID, Double(totalMemory) / 1e9)
        }
    }

    /// The error for a folder without a model to serve. It names the searched folder and the command that downloads a first model, because a new user may not know where oiu looks. `disabled` holds the names of the models that the settings turn off.
    static func nothingFound(
        for configuration: Configuration, skipped: [DiscoveredModel] = [], disabled: [String] = []
    ) -> ConfigurationError {
        let directory = configuration.modelsDirectory ?? configuration.searchDirectory
        // `hf download` only finds a folder of the user when the command names it.
        let option =
            configuration.defaultCache == nil
            ? "--cache-dir '\(directory.replacingOccurrences(of: "'", with: "'\\''"))' " : ""
        var message =
            "no models to serve in \(directory). To download one, run: hf download \(option)mlx-community/Qwen3.5-4B-OptiQ-4bit. To use another folder, run: oiu settings set models_directory DIR"
        if !disabled.isEmpty { message += ". Turned off in the settings: \(disabled.joined(separator: ", "))" }
        if !skipped.isEmpty {
            let reasons = skipped.map { "\($0.name.fullName) (\($0.skipReason ?? ""))" }
            message += ". Skipped: \(reasons.joined(separator: ", "))"
        }
        return ConfigurationError(message: message)
    }

    /// Validates all per-model profile settings through `SettingDescriptor` without touching the filesystem.
    /// Shared by `Settings.edit`, `ModelCatalog.configure`, `install`, `doctor`, and `serve`.
    public static func validateProfileSettings(table name: String, settings: [String: String]) throws {
        for (key, value) in settings {
            guard let descriptor = SettingDescriptor.descriptor(for: key, isProfile: true) else {
                throw ConfigurationError(message: "invalid setting models.\(name).\(key)")
            }
            try descriptor.valueType.validate(value, key: "models.\(name).\(key)")
        }
    }

    /// Applies the tables in `base` to the checkpoint in `folder`, for a model that the user selected by its path or name.
    public static func configure(
        _ base: Configuration, folder: URL, versionsInUse: Set<String> = []
    ) throws -> Configuration {
        let name = CheckpointName(path: folder.path)
        let table = try SettingsTable(
            name: name, full: base.profiles[name.fullName],
            short: name.owner == nil ? nil : base.profiles[name.shortName])
        return try configure(base, folder: folder, name: name, table: table, versionsInUse: versionsInUse)
    }

    /// Apply the checkpoint's profile, cap the context window and record where each value came from.
    private static func configure(
        _ base: Configuration, folder: URL, name checkpointName: CheckpointName, table: SettingsTable,
        versionsInUse: Set<String>
    ) throws -> Configuration {
        var model = base
        model.checkpointName = checkpointName
        model.settingsTable = table.name
        model.settingsSources = table.sources
        let settings = table.settings
        /// The full key of a setting, with the table that it comes from, for a message about its value.
        func fullKey(_ key: String) -> String { "models.\(table.sources[key] ?? model.settingsName).\(key)" }
        for (key, value) in settings {
            try validateProfileSettings(table: table.sources[key] ?? model.settingsName, settings: [key: value])
        }
        model.profiles = [:]
        if model.modelID == nil, let alias = settings["model_id"] {
            model.modelID = alias
        }
        if let templatePath = settings["chat_template"] {
            model.chatTemplate = Configuration.expand(templatePath)
            model.sources["chat_template"] = "profile"
        }
        if let draftPath = settings["draft_model"] {
            do {
                if let name = CheckpointName(setting: draftPath) {
                    let version = try ModelDiscovery.folder(
                        of: name, in: base.searchDirectory, needsTokenizer: false, versionsInUse: versionsInUse)
                    model.draftModel = version.folder.path
                    model.warnings += [version.warning].compactMap { $0 }
                } else {
                    model.draftModel = Configuration.expand(draftPath)
                }
                model.sources["draft_model"] = "profile"
            } catch {
                // The model also works without its draft model, which another program can remove from a shared cache.
                model.warnings.append("\(fullKey("draft_model")) does not apply: \(error)")
            }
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
                    value, allowed: Configuration.allDraftingMethods, key: fullKey(key))
                if base.sources[key] != "flag" {
                    model.drafting = methods
                    model.sources[key] = "profile"
                }
                continue
            }
            if key == "prompt_kernels" {
                let kernels = try Configuration.parseAllowedList(
                    value, allowed: Configuration.allPromptKernels, key: fullKey(key))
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
                    "exit_after (\(model.exitAfter)) must be at least \(fullKey("unload_after")) (\(model.unloadAfter))"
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

    /// The model that a request means with `name`, or nil when no model or more than one has that name.
    public func model(named name: String) -> Configuration? {
        models.first { $0.acceptedNames.contains(name) }
    }

    /// The model that a command means with `name`, or an error that says what is wrong with the name.
    public func requiredModel(named name: String) throws -> Configuration {
        if let model = model(named: name) { return model }
        if let names = ambiguousNames[name] {
            throw ConfigurationError(
                message: "the name \(name) fits more than one model, use one of: \(names.joined(separator: ", "))")
        }
        throw ConfigurationError(message: "unknown model: \(name)")
    }

    /// The model to which the settings in `[models."table"]` belong.
    public func model(table: String) -> Configuration? {
        models.first { $0.settingsName == table } ?? models.first { $0.name.fullName == table }
            ?? models.first { $0.name.shortName == table && $0.acceptedNames.contains(table) }
    }

    /// Whether `folder` contains a supported tokenizer definition (`tokenizer.json` or `tiktoken.model`).
    public static func hasSupportedTokenizerFiles(in folder: URL) -> Bool {
        let fileManager = FileManager.default
        return fileManager.fileExists(atPath: folder.appendingPathComponent("tokenizer.json").path)
            || fileManager.fileExists(atPath: folder.appendingPathComponent("tiktoken.model").path)
    }

    /// Whether `folder` has `config.json`, a tokenizer and every weight file. This reads no weights.
    public static func isCheckpoint(_ folder: URL) -> Bool {
        ModelDiscovery.missingPart(of: folder) == nil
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
        let templateSource = (try? ChatTemplateLookup.find(in: folder, configuredPath: model.chatTemplate))?.text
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
