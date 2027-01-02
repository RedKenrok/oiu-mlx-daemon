import Foundation
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// Management and discovery must work on a Mac with no model loaded.
struct CommandTests {
    /// Empty weight files prove that model discovery never tries to load the weights.
    static func checkpoints() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        for name in ["Alpha.1", "Beta", "Ignored"] {
            let folder = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            if name == "Ignored" { continue }
            for file in ["config.json", "tokenizer.json", "model.safetensors"] {
                try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent(file))
            }
        }
        let source = """
            # keep this comment
            models_directory = "\(root.path)"
            context_window = 8192 # global
            [models."Alpha.1"]
            model_id = "small"
            context_window = 4096
            """
        try Data(source.utf8).write(to: root.appendingPathComponent("config.toml"))
        return root
    }

    /// The HTTP model list must match offline discovery, including each served context limit.
    @Test func listsCheckpointsWithoutLoading() throws {
        let root = try Self.checkpoints()
        defer { try? FileManager.default.removeItem(at: root) }
        let configuration = try Configuration.load(arguments: [], directory: root)
        let server = try Server(configuration: configuration, sockets: nil)
        let rows = try #require(server.models["data"]?.array)
        #expect(rows.compactMap { $0["id"]?.string } == ["small", "Beta"])
        #expect(rows.compactMap { $0["max_model_len"]?.int } == [4096, 8192])
        let forced = try Configuration.load(arguments: ["--context-window", "1024"], directory: root)
        #expect(try ModelCatalog(forced).models.map(\.contextWindow) == [1024, 1024])
        let single = try Configuration.load(arguments: ["--model", "/legacy"], directory: root)
        #expect(try ModelCatalog(single).models.map(\.resolvedModelID) == ["legacy"])
        let file = root.appendingPathComponent("config.toml")
        let report = try Commands.report(["doctor", "--config", file.path])
        #expect(report?["status"] as? String == "ok")
    }

    /// A failed multi-key edit must leave the entire file intact, including comments.
    @Test func editsProfilesAtomically() throws {
        let root = try Self.checkpoints()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("config.toml")
        let before = try Data(contentsOf: file)
        #expect(throws: ConfigurationError.self) {
            try Settings.edit(
                file: file, arguments: ["queue_size", "8", "models.Beta.model_id", "small"], unset: false)
        }
        #expect(try Data(contentsOf: file) == before)
        try Settings.edit(
            file: file,
            arguments: [
                "context_window", "2048", "models.Beta.enabled", "false", "models.Alpha.1.model_id", "tiny",
            ], unset: false)
        try Settings.edit(file: file, arguments: ["models.Alpha.1.context_window"], unset: true)
        let text = try String(contentsOf: file, encoding: .utf8)
        #expect(text.contains("# keep this comment"))
        #expect(text.contains("context_window = 2048 # global"))
        let settings = try Settings(explicit: file.path)
        let models = try ModelCatalog(settings.configuration).models
        #expect(models.map(\.resolvedModelID) == ["tiny"])
        #expect(models.map(\.contextWindow) == [2048])
        let result = try settings.report(key: "models.Beta.enabled", describe: false)
        #expect(result.first?["value"] as? Bool == false)
    }

    /// launchd saves both a working directory and arguments that can mask file edits.
    @Test func reportsSavedFlags() throws {
        let root = try Self.checkpoints()
        defer { try? FileManager.default.removeItem(at: root) }
        let settings = try Settings(
            explicit: nil,
            installed: [
                "WorkingDirectory": root.path,
                "ProgramArguments": ["oiu", "serve", "--config", "config.toml", "--context-window", "16384"],
            ])
        let result = try settings.report(key: "models.Alpha.1.context_window", describe: false)
        #expect(result.first?["source"] as? String == "LaunchAgent")
        #expect(result.first?["value"] as? Int == 16384)
    }

    /// Clearing caches respects the running daemon's lock and reports/clears prompts, recordings, and tokenizers.
    @Test func clearsOnlyIdlePromptCaches() throws {
        let root = try Self.checkpoints()
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("prompts/0123456789abcdef")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data(count: 98).write(to: folder.appendingPathComponent("segment"))
        let recording = root.appendingPathComponent("requests")
        try FileManager.default.createDirectory(at: recording, withIntermediateDirectories: true)
        let recordedFile = recording.appendingPathComponent("001.json")
        try Data(count: 42).write(to: recordedFile)
        let tokenizers = root.appendingPathComponent("tokenizers")
        try FileManager.default.createDirectory(at: tokenizers, withIntermediateDirectories: true)
        let tokenizerFile = tokenizers.appendingPathComponent("derived.json")
        try Data(count: 30).write(to: tokenizerFile)
        var configuration = Configuration()
        configuration.cacheDirectory = root.path
        let listed = try Commands.cache(configuration, clear: false)
        #expect(listed["bytes"] as? Int == 170)
        #expect(listed["prompts_bytes"] as? Int == 98)
        #expect(listed["requests_bytes"] as? Int == 42)
        #expect(listed["requests_count"] as? Int == 1)
        #expect(listed["tokenizers_bytes"] as? Int == 30)
        do {
            let lock = try CacheLock(directory: root.path)
            _ = withExtendedLifetime(lock) {
                #expect(throws: ConfigurationError.self) { try Commands.cache(configuration, clear: true) }
            }
        }
        let cleared = try Commands.cache(configuration, clear: true)
        #expect(cleared["cleared_bytes"] as? Int == 170)
        #expect(!FileManager.default.fileExists(atPath: folder.path))
        #expect(!FileManager.default.fileExists(atPath: recordedFile.path))
        #expect(!FileManager.default.fileExists(atPath: tokenizerFile.path))
    }
}

/// Model discovery, names, context limits and temperatures, without loading weights.
struct ModelDefaultsTests {
    /// Writes a fake checkpoint whose config.json and generation_config.json the catalog reads.
    static func checkpoint(_ root: URL, _ name: String, limit: Int? = nil, temperature: Double? = nil) throws {
        let folder = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var config: [String: Any] = ["model_type": "llama"]
        if let limit { config["text_config"] = ["max_position_embeddings": limit] }
        try JSONSerialization.data(withJSONObject: config).write(to: folder.appendingPathComponent("config.json"))
        for file in ["tokenizer.json", "model.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent(file))
        }
        if let temperature {
            try JSONSerialization.data(withJSONObject: ["temperature": temperature]).write(
                to: folder.appendingPathComponent("generation_config.json"))
        }
    }

    /// A draft model that writes a whole block drafts all of it, unless the user sets another number.
    @Test func draftsTheWholeBlockOfADraftModel() throws {
        let root = try Self.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.checkpoint(root, "Target")
        try Self.checkpoint(root, "Plain")
        let draft = root.appendingPathComponent("Draft")
        try FileManager.default.createDirectory(at: draft, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: ["dflash_config": ["block_size": 16]]).write(
            to: draft.appendingPathComponent("config.json"))
        /// The number of drafts and its source with these settings of the model.
        func drafts(_ settings: [String: String]) throws -> (Int, String?) {
            var base = Configuration()
            base.profiles = ["Target": settings]
            let model = try ModelCatalog.configure(base, folder: root.appendingPathComponent("Target"))
            return (model.mtpDrafts, model.sources["mtp_drafts"])
        }
        #expect(try drafts(["draft_model": draft.path]) == (15, "draft_model"))
        #expect(try drafts(["draft_model": draft.path, "mtp_drafts": "3"]) == (3, "profile"))
        #expect(try drafts(["draft_model": root.appendingPathComponent("Plain").path]).0 == 1)
        #expect(try drafts([:]).0 == 1)
    }

    /// A temporary directory that each test removes again.
    static func directory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    /// Writes the TOML file and loads it with optional flags.
    static func load(_ root: URL, _ toml: String, flags: [String] = []) throws -> Configuration {
        let file = root.appendingPathComponent("config.toml")
        try Data(toml.utf8).write(to: file)
        return try Configuration.load(arguments: ["--config", file.path] + flags)
    }

    /// Without settings, discovery uses the Hugging Face cache. For a folder of the user, an empty result names the path and the fix.
    @Test func defaultsToTheHuggingFaceCache() throws {
        let configuration = try Configuration.resolve(values: [:], flags: [:], environment: ["HF_HOME": "/data/hf"])
        #expect(configuration.modelsDirectory == "/data/hf/hub")
        #expect(configuration.defaultCache?.variable == "HF_HOME")
        let missing = "/nonexistent/\(UUID().uuidString)"
        let error = #expect(throws: ConfigurationError.self) {
            try ModelCatalog(Configuration.resolve(values: ["models_directory": missing], flags: [:]))
        }
        #expect(error?.message.contains(missing) == true)
        #expect(error?.message.contains("oiu settings set models_directory") == true)
        #expect(error?.message.contains("hf download --cache-dir '\(missing)' mlx-community/") == true)
        #expect(throws: ConfigurationError.self) {
            try Configuration.resolve(values: ["model_id": "alias"], flags: [:])
        }
    }

    /// The folder name is listed, its old lowercase spelling still routes, and an alias replaces the listed name.
    @Test func acceptsFolderNamesAndAliases() throws {
        let root = try Self.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.checkpoint(root, "Qwen-Small")
        try Self.checkpoint(root, "Qwen-Large")
        let catalog = try ModelCatalog(
            Self.load(root, "models_directory = \"\(root.path)\"\n[models.\"Qwen-Large\"]\nmodel_id = \"large\""))
        #expect(catalog.models.map(\.resolvedModelID) == ["large", "Qwen-Small"])
        #expect(catalog.model(named: "Qwen-Small")?.name.fullName == "Qwen-Small")
        #expect(catalog.model(named: "qwen-small")?.name.fullName == "Qwen-Small")
        #expect(catalog.model(named: "large")?.name.fullName == "Qwen-Large")
        #expect(catalog.model(named: "Qwen-Large")?.name.fullName == "Qwen-Large")
        #expect(catalog.model(named: "QWEN-SMALL") == nil)
        let single = try ModelCatalog(Self.load(root, "model = \"\(root.path)/Qwen-Small\"\nmodel_id = \"small\""))
        #expect(single.models.map(\.acceptedNames) == [["small", "Qwen-Small", "qwen-small"]])
        let ambiguous = "models_directory = \"\(root.path)\"\n[models.\"Qwen-Large\"]\nmodel_id = \"qwen-small\""
        #expect(throws: ConfigurationError.self) { try ModelCatalog(Self.load(root, ambiguous)) }
    }

    /// The global value, then the profile, then a flag, and never above the checkpoint's own limit.
    @Test func layersAndCapsContextWindows() throws {
        let root = try Self.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.checkpoint(root, "Capped", limit: 4096)
        try Self.checkpoint(root, "Open")
        try Self.checkpoint(root, "Tuned", limit: 262_144)
        let toml = """
            models_directory = "\(root.path)"
            context_window = 8192
            [models."Tuned"]
            context_window = 16384
            """
        let file = try ModelCatalog(Self.load(root, toml)).models
        #expect(file.map(\.contextWindow) == [4096, 8192, 16384])
        #expect(file.map { $0.sources["context_window"] } == ["checkpoint", "file", "profile"])
        let flagged = try ModelCatalog(Self.load(root, toml, flags: ["--context-window", "2048"])).models
        #expect(flagged.map(\.contextWindow) == [2048, 2048, 2048])
        #expect(Set(flagged.map { $0.sources["context_window"] }) == ["flag"])
        let defaults = try ModelCatalog(Self.load(root, "models_directory = \"\(root.path)\"")).models
        let fallback = Configuration().contextWindow
        #expect(defaults.map(\.contextWindow) == [4096, fallback, fallback])
    }

    /// Large dense models default to short prompt steps, while small models, expert models and set values keep theirs.
    @Test func shortensPromptStepsOfLargeDenseModels() throws {
        let root = try Self.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        let configs: [(name: String, config: [String: Any])] = [
            ("Experts", ["text_config": ["hidden_size": 6144, "num_experts_per_tok": 8]]),
            ("Flat", ["hidden_size": 5120]),
            ("Nested", ["text_config": ["hidden_size": 6656]]),
            ("Small", ["text_config": ["hidden_size": 4096]]),
            ("Tuned", ["text_config": ["hidden_size": 6656]]),
        ]
        for (name, config) in configs {
            try Self.checkpoint(root, name)
            try JSONSerialization.data(withJSONObject: config.merging(["model_type": "llama"]) { $1 }).write(
                to: root.appendingPathComponent(name).appendingPathComponent("config.json"))
        }
        let profile = "[models.\"Tuned\"]\nprefill_step_size = 1024"
        var base = try Self.load(root, "models_directory = \"\(root.path)\"\n\(profile)")
        base.prefillStepSize = 2048
        let models = try ModelCatalog(base).models
        #expect(models.map(\.prefillStepSize) == [2048, 512, 512, 2048, 1024])
        #expect(
            models.map { $0.sources["prefill_step_size"] }
                == ["default", "large dense model", "large dense model", "default", "profile"])
        // A Mac with less than 32 GB already defaults to 512, so nothing differs there.
        let rows = try Settings(explicit: root.appendingPathComponent("config.toml").path)
            .report(key: nil, describe: false)
        let row = rows.first { $0["key"] as? String == "models.Nested.prefill_step_size" }
        let differs = Configuration().prefillStepSize > 512
        #expect(row?["value"] as? Int == (differs ? 512 : nil))
        #expect(row?["source"] as? String == (differs ? "default for large dense models" : nil))
        #expect(!rows.contains { $0["key"] as? String == "models.Small.prefill_step_size" })
        base.prefillStepSize = 256
        #expect(try ModelCatalog(base).models.map(\.prefillStepSize) == [256, 256, 256, 256, 1024])
        let global = "models_directory = \"\(root.path)\"\nprefill_step_size = 2048\n\(profile)"
        #expect(
            try ModelCatalog(Self.load(root, global)).models.map(\.prefillStepSize) == [2048, 2048, 2048, 2048, 1024])
        let flagged = try ModelCatalog(Self.load(root, global, flags: ["--prefill-step-size", "1536"])).models
        #expect(flagged.map(\.prefillStepSize) == [1536, 1536, 1536, 1536, 1536])
    }

    /// Each name for a number of experts marks a model as a mixture of experts.
    @Test(arguments: ["num_experts", "num_local_experts", "n_routed_experts", "num_experts_per_tok"])
    func recognisesExpertModels(key: String) throws {
        let root = try Self.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.checkpoint(root, "Experts")
        try JSONSerialization.data(withJSONObject: ["hidden_size": 6144, key: 8]).write(
            to: root.appendingPathComponent("Experts/config.json"))
        #expect(!ModelCatalog.isLargeDenseModel(root.appendingPathComponent("Experts")))
    }

    /// A model without a head size or a number of key heads gets them from the other numbers.
    @Test func readsTheShapeOfTheAttention() throws {
        let root = try Self.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.checkpoint(root, "Shape")
        let folder = root.appendingPathComponent("Shape")
        /// The head size, the heads and the key heads that oiu reads from `values`.
        func shape(_ values: [String: Any]) throws -> [Int]? {
            try JSONSerialization.data(withJSONObject: values).write(to: folder.appendingPathComponent("config.json"))
            return ModelCatalog.declaredAttentionShape(folder).map { [$0.headDimension, $0.heads, $0.keyHeads] }
        }
        let declared = ["num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128, "hidden_size": 6144]
        #expect(try shape(["text_config": declared]) == [128, 32, 2])
        #expect(try shape(["num_attention_heads": 16, "hidden_size": 4096]) == [256, 16, 16])
        #expect(try shape(["hidden_size": 4096]) == nil)
    }

    /// A reload reports a set prompt step that equals the general default, because large dense models change.
    @Test func reportsASetPromptStepThatEqualsTheDefault() {
        let unset = Configuration()
        var set = unset
        set.sources["prefill_step_size"] = "file"
        #expect(Configuration.classifyChanges(from: unset, to: set).immediate == ["prefill_step_size"])
        #expect(Configuration.classifyChanges(from: set, to: unset).immediate == ["prefill_step_size"])
        #expect(Configuration.classifyChanges(from: set, to: set).immediate.isEmpty)
    }

    /// A reload reports a set `drafting` that equals the general default, because Mistral 5 then loads its head.
    @Test func reportsSetDraftingThatEqualsTheDefault() {
        let unset = Configuration()
        var set = unset
        set.sources["drafting"] = "file"
        #expect(Configuration.classifyChanges(from: unset, to: set).restartDaemon == ["drafting"])
        #expect(Configuration.classifyChanges(from: set, to: unset).restartDaemon == ["drafting"])
        #expect(Configuration.classifyChanges(from: set, to: set).restartDaemon.isEmpty)
    }

    /// Request zero wins over every default, and each checkpoint keeps its own default after a switch.
    @Test func resolvesTemperatures() throws {
        let root = try Self.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.checkpoint(root, "Declared", temperature: 1.0)
        try Self.checkpoint(root, "Plain")
        try Self.checkpoint(root, "Profiled", temperature: 1.0)
        let toml = """
            models_directory = "\(root.path)"
            [models."Profiled"]
            temperature = 0.2
            """
        let models = try ModelCatalog(Self.load(root, toml)).models
        #expect(models.map(\.temperature) == [nil, nil, 0.2])
        #expect(models.map { $0.sources["temperature"] } == ["generation_config.json", "default", "profile"])
        let sampling = models.map {
            SamplingDefaults(modelDirectory: URL(fileURLWithPath: $0.model), temperature: $0.temperature)
        }
        let unset = try ChatRequest.parse(Data(#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#.utf8))
        var greedy = unset
        greedy.temperature = 0
        // Alternate the models as a directory daemon does between requests.
        for defaults in sampling + sampling.reversed() {
            #expect(defaults.temperature(for: greedy) == 0)
        }
        #expect(sampling.map { $0.temperature(for: unset) } == [1.0, 0.7, 0.2])
        let global = try ModelCatalog(Self.load(root, "temperature = 0.5\n" + toml)).models
        #expect(global.map(\.temperature) == [0.5, 0.5, 0.2])
        let flagged = try ModelCatalog(Self.load(root, "temperature = 0.5\n" + toml, flags: ["--temperature", "0"]))
        #expect(flagged.models.map(\.temperature) == [0, 0, 0])
        #expect(throws: ConfigurationError.self) { try Self.load(root, "temperature = -1\n" + toml) }
    }

    /// `oiu settings get` reports the effective value of every checkpoint with its source.
    @Test func reportsEffectiveValues() throws {
        let root = try Self.directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.checkpoint(root, "Capped", limit: 4096, temperature: 1.0)
        let file = root.appendingPathComponent("config.toml")
        try Data("models_directory = \"\(root.path)\"\ncontext_window = 8192\n".utf8).write(to: file)
        let settings = try Settings(explicit: file.path)
        let context = try settings.report(key: "models.Capped.context_window", describe: false)
        #expect(context.first?["value"] as? Int == 4096)
        #expect(context.first?["source"] as? String == "checkpoint limit in config.json")
        let temperature = try settings.report(key: "models.Capped.temperature", describe: false)
        #expect(temperature.first?["value"] as? Double == 1.0)
        #expect(temperature.first?["source"] as? String == "generation_config.json")
        let name = try settings.report(key: "models.Capped.model_id", describe: false)
        #expect(name.first?["value"] as? String == "Capped")
        #expect(name.first?["source"] as? String == "folder name")
        try Settings.edit(file: file, arguments: ["models.Capped.temperature", "0"], unset: false)
        let edited = try Settings(explicit: file.path).report(key: "models.Capped.temperature", describe: false)
        #expect(edited.first?["value"] as? Double == 0)
        #expect((edited.first?["source"] as? String)?.hasSuffix("[models.\"Capped\"]") == true)
        let experts = "models.Capped.expert_memory"
        for (text, value) in [("auto", "auto"), ("4.5", "4.5GB"), ("800 mb", "800MB"), ("all", "all")] {
            try Settings.edit(file: file, arguments: [experts, text], unset: false)
            let stored = try Settings(explicit: file.path).report(key: experts, describe: false).first?["value"]
            #expect(stored as? String == value, "\(text)")
        }
        #expect(throws: ConfigurationError.self) {
            try Settings.edit(file: file, arguments: [experts, "0"], unset: false)
        }
    }
}
