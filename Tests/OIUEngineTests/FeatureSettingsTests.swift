import CMLXConfiguration
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// Verifies global, per-model, CLI flag, and `oiu settings` handling for every performance and memory feature toggle.
struct FeatureSettingsTests {
    /// Creates a temporary directory with two empty checkpoints for configuration and catalog tests.
    static func makeDirectory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        for name in ["SmallModel", "LargeModel"] {
            let folder = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for file in ["config.json", "tokenizer.json", "model.safetensors"] {
                try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent(file))
            }
        }
        return root
    }

    /// mlx-swift-lm knows some models only by their name, which the path of a snapshot does not end in.
    @Test(arguments: ["%@", "models--owner--%@/snapshots/0123abcd"])
    func recognizesModelsByName(layout: String) throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        /// The configuration for a model with this name and type in the layout under test.
        func configuration(_ name: String, type: String) throws -> ModelConfiguration {
            let folder = root.appendingPathComponent(String(format: layout, name))
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try Data(#"{"model_type":"\#(type)"}"#.utf8).write(to: folder.appendingPathComponent("config.json"))
            return Engine.modelConfiguration(directory: folder)
        }
        #expect(
            try configuration("DeepSeek-R1-Distill-Qwen-7B-4bit", type: "qwen2").reasoningConfig == .alwaysOnThinking)
        #expect(try configuration("LFM2.5-8B-A1B-4bit", type: "lfm2_moe").reasoningConfig != nil)
        #expect(try configuration("LFM2.5-8B-A1B-Base-4bit", type: "lfm2_moe").reasoningConfig == nil)
        #expect(try configuration("Qwen2.5-7B-4bit", type: "qwen2").reasoningConfig == nil)
    }

    /// Checks defaults, global TOML values, per-model profile overrides, and CLI flag precedence.
    @Test func layersGlobalProfileAndFlagFeatureSettings() throws {
        let root = try Self.makeDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let defaults = Configuration()
        #expect(defaults.embeddingStorage == .auto)
        #expect(defaults.expertMemory == .all)
        #expect(defaults.mtpExpertStreaming == true)
        #expect(defaults.wireMemory == true)
        #expect(defaults.keepWarm.seconds == 300)
        #expect(defaults.diskCache == .gigabytes(5))
        #expect(defaults.drafting == ["mtp", "copy"])
        #expect(defaults.mtp == true)
        #expect(defaults.mtpDrafts == 1)
        #expect(defaults.copyDrafts == true)

        let toml = """
            models_directory = "\(root.path)"
            embedding_storage = "file"
            expert_memory = "auto"
            mtp_expert_streaming = false
            wire_memory = false
            keep_warm = 120
            disk_cache = 0
            drafting = []
            mtp_drafts = 3

            [models."SmallModel"]
            embedding_storage = "memory"
            expert_memory = 2.5
            mtp_expert_streaming = true
            wire_memory = true
            keep_warm = 0
            disk_cache = 4
            drafting = ["copy", "mtp"]
            mtp_drafts = 2
            """
        let configFile = root.appendingPathComponent("config.toml")
        try Data(toml.utf8).write(to: configFile)

        let loaded = try Configuration.load(arguments: ["--config", configFile.path])
        let catalog = try ModelCatalog(loaded)
        let small = try #require(catalog.model(named: "SmallModel"))
        let large = try #require(catalog.model(named: "LargeModel"))

        // LargeModel inherits global TOML settings.
        #expect(large.embeddingStorage == .file)
        #expect(large.expertMemory == .automatic)
        #expect(large.mtpExpertStreaming == false)
        #expect(large.wireMemory == false)
        #expect(large.keepWarm.seconds == 120)
        #expect(large.diskCache == .gigabytes(0))
        #expect(large.mtp == false)
        #expect(large.mtpDrafts == 3)
        #expect(large.copyDrafts == false)

        // SmallModel overrides every feature setting from its [models."SmallModel"] table.
        #expect(small.embeddingStorage == .memory)
        #expect(small.expertMemory == .atMost(.megabytes(2500)))
        #expect(small.mtpExpertStreaming == true)
        #expect(small.wireMemory == true)
        #expect(small.keepWarm.seconds == 0)
        #expect(small.diskCache == .gigabytes(4))
        #expect(small.mtp == true)
        #expect(small.mtpDrafts == 2)
        #expect(small.copyDrafts == true)

        // Explicit CLI flags override both global TOML and per-model profile values (testing --flag=value too).
        let withFlags = try Configuration.load(
            arguments: [
                "--config=\(configFile.path)",
                "--embedding-storage=auto",
                "--expert-memory=auto",
                "--mtp-expert-streaming=false",
                "--wire-memory", "false",
                "--keep-warm=45",
                "--disk-cache=0",
                "--drafting", "copy",
                "--mtp-drafts=5",
            ])
        let flaggedSmall = try #require(try ModelCatalog(withFlags).model(named: "SmallModel"))
        #expect(flaggedSmall.embeddingStorage == .auto)
        #expect(flaggedSmall.expertMemory == .automatic)
        #expect(flaggedSmall.mtpExpertStreaming == false)
        #expect(flaggedSmall.wireMemory == false)
        #expect(flaggedSmall.keepWarm.seconds == 45)
        #expect(flaggedSmall.diskCache == .gigabytes(0))
        #expect(flaggedSmall.mtp == false)
        #expect(flaggedSmall.mtpDrafts == 5)
        #expect(flaggedSmall.copyDrafts == true)
    }

    /// Rejects invalid global and per-model values with ConfigurationError.
    @Test func rejectsInvalidFeatureSettingValues() throws {
        let root = try Self.makeDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        for bad in [
            ["embedding_storage": "disk"],
            ["expert_memory": "-1"],
            ["expert_memory": "0"],
            ["drafting": "true"],
            ["prefill_bits": "true"],
            ["mtp_expert_streaming": "auto"],
            ["wire_memory": "yes"],
            ["keep_warm": "-5"],
            ["disk_cache": "-1"],
        ] {
            #expect(throws: ConfigurationError.self) {
                _ = try Configuration.resolve(values: bad, flags: [:])
            }
        }

        for (key, value) in [
            ("embedding_storage", "invalid"),
            ("expert_memory", "0"),
            ("drafting", "guess"),
            ("mtp_expert_streaming", "1"),
            ("wire_memory", "1"),
            ("keep_warm", "-1"),
            ("disk_cache", "-2"),
        ] {
            let fileValues: [String: Any] = [
                "models_directory": root.path,
                "models": ["SmallModel": [key: value]],
            ]
            let config = try Configuration.resolve(values: fileValues, flags: [:])
            #expect(throws: ConfigurationError.self) {
                _ = try ModelCatalog(config)
            }
        }
    }

    /// Edits and inspects global and per-model feature toggles through `Settings.edit` and `Settings.report`.
    @Test func settingsCLISetsGetsAndUnsetsPerModelFeatureToggles() throws {
        let root = try Self.makeDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let configFile = root.appendingPathComponent("config.toml")
        try Data("models_directory = \"\(root.path)\"\n".utf8).write(to: configFile)

        try Settings.edit(
            file: configFile,
            arguments: [
                "models.SmallModel.drafting", "copy",
                "models.SmallModel.mtp_drafts", "4",
                "models.SmallModel.embedding_storage", "file",
                "models.SmallModel.mtp_expert_streaming", "false",
                "models.SmallModel.wire_memory", "false",
                "models.SmallModel.keep_warm", "0",
                "models.SmallModel.disk_cache", "0",
            ], unset: false)

        let settings = try Settings(explicit: configFile.path)
        let expected: [(key: String, value: String)] = [
            ("models.SmallModel.drafting", "copy"),
            ("models.SmallModel.mtp_drafts", "4"),
            ("models.SmallModel.embedding_storage", "file"),
            ("models.SmallModel.mtp_expert_streaming", "false"),
            ("models.SmallModel.wire_memory", "false"),
            ("models.SmallModel.keep_warm", "0s"),
            ("models.SmallModel.disk_cache", "0GB"),
        ]
        for item in expected {
            let row = try #require(try settings.report(key: item.key, describe: false).first)
            #expect(String(describing: row["value"] ?? "") == item.value)
            #expect((row["source"] as? String)?.contains("[models.\"SmallModel\"]") == true)
        }

        try Settings.edit(file: configFile, arguments: ["models.SmallModel.embedding_storage"], unset: true)
        let afterUnset = try Settings(explicit: configFile.path)
        let reverted = try #require(
            try afterUnset.report(key: "models.SmallModel.embedding_storage", describe: false).first)
        #expect(reverted["value"] as? String == "auto")
        #expect(reverted["source"] as? String == "default")
    }

    /// Resolves `auto`, `file`, and `memory` lookup-table offloading policies accurately against the working set.
    @Test func resolvesEmbeddingStoragePolicy() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        // Write 1,000 bytes of fake safetensors weights.
        try Data(count: 1_000).write(to: root.appendingPathComponent("model.safetensors"))

        // Auto switches to .backed above 75% of working set and .resident below.
        #expect(Engine.embeddingStorage(for: root, mode: .auto, workingSetBytes: 1_200) == .backed)
        #expect(Engine.embeddingStorage(for: root, mode: .auto, workingSetBytes: 2_000) == .resident)

        // Explicit overrides win regardless of weight size.
        #expect(Engine.embeddingStorage(for: root, mode: .file, workingSetBytes: 100_000) == .backed)
        #expect(Engine.embeddingStorage(for: root, mode: .memory, workingSetBytes: 100) == .resident)
    }

    /// The log says why `mtp_expert_streaming` has no effect, and a change of it needs a restart.
    @Test func headStreamingNeedsAHeadWithStreamedExperts() throws {
        #expect(Engine.reasonHeadStreamingIsUnused(modelStreams: true, headCanStream: true) == nil)
        let reasons = [(false, true), (true, nil), (true, false)].map {
            Engine.reasonHeadStreamingIsUnused(modelStreams: $0.0, headCanStream: $0.1)
        }
        #expect(Set(reasons.compactMap { $0 }).count == 3)

        let changed = try Configuration.resolve(values: ["mtp_expert_streaming": false], flags: [:])
        let changes = Configuration.classifyChanges(
            from: try Configuration.resolve(values: [:], flags: [:]), to: changed)
        #expect(changes.restartDaemon == ["mtp_expert_streaming"])
    }

    #if !OIU_REQUIRED_PATCHES_ONLY
        /// A model whose weights do not fit streams its experts, also when the setting asks for all of them.
        @Test func streamsExpertsWhenTheWeightsDoNotFit() throws {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: root) }
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            let header = Data(
                #"{"__metadata__":{"format":"mlx"},"a.switch_mlp":{"data_offsets":[0,1000]},"b.ngram_embedding":{"data_offsets":[1000,1800]}}"#
                    .utf8)
            var length = UInt64(header.count).littleEndian
            try (Data(bytes: &length, count: 8) + header).write(to: root.appendingPathComponent("model.safetensors"))
            var configuration = Configuration()
            configuration.model = root.path
            for (type, workingSet, expected) in [
                ("qwen4_moe", 1_000, ExpertMemory.all), ("qwen4_moe", 999, .automatic),
                ("mistral_large5", 1_500, .automatic), ("qwen3_5", 10, .all),
            ] {
                try Data(#"{"model_type":"\#(type)"}"#.utf8).write(to: root.appendingPathComponent("config.json"))
                #expect(Engine.expertMemory(for: configuration, workingSetBytes: workingSet) == expected)
            }
            configuration.expertMemory = .atMost(.gigabytes(2))
            #expect(Engine.expertMemory(for: configuration, workingSetBytes: 10) == .atMost(.gigabytes(2)))
        }

        /// Counts only the weights that the loader reads, and survives a damaged header.
        @Test func countsTheWeightsThatLoad() throws {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: root) }
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            /// Writes a weight file that holds only a header.
            func writeHeader(_ json: String, to name: String) throws {
                var length = UInt64(json.utf8.count).littleEndian
                try (Data(bytes: &length, count: 8) + Data(json.utf8)).write(to: root.appendingPathComponent(name))
            }
            try writeHeader(
                #"{"a":{"data_offsets":[0,1000]},"language_model.mtp.b":{"data_offsets":[1000,1300]},"vision_tower.c":{"data_offsets":[1300,1400]}}"#,
                to: "model-1.safetensors")
            try writeHeader(#"{"a":{"data_offsets":[0,1000]}}"#, to: "consolidated.safetensors")
            #expect(ModelCatalog.weightBytes(in: root) == 2_400)
            try Data(#"{"weight_map":{"a":"model-1.safetensors"}}"#.utf8).write(
                to: root.appendingPathComponent("model.safetensors.index.json"))
            #expect(ModelCatalog.weightBytes(in: root) == 1_400)
            #expect(ModelCatalog.weightBytes(in: root, excluding: Mistral5Family().unusedWeightNames) == 1_300)

            try writeHeader(
                #"{"a":{"data_offsets":[0,9223372036854775807]},"b":{"data_offsets":[0,9223372036854775807]},"c":{"data_offsets":[-9223372036854775808,5]}}"#,
                to: "model-1.safetensors")
            #expect(ModelCatalog.weightBytes(in: root) == Int.max)
        }
    #endif

    /// Writes a minimal valid safetensors file containing the given tensor names with zero-byte payloads.
    static func writeMinimalSafetensors(names: [String], to url: URL) throws {
        var headerObject: [String: Any] = [:]
        for name in names {
            headerObject[name] = ["dtype": "F32", "shape": [0], "data_offsets": [0, 0]]
        }
        let headerData = try JSONSerialization.data(withJSONObject: headerObject, options: [.sortedKeys])
        var length = UInt64(headerData.count).littleEndian
        var fileData = Data(bytes: &length, count: 8)
        fileData.append(headerData)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fileData.write(to: url)
    }

    /// Resolves drafter sources (none, embedded, optiq/mtp.safetensors, draft_model, and drafting without mtp) and reports them through Settings.
    /// The markers between the reasoning and the answer are not part of the answer's log-probabilities.
    @Test func answerLogProbabilitiesLeaveOutTheMarkers() {
        /// The tokens whose entries belong to `text`, out of `tokens`.
        func kept(_ tokens: [String], of text: String) -> [String] {
            let entries = tokens.map { TokenLogProbability(token: $0, logprob: 0, bytes: nil) }
            return Engine.answerEntries(entries, of: text).map(\.token)
        }
        #expect(kept(["<|end_message|>", "<|message_model|>", "<|content_text|>", "The"], of: "The") == ["The"])
        #expect(kept(["</think>", "\n\n", "Hi"], of: "Hi") == ["Hi"])
        #expect(kept(["c", "d"], of: "cd") == ["c", "d"])
        #expect(kept(["abc"], of: "ab") == ["abc"])
        #expect(kept(["\u{FFFD}", "\u{FFFD}"], of: "é") == ["\u{FFFD}", "\u{FFFD}"])
    }

    @Test func resolvesAndReportsDrafterSources() throws {
        let root = try Self.makeDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let small = root.appendingPathComponent("SmallModel")
        let large = root.appendingPathComponent("LargeModel")
        let externalDrafter = root.appendingPathComponent("ExternalDrafter")
        try FileManager.default.createDirectory(at: externalDrafter, withIntermediateDirectories: true)
        try Data("{\"model_type\":\"qwen3_5_mtp\"}".utf8).write(
            to: externalDrafter.appendingPathComponent("config.json"))
        try Self.writeMinimalSafetensors(
            names: ["mtp.fc.weight"], to: externalDrafter.appendingPathComponent("model.safetensors"))

        // Plain checkpoint without MTP tensors resolves to none.
        try Self.writeMinimalSafetensors(
            names: ["model.embed_tokens.weight"], to: small.appendingPathComponent("model.safetensors"))
        #expect(Engine.resolveDrafterSource(for: small, configuredDraftModel: nil, mtpEnabled: true) == .none)
        #expect(!Engine.hasMTPHead(small))

        // Embedded MTP tensor in a top-level safetensors file resolves to embedded.
        try Self.writeMinimalSafetensors(
            names: ["mtp.fc.weight"], to: large.appendingPathComponent("model.safetensors"))
        #expect(
            Engine.resolveDrafterSource(for: large, configuredDraftModel: nil, mtpEnabled: true)
                == .embedded(directory: large))
        #expect(Engine.hasMTPHead(large))

        // OptiQ auxiliary file resolves to auxiliaryFile.
        try Self.writeMinimalSafetensors(
            names: ["mtp.fc.weight"], to: small.appendingPathComponent("optiq/mtp.safetensors"))
        #expect(
            Engine.resolveDrafterSource(for: small, configuredDraftModel: nil, mtpEnabled: true)
                == .auxiliaryFile(directory: small, relativePath: "optiq/mtp.safetensors"))
        #expect(Engine.hasMTPHead(small))

        // Unsafe mtp_file traversal in config.json is ignored in favor of the safe default.
        try Data(#"{"model_type":"llama","mtp_file":"../escape.safetensors"}"#.utf8).write(
            to: small.appendingPathComponent("config.json"))
        #expect(Engine.auxiliaryMTPFile(in: small) == "optiq/mtp.safetensors")

        // Configured draft_model overrides the checkpoint's own head, and `drafting` without `mtp` turns both off.
        let configFile = root.appendingPathComponent("config.toml")
        try Data("models_directory = \"\(root.path)\"\n".utf8).write(to: configFile)

        let baselineSettings = try Settings(explicit: configFile.path)
        let optiqRow = try #require(
            try baselineSettings.report(key: "models.SmallModel.draft_model", describe: false).first)
        let optiqValue = try #require(optiqRow["value"] as? String)
        #expect(
            URL(fileURLWithPath: optiqValue).resolvingSymlinksInPath().path
                == small.appendingPathComponent("optiq/mtp.safetensors").resolvingSymlinksInPath().path)
        #expect(optiqRow["source"] as? String == "checkpoint (optiq/mtp.safetensors)")

        let embeddedRow = try #require(
            try baselineSettings.report(key: "models.LargeModel.draft_model", describe: false).first)
        let embeddedValue = try #require(embeddedRow["value"] as? String)
        #expect(
            URL(fileURLWithPath: embeddedValue).resolvingSymlinksInPath().path
                == large.resolvingSymlinksInPath().path)
        #expect(embeddedRow["source"] as? String == "checkpoint (embedded MTP head)")

        try Settings.edit(
            file: configFile, arguments: ["models.SmallModel.draft_model", externalDrafter.path], unset: false)
        let configuredSettings = try Settings(explicit: configFile.path)
        let configuredRow = try #require(
            try configuredSettings.report(key: "models.SmallModel.draft_model", describe: false).first)
        #expect(configuredRow["value"] as? String == externalDrafter.path)
        #expect((configuredRow["source"] as? String)?.contains("[models.\"SmallModel\"]") == true)

        try Settings.edit(file: configFile, arguments: ["models.SmallModel.drafting", "copy"], unset: false)
        let disabledSettings = try Settings(explicit: configFile.path)
        let disabledRow = try #require(
            try disabledSettings.report(key: "models.SmallModel.draft_model", describe: false).first)
        #expect(disabledRow["value"] as? String == externalDrafter.path)
        #expect((disabledRow["source"] as? String)?.contains("off because drafting leaves out mtp") == true)

        // Standalone drafter directory without tokenizer files is skipped by ModelCatalog discovery.
        let catalog = try ModelCatalog(configuredSettings.configuration)
        #expect(catalog.model(named: "ExternalDrafter") == nil)

        // DiskCache fingerprint changes when an auxiliary file, drafter directory, kvBits, INT8 prefill, or
        // vendor code checksum changes.
        let basePrint = try DiskCache.fingerprint(modelDirectory: small)
        let auxPrint = try DiskCache.fingerprint(modelDirectory: small, drafterAuxiliaryFile: "optiq/mtp.safetensors")
        let externalPrint = try DiskCache.fingerprint(modelDirectory: small, drafterDirectory: externalDrafter)
        let kv8Print = try DiskCache.fingerprint(modelDirectory: small, kvBits: 8)
        let otherCodePrint = try DiskCache.fingerprint(modelDirectory: small, modelCode: ["all": "other"])
        let int8Print = try DiskCache.fingerprint(modelDirectory: small, int8Prefill: [.experts])
        let denseInt8Print = try DiskCache.fingerprint(modelDirectory: small, int8Prefill: [.dense])
        let bothInt8Print = try DiskCache.fingerprint(modelDirectory: small, int8Prefill: [.dense, .experts])
        // A prompt saved without the state of the head never gets that state back.
        let headPrints = try [["copy"], ["mtp", "copy"]].map { drafting in
            var configuration = Configuration()
            configuration.drafting = drafting
            return try Engine.diskCacheFingerprint(
                for: configuration, modelDirectory: large, hasLoadedDrafter: configuration.mtp, effectiveKVBits: nil,
                int8Prefill: [])
        }
        #expect(headPrints[0] != headPrints[1])
        #expect(Set([basePrint, int8Print, denseInt8Print, bothInt8Print]).count == 4)
        #expect(int8Print != denseInt8Print)
        #expect(basePrint != denseInt8Print)
        #expect(basePrint != auxPrint)
        #expect(basePrint != externalPrint)
        #expect(auxPrint != externalPrint)
        #expect(basePrint != kv8Print)
        #expect(basePrint != otherCodePrint)
        #expect(basePrint != int8Print)
        #expect(kv8Print != int8Print)
    }

    /// A change in the vendor code of one model family starts a new disk cache for that family and for families
    /// without a checksum of their own, and keeps the caches of the others. A separate draft head counts too.
    @Test func theFingerprintFollowsTheCodeOfItsModelFamily() throws {
        let root = try Self.makeDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        var folders: [String: URL] = [:]
        for type in ["qwen4_moe", "qwen3_5", "muse_glimmer", "llama"] {
            let folder = root.appendingPathComponent(type)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
            try Data(#"{"model_type": "\#(type)"}"#.utf8).write(to: folder.appendingPathComponent("config.json"))
            folders[type] = folder
        }
        let before = BuildInfo.parseModelCode("all.0a.qwen4.1a.qwen35.2a.muse_glimmer.3a")
        #expect(before == ["all": "0a", "qwen4": "1a", "qwen35": "2a", "muse_glimmer": "3a"])
        let after = before.merging(["all": "0b", "qwen35": "2b"]) { _, new in new }

        let changed = try folders.filter {
            try DiskCache.fingerprint(modelDirectory: $0.value, modelCode: before)
                != DiskCache.fingerprint(modelDirectory: $0.value, modelCode: after)
        }
        #expect(Set(changed.keys) == ["qwen3_5", "llama"])

        let qwen4 = try #require(folders["qwen4_moe"])
        let drafter = try #require(folders["qwen3_5"])
        #expect(
            try DiskCache.fingerprint(modelDirectory: qwen4, drafterDirectory: drafter, modelCode: before)
                != DiskCache.fingerprint(modelDirectory: qwen4, drafterDirectory: drafter, modelCode: after))
        #expect(BuildInfo.parseModelCode("unknown").isEmpty)
    }

    /// Checks `kv_bits`, `prefill_bits` and `prompt_kernels` defaults, layering, validation, and `oiu settings`
    /// editing.
    @Test func kvBitsAndPromptKernelsLayeringAndValidation() throws {
        let root = try Self.makeDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let defaults = Configuration()
        #expect(defaults.kvBits == nil)
        #expect(SettingDescriptor.byKey["kv_bits"]?.defaultValue() as? String == "auto")
        #expect(defaults.prefillBits == 16)
        #expect(defaults.promptKernels == Configuration.allPromptKernels)

        let toml = """
            models_directory = "\(root.path)"
            kv_bits = 8
            prefill_bits = 8
            prompt_kernels = ["attention", "experts"]

            [models."SmallModel"]
            kv_bits = 16
            prefill_bits = 16
            prompt_kernels = []
            """
        let configFile = root.appendingPathComponent("config.toml")
        try Data(toml.utf8).write(to: configFile)

        let loaded = try Configuration.load(arguments: ["--config", configFile.path])
        let catalog = try ModelCatalog(loaded)
        let small = try #require(catalog.model(named: "SmallModel"))
        let large = try #require(catalog.model(named: "LargeModel"))

        #expect(large.kvBits == 8)
        #expect(large.prefillBits == 8)
        #expect(small.prefillBits == 16)
        #expect(large.promptKernels == ["experts", "attention"])
        #expect(small.kvBits == 16)
        #expect(small.promptKernels.isEmpty)

        // Invalid values are rejected cleanly.
        for bad in [
            ["kv_bits": "4"],
            ["kv_bits": "32"],
            ["prefill_bits": "4"],
            ["prompt_kernels": "unknown_kernel"],
        ] {
            #expect(throws: ConfigurationError.self) {
                _ = try Configuration.resolve(values: bad, flags: [:])
            }
        }

        // Settings CLI edits and unsets kv_bits and prompt_kernels.
        try Settings.edit(
            file: configFile,
            arguments: [
                "models.LargeModel.kv_bits", "8", "models.LargeModel.prompt_kernels", "attention,gated_delta_net",
            ],
            unset: false)
        let settings = try Settings(explicit: configFile.path)
        let kvRow = try #require(try settings.report(key: "models.LargeModel.kv_bits", describe: false).first)
        #expect(String(describing: kvRow["value"] ?? "") == "8")
        let kernelsRow = try #require(
            try settings.report(key: "models.LargeModel.prompt_kernels", describe: false).first)
        #expect(String(describing: kernelsRow["value"] ?? "") == "attention,gated_delta_net")
        try Settings.edit(file: configFile, arguments: ["models.SmallModel.prefill_bits", "8"], unset: false)
        let int8Row = try #require(
            try Settings(explicit: configFile.path).report(key: "models.SmallModel.prefill_bits", describe: false).first
        )
        #expect(String(describing: int8Row["value"] ?? "") == "8")
    }

    /// Only a family with a measured path, on a GPU with tensor units, turns INT8 prefill on.
    @Test func int8PrefillNeedsAMeasuredFamily() {
        #expect(Engine.resolveInt8Prefill(requested: false, family: Qwen4Family()) == [])
        #expect(Engine.resolveInt8Prefill(requested: false, family: Qwen35Family()) == [])
        #expect(Engine.resolveInt8Prefill(requested: true, family: GenericFamily()) == [])
        #if OIU_REQUIRED_PATCHES_ONLY
            #expect(Engine.resolveInt8Prefill(requested: true, family: Qwen4Family()) == [])
            #expect(Engine.resolveInt8Prefill(requested: true, family: Qwen35Family()) == [])
        #else
            let available = TensorUnits.isAvailable
            #expect(
                Engine.resolveInt8Prefill(requested: true, family: Qwen4Family())
                    == (available ? [.dense, .experts] : []))
            #expect(
                Engine.resolveInt8Prefill(requested: true, family: Qwen35Family()) == (available ? [.dense] : []))
            #expect(
                Engine.resolveInt8Prefill(requested: true, family: MuseGlimmerFamily()) == (available ? [.dense] : []))
        #endif
    }

    /// Only a family that needs the kernels of the speed patches loses its 8-bit cache in a build without them.
    @Test func eightBitCacheFollowsTheFamily() {
        #expect(Engine.resolveKVBits(requested: 16, family: GenericFamily()) == nil)
        #expect(Engine.resolveKVBits(requested: nil, family: Mistral5Family()) == nil)
        #if !OIU_REQUIRED_PATCHES_ONLY
            // The settings and the engine must agree about the GPU.
            #expect(GraphicsProcessor.hasTensorUnits == TensorUnits.isAvailable)
            #expect(Engine.resolveKVBits(requested: nil, family: Qwen4Family()) == (TensorUnits.isAvailable ? 8 : nil))
        #endif
        #expect(Engine.resolveKVBits(requested: 8, family: GenericFamily()) == 8)
        #expect(Engine.resolveKVBits(requested: 8, family: Qwen35Family()) == 8)
        #if OIU_REQUIRED_PATCHES_ONLY
            #expect(Engine.resolveKVBits(requested: 8, family: Qwen4Family()) == nil)
            #expect(Engine.resolveKVBits(requested: 8, family: Mistral5Family()) == nil)
        #else
            #expect(Engine.resolveKVBits(requested: 8, family: Qwen4Family()) == 8)
            #expect(Engine.resolveKVBits(requested: 8, family: Mistral5Family()) == 8)
        #endif
    }

    #if !OIU_REQUIRED_PATCHES_ONLY
        /// A model whose attention has no kernel for an 8-bit cache gets a line in the log. Without tensor units, only a head size of 256 has one.
        @Test func fastEightBitDecodeFollowsTheShape() {
            let museGlimmer = ModelCatalog.AttentionShape(headDimension: 128, heads: 32, keyHeads: 2)
            let qwen35 = ModelCatalog.AttentionShape(headDimension: 256, heads: 16, keyHeads: 4)
            let unknown = ModelCatalog.AttentionShape(headDimension: 64, heads: 16, keyHeads: 4)
            func isFast(_ family: any ModelFamily, _ shape: ModelCatalog.AttentionShape, _ hasTensorUnits: Bool) -> Bool
            {
                Engine.hasFastEightBitDecode(family: family, shape: shape, hasTensorUnits: hasTensorUnits)
            }
            #expect(isFast(MuseGlimmerFamily(), museGlimmer, true))
            #expect(!isFast(MuseGlimmerFamily(), museGlimmer, false))
            #expect(isFast(Qwen35Family(), qwen35, true))
            #expect(isFast(Qwen35Family(), qwen35, false))
            #expect(!isFast(GemmaFamily(isGemma4: true), qwen35, true))
            #expect(!isFast(GenericFamily(), unknown, true))
            #expect(isFast(Qwen4Family(), unknown, false))
        }
    #endif

    /// `kv_bits = "auto"` gives 8 bits only when the family allows it as the default, and the build and the GPU support it.
    @Test func automaticKVBitsNeedSupportAndTensorUnits() {
        for (family, tensorUnits, patches, bits): (any ModelFamily, Bool, Bool, Int) in [
            (Qwen4Family(), true, true, 8), (Qwen4Family(), false, true, 16), (Qwen4Family(), true, false, 16),
            (Qwen35Family(), true, true, 8), (Qwen35Family(), true, false, 8), (Qwen35Family(), false, true, 16),
            (MuseGlimmerFamily(), true, true, 8), (Mistral5Family(), true, true, 16),
        ] {
            #expect(
                Configuration.automaticKVBits(for: family, hasTensorUnits: tensorUnits, hasSpeedPatches: patches)
                    == bits, "\(family.displayName), tensor units \(tensorUnits), speed patches \(patches)")
        }
        for (generation, variant, expected) in [(17, "S", true), (16, "S", false), (18, "P", true), (17, "P", false)] {
            #expect(
                GraphicsProcessor.hasTensorUnits(generation: generation, variant: variant) == expected,
                "\(generation)\(variant)")
        }
    }

    #if !OIU_REQUIRED_PATCHES_ONLY
        /// Mistral 5 drafts with its head only when a setting asks for drafts of the model. Discovery skips the model in a build that cannot load it.
        @Test func mistralDraftsWithItsHeadOnlyOnRequest() throws {
            let root = try Self.makeDirectory()
            defer { try? FileManager.default.removeItem(at: root) }
            try Data(#"{"model_type":"mistral_large5"}"#.utf8).write(
                to: root.appendingPathComponent("SmallModel/config.json"))
            let configFile = root.appendingPathComponent("config.toml")
            for (settings, flags, small, large) in [
                ("", [String](), ["copy"], ["mtp", "copy"]),
                ("[models.\"SmallModel\"]\ndrafting = \"all\"\n", [], ["mtp", "copy"], ["mtp", "copy"]),
                ("[models.\"SmallModel\"]\ndraft_model = \"/drafter\"\n", [], ["mtp", "copy"], ["mtp", "copy"]),
                ("", ["--drafting", "mtp"], ["mtp"], ["mtp"]),
            ] {
                try Data("models_directory = \"\(root.path)\"\n\(settings)".utf8).write(to: configFile)
                let catalog = try ModelCatalog(
                    try Configuration.load(arguments: ["--config", configFile.path] + flags))
                #expect(catalog.model(named: "SmallModel")?.drafting == small, "\(settings) \(flags)")
                #expect(catalog.model(named: "LargeModel")?.drafting == large, "\(settings) \(flags)")
            }
        }
    #endif

    /// A number for `kv_bits` wins over `auto`, a profile can go back to `auto`, and `oiu settings` shows the number that each model gets.
    @Test func numbersWinOverAutomaticKVBits() throws {
        let root = try Self.makeDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let configFile = root.appendingPathComponent("config.toml")
        try Data(
            "models_directory = \"\(root.path)\"\nkv_bits = 16\n[models.\"SmallModel\"]\nkv_bits = \"auto\"\n".utf8
        ).write(to: configFile)
        let automatic = Configuration.automaticKVBits(for: GenericFamily())
        let catalog = try ModelCatalog(try Configuration.load(arguments: ["--config", configFile.path]))
        #expect(catalog.model(named: "LargeModel")?.kvBits == 16)
        #expect(catalog.model(named: "SmallModel")?.kvBits == automatic)
        let flagged = try ModelCatalog(
            try Configuration.load(arguments: ["--config", configFile.path, "--kv-bits", "8"]))
        #expect(flagged.models.allSatisfy { $0.kvBits == 8 })

        try Settings.edit(file: configFile, arguments: ["kv_bits", "auto"], unset: false)
        let rows = try Settings(explicit: configFile.path).report(key: nil, describe: false)
        #expect(rows.first { $0["key"] as? String == "kv_bits" }?["value"] as? String == "auto")
        let row = try #require(rows.first { $0["key"] as? String == "models.LargeModel.kv_bits" })
        #expect(row["value"] as? Int == automatic)
        #expect(row["source"] as? String == "auto")
    }

    /// MLX's kernel for sorted experts reads no scale past the end of a matrix, whose width need not be a multiple of 64.
    @Test func sortedExpertsReadNoScalePastTheEnd() {
        let (experts, rows, width) = (8, 194, 96)
        let weight = MLXRandom.normal([experts, 64, width], key: MLXRandom.key(1)).asType(.bfloat16)
        let (quantizedWeight, scales, biases) = MLX.quantized(weight, groupSize: 32, bits: 4)
        let input = MLXRandom.normal([rows, 1, width], key: MLXRandom.key(2)).asType(.bfloat16)
        let routes = sorted(MLXRandom.randInt(0..<experts, [rows], key: MLXRandom.key(3)).asType(.uint32))
        // The scales are followed by NaN in the same buffer, as other memory can hold after a real matrix.
        func followedByNaN(_ values: MLXArray) -> MLXArray {
            let tail = MLXArray.full([1, 64, 3], values: MLXArray(Float.nan), dtype: .bfloat16)
            let padded = concatenated([values, tail], axis: 0)
            eval(padded)
            return padded[..<experts]
        }
        let product = gatherQuantizedMM(
            input, quantizedWeight, scales: followedByNaN(scales), biases: biases.map(followedByNaN),
            rhsIndices: routes,
            transpose: true, groupSize: 32, bits: 4, sortedIndices: true)
        #expect(!isNaN(product).any().item(Bool.self))
    }

    /// The same kernel for floating-point weights compiles, and gives the product with the plain matrix of each expert.
    @Test func sortedExpertsWithFloatingPointWeightsMatchThePlainProduct() {
        let (experts, rows, width) = (8, 194, 96)
        let weight = MLXRandom.normal([experts, 64, width], key: MLXRandom.key(1)).asType(.bfloat16)
        let (quantizedWeight, scales, biases) = MLX.quantized(weight, groupSize: 16, bits: 4, mode: .nvfp4)
        let input = MLXRandom.normal([rows, 1, width], key: MLXRandom.key(2)).asType(.bfloat16)
        let routes = sorted(MLXRandom.randInt(0..<experts, [rows], key: MLXRandom.key(3)).asType(.uint32))
        let product = gatherQuantizedMM(
            input, quantizedWeight, scales: scales, biases: biases, rhsIndices: routes,
            transpose: true, groupSize: 16, bits: 4, mode: .nvfp4, sortedIndices: true
        ).asType(.float32)
        let plainWeight = dequantized(
            quantizedWeight, scales: scales, biases: biases, groupSize: 16, bits: 4, mode: .nvfp4)
        let reference = matmul(
            input.asType(.float32), plainWeight.asType(.float32)[routes].transposed(0, 2, 1))
        let error = (sqrt(square(product - reference).mean()) / sqrt(square(reference).mean())).item(Float.self)
        #expect(error < 0.02)
    }

    /// Verifies `PromptCache.Entry.bytes` deduplicates shared snapshot arrays and counts backing
    /// buffers, while `targetBytesPerToken` measures logical token growth without step-padding bias.
    @Test func promptCacheCountsUniqueBackingBuffersAndLogicalBytesPerToken() throws {
        let attention = KVCacheSimple()
        let recurrent = MambaCache()
        // Populate 4 tokens (KVCacheSimple pads backing buffer to 256 tokens).
        let keys = MLXArray.zeros([1, 2, 4, 64], dtype: .float16)
        let values = MLXArray.zeros([1, 2, 4, 64], dtype: .float16)
        _ = attention.update(keys: keys, values: values)
        recurrent[0] = MLXArray.zeros([1, 4, 32], dtype: .float16)
        eval(attention.innerState() + recurrent.innerState())

        let entry = PromptCache.Entry(layers: [attention, recurrent])
        entry.tokens = [1, 2, 3, 4]
        let bytesBeforeSnapshot = entry.bytes
        // Backing buffer is 256 tokens of float16 K + V (2 * 2 * 256 * 64 * 2 = 131072 bytes) plus recurrent state.
        #expect(bytesBeforeSnapshot > PromptCache.Entry.logicalBytes(of: attention))
        entry.takeSnapshot()
        // The snapshot shares the exact same MLXArray with the live recurrent layer, so bytes do not double.
        #expect(entry.bytes == bytesBeforeSnapshot)

        let cache = PromptCache(budget: 1 << 30)
        cache.store(entry)
        // Logical bytes per token for 4 tokens of 2 heads x 64 dim x 2 bytes (K+V) = 512 bytes/token.
        #expect(cache.targetBytesPerToken == 2 * 2 * 64 * 2)
    }

    /// Verifies prefill chunk splitting avoids image spans and verify width partitioning covers all widths once.
    @Test func prefillChunkEndAndVerifyWidthPartitioning() {
        // Chunk end respects stepSize and advances past any enclosing image span.
        #expect(Engine.prefillChunkEnd(from: 0, upTo: 2_048, stepSize: 512, imageRanges: []) == 512)
        #expect(Engine.prefillChunkEnd(from: 0, upTo: 2_048, stepSize: 512, imageRanges: [400..<700]) == 700)
        #expect(Engine.prefillChunkEnd(from: 1_800, upTo: 2_048, stepSize: 512, imageRanges: []) == 2_048)

        // The MTP head reads whole prefill chunks per group, as many as the budget allows.
        // Qwen4's streams take 16 KiB per token: a 420 MB budget holds 12 chunks of 2,048.
        #expect(Engine.drafterGroupTokens(stepSize: 2_048, bytesPerToken: 16_384, budgetBytes: 420_000_000) == 24_576)
        #expect(Engine.drafterGroupTokens(stepSize: 2_048, bytesPerToken: 16_384, budgetBytes: 1) == 2_048)
        #expect(Engine.drafterGroupTokens(stepSize: 0, bytesPerToken: 16_384, budgetBytes: 1) == Int.max)

        // Narrow and wide verify widths partition 2..8 plus widest without overlap.
        let narrow = EngineActor.narrowVerifyWidths(widest: 16, mtpDrafts: 1)
        let wide = EngineActor.wideVerifyWidths(widest: 16, mtpDrafts: 1)
        #expect(narrow == [2, 3])
        #expect(wide == [4, 5, 6, 7, 8, 16])
        #expect(Set(narrow).isDisjoint(with: Set(wide)))

        let narrowFour = EngineActor.narrowVerifyWidths(widest: 16, mtpDrafts: 3)
        let wideFour = EngineActor.wideVerifyWidths(widest: 16, mtpDrafts: 3)
        #expect(narrowFour == [2, 3, 4])
        #expect(wideFour == [5, 6, 7, 8, 16])
    }
}

/// Tests of the INT8 switch of MLX. They run one after the other, because the switch holds for the whole process. They do not run beside the tests on a real model, because loading a model sets the switch too.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["OIU_TEST_MODEL"] == nil))
struct Int8ProductTests {
    /// A product that runs in several passes of rows holds the same bits as its blocks of rows on their own.
    @Test(arguments: [false, true]) func largeProductsInPassesEqualTheirRows(int8: Bool) {
        defer { oiu_set_mlx_int8_products(false) }
        // Input of 6,656 values per row fills a pass after 448 rows in 16-bit and after 896 rows with INT8, so 1,000 rows need three passes or two.
        // MLX splits products with fewer outputs along their input, which rounds differently.
        let weight = MLXRandom.normal([4_096, 6_656], key: MLXRandom.key(1)).asType(.bfloat16)
        let (quantizedWeight, scales, biases) = MLX.quantized(weight, groupSize: 64, bits: 4)
        let input = MLXRandom.normal([1_000, 6_656], key: MLXRandom.key(2)).asType(.bfloat16)
        /// Multiplies some rows of the input by the weight.
        func product(_ rows: Range<Int>) -> MLXArray {
            let result = quantizedMM(
                input[rows], quantizedWeight, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 4)
            eval(result)
            return result
        }
        oiu_set_mlx_int8_products(false)
        let sixteenBit = product(0..<1_000)
        oiu_set_mlx_int8_products(int8)
        let whole = product(0..<1_000)
        let blocks = concatenated([product(0..<320), product(320..<640), product(640..<1_000)])
        #expect(arrayEqual(whole, blocks).item(Bool.self))
        #if !OIU_REQUIRED_PATCHES_ONLY
            #expect(arrayEqual(whole, sixteenBit).item(Bool.self) != (int8 && TensorUnits.isAvailable))
        #endif
    }

    /// MLX's INT8 path follows the switch, stays close to the 16-bit product, and leaves steps of a few
    /// tokens and small weights alone.
    @Test func denseInt8ProductsFollowTheSwitch() {
        defer { oiu_set_mlx_int8_products(false) }
        /// Multiplies `rows` rows of fixed input by a fixed weight, with the INT8 path on or off.
        func product(rows: Int, outputs: Int = 4_096, int8: Bool) -> MLXArray {
            oiu_set_mlx_int8_products(int8)
            let weight = MLXRandom.normal([outputs, 1_024], key: MLXRandom.key(1)).asType(.bfloat16)
            let (quantizedWeight, scales, biases) = MLX.quantized(weight, groupSize: 64, bits: 4)
            let input = MLXRandom.normal([rows, 1_024], key: MLXRandom.key(2)).asType(.bfloat16)
            let result = quantizedMM(
                input, quantizedWeight, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 4
            ).asType(.float32)
            eval(result)
            return result
        }
        let reference = product(rows: 512, int8: false)
        let rounded = product(rows: 512, int8: true)
        let error = (sqrt(square(rounded - reference).mean()) / sqrt(square(reference).mean())).item(Float.self)
        #expect(error < 0.02)
        #if !OIU_REQUIRED_PATCHES_ONLY
            #expect((error > 0) == TensorUnits.isAvailable)
        #endif
        #expect(arrayEqual(product(rows: 16, int8: true), product(rows: 16, int8: false)).item(Bool.self))
        // Just below the size that gains, and far above the number of rows that the path needs.
        #expect(
            arrayEqual(
                product(rows: 2_048, outputs: 4_032, int8: true), product(rows: 2_048, outputs: 4_032, int8: false)
            ).item(Bool.self))
    }
}
