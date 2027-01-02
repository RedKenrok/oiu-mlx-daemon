import Foundation
import Testing

@testable import OIUConfig

/// Makes small fake entries of the Hugging Face cache and plain checkpoint folders in a temporary folder.
private struct FakeCache {
    /// The folder that stands for the cache.
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-cache-\(UUID().uuidString)")
    /// The files of a complete checkpoint with one weight file.
    static let wholeModel = ["config.json", "tokenizer.json", "model.safetensors"]

    /// Creates the empty folder.
    init() throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    /// Deletes everything.
    func remove() { try? FileManager.default.removeItem(at: root) }

    /// Writes a plain checkpoint folder.
    func addFolder(_ name: String, files: [String] = wholeModel, type: String = "llama") throws {
        let folder = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for file in files { try Self.contents(of: file, type: type).write(to: folder.appendingPathComponent(file)) }
    }

    /// Adds a snapshot to the cache entry of `repository`, with links to its blobs as the Hugging Face tools write them. `changed` is its age order.
    @discardableResult
    func addSnapshot(
        _ repository: String, commit: String = "aaaa", files: [String] = wholeModel, type: String = "llama",
        isMain: Bool = true, changed: Int = 0
    ) throws -> URL {
        let manager = FileManager.default
        let entry = root.appendingPathComponent(
            "models--" + repository.replacingOccurrences(of: "/", with: "--"))
        let snapshot = entry.appendingPathComponent("snapshots/\(commit)")
        for folder in ["blobs", "refs", "snapshots/\(commit)"] {
            try manager.createDirectory(
                at: entry.appendingPathComponent(folder), withIntermediateDirectories: true)
        }
        for file in files {
            let blob = "\(commit)-\(file.replacingOccurrences(of: "/", with: "-"))"
            try Self.contents(of: file, type: type).write(to: entry.appendingPathComponent("blobs/\(blob)"))
            try manager.createSymbolicLink(
                atPath: snapshot.appendingPathComponent(file).path, withDestinationPath: "../../blobs/\(blob)")
        }
        if isMain { try Data("\(commit)\n".utf8).write(to: entry.appendingPathComponent("refs/main")) }
        try manager.setAttributes(
            [.modificationDate: Date(timeIntervalSince1970: 1_000_000 + Double(changed))], ofItemAtPath: snapshot.path)
        return snapshot
    }

    /// The contents of a fake file. The index names two weight files.
    private static func contents(of file: String, type: String) -> Data {
        switch file {
        case "config.json": Data(#"{"model_type":"\#(type)"}"#.utf8)
        case "model.safetensors.index.json":
            Data(#"{"weight_map":{"a":"first.safetensors","b":"second.safetensors"}}"#.utf8)
        default: Data("{}".utf8)
        }
    }

    /// The reason for skipping by full name, with an empty text for a model that oiu can serve.
    func reasons() throws -> [String: String] {
        let found = try ModelDiscovery.models(in: root.path)
        return Dictionary(uniqueKeysWithValues: found.map { ($0.name.fullName, $0.skipReason ?? "") })
    }

    /// The catalog with `settings` as extra lines of the settings file.
    func catalog(_ settings: String = "") throws -> ModelCatalog {
        try ModelCatalog(configuration(settings))
    }

    /// The configuration with `settings` as extra lines of the settings file, in place of `models_directory` when they select a model.
    func configuration(_ settings: String = "", flags: [String: String] = [:]) throws -> Configuration {
        try Configuration.resolve(
            values: Configuration.parseTOML("models_directory = \"\(root.path)\"\n" + settings), flags: flags)
    }
}

/// Checks which version of a cache entry oiu uses, and which entries it leaves out.
@Suite struct ModelDiscoveryTests {
    /// Entries with only references, files of other programs and hidden folders are no models and need no reason.
    @Test func findsEntriesAndFolders() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        try cache.addSnapshot("owner/Complete")
        try cache.addSnapshot("gpt-old")
        try cache.addFolder("Plain")
        try cache.addFolder("datasets--owner--Data", files: ["README.md"])
        try cache.addFolder(".locks")
        try cache.addFolder("models--owner--Empty/refs", files: ["main"])
        #expect(try cache.reasons() == ["owner/Complete": "", "gpt-old": "", "Plain": ""])
    }

    /// A model that misses a file must not load, and the reason says what is wrong.
    @Test func explainsWhatItSkips() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        let common = ["config.json", "tokenizer.json"]
        let index = common + ["model.safetensors.index.json"]
        try cache.addSnapshot("a/IndexWhole", files: index + ["first.safetensors", "second.safetensors"])
        try cache.addSnapshot("a/IndexPart", files: index + ["first.safetensors"])
        try cache.addSnapshot("a/NumbersWhole", files: common + (1...2).map { "model-0000\($0)-of-00002.safetensors" })
        try cache.addSnapshot("a/NumbersPart", files: common + ["model-00002-of-00002.safetensors"])
        try cache.addSnapshot("a/NoWeights", files: common)
        try cache.addSnapshot("a/NoTokenizer", files: ["config.json", "model.safetensors"])
        try cache.addSnapshot("a/Speech", type: "whisper")
        try cache.addSnapshot("a/Images", files: ["model_index.json"])
        try cache.addFolder("FolderPart", files: common + ["model-00001-of-00002.safetensors"])
        // The index can come from the original model, and then names files that were never part of this one.
        try cache.addSnapshot("a/OldIndexOneFile", files: index + ["model.safetensors"])
        let series = (1...2).map { "model-0000\($0)-of-00002.safetensors" }
        try cache.addSnapshot("a/OldIndexSeries", files: index + series)
        try cache.addSnapshot("a/OldIndexPart", files: index + [series[0]])
        try cache.addFolder("OldIndexFolder", files: index + ["model.safetensors"])
        let busy = try cache.addSnapshot("a/OldIndexBusy", files: index + ["model.safetensors"])
        #expect(ModelCatalog.isCheckpoint(busy))
        try Data().write(
            to: busy.deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("blobs/bbbb.incomplete"))
        // `model` can hold the path of a snapshot, which follows the same rule.
        #expect(!ModelCatalog.isCheckpoint(busy))
        let broken = try cache.addSnapshot("a/BrokenLink")
        try FileManager.default.removeItem(
            at: broken.deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("blobs/aaaa-model.safetensors"))
        let running = try cache.addSnapshot("a/Running", files: ["config.json"])
        try Data().write(
            to: running.deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("blobs/bbbb.incomplete"))
        #expect(
            try cache.reasons() == [
                "a/IndexWhole": "", "a/IndexPart": "incomplete download", "a/NumbersWhole": "",
                "a/NumbersPart": "incomplete download", "a/NoWeights": "no safetensors weights",
                "a/NoTokenizer": "no supported tokenizer", "a/Speech": "unsupported model type whisper",
                "a/Images": "unsupported model type", "FolderPart": "incomplete download",
                "a/BrokenLink": "incomplete download", "a/Running": "incomplete download",
                "a/OldIndexOneFile": "", "a/OldIndexSeries": "", "a/OldIndexPart": "incomplete download",
                "OldIndexFolder": "", "a/OldIndexBusy": "incomplete download",
            ])
    }

    /// `refs/main` decides, but an update that is not complete yet does not hide the version that works.
    @Test func choosesTheSnapshot() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        /// The commit that discovery uses.
        func commit() throws -> String? {
            try ModelDiscovery.models(in: cache.root.path).first.map {
                URL(fileURLWithPath: $0.path).lastPathComponent
            }
        }
        try cache.addSnapshot("a/Model", commit: "aaaa", isMain: false, changed: 1)
        #expect(try commit() == "aaaa", "A download with --revision has no refs/main.")
        try cache.addSnapshot("a/Model", commit: "bbbb", isMain: false, changed: 2)
        #expect(try commit() == "bbbb")
        try cache.addSnapshot("a/Model", commit: "cccc", files: ["config.json"], changed: 3)
        #expect(try commit() == "bbbb")
        try cache.addSnapshot("a/Model", commit: "dddd", changed: 0)
        #expect(try commit() == "dddd")
    }

    /// The Hugging Face tools link unchanged weights at once, so a new version can have all its weights before its template. Until the small files are there, the version in use stays.
    @Test func aVersionWithoutItsSmallFilesWaits() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        let small = ["chat_template.jinja", "tokenizer_config.json", "generation_config.json"]
        let first = try cache.addSnapshot("a/Model", commit: "aaaa", files: FakeCache.wholeModel + small)
        for name in ["", "model = \"a/Model\""] {
            let second = try cache.addSnapshot("a/Model", commit: "bbbb", changed: 1)
            let started = try ModelCatalog(cache.configuration(name), replacing: nil)
            // Nothing is unfinished, so a new daemon takes the new version: its publisher may have removed the files.
            #expect(started.models.map(\.model) == [second.path])
            #expect(started.warnings.isEmpty)

            let blobs = second.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("blobs")
            let unfinished = blobs.appendingPathComponent("cccc.incomplete")
            try Data().write(to: unfinished)
            let running = try cache.catalog(name)
            #expect(running.models.map(\.model) == [first.path])
            #expect(running.warnings.first?.contains("a/Model stays at version aaaa") == true)
            #expect(running.warnings.first?.contains("bbbb has no chat_template.jinja") == true)
            // A daemon that already uses the new version does not go back to the old one.
            #expect(
                try ModelCatalog(cache.configuration(name), replacing: started).models.map(\.model) == [second.path])

            // Between two files, no download is visible. The running daemon still waits for the last file.
            try FileManager.default.removeItem(at: unfinished)
            for file in small {
                let waiting = try ModelCatalog(cache.configuration(name), replacing: running)
                #expect(waiting.models.map(\.model) == [first.path], "\(file)")
                try Data("{}".utf8).write(to: second.appendingPathComponent(file))
            }
            let complete = try ModelCatalog(cache.configuration(name), replacing: running)
            #expect(complete.models.map(\.model) == [second.path])
            #expect(complete.warnings.isEmpty)
            try FileManager.default.removeItem(at: second)
        }
    }

    /// A publisher can move the template to another file. The new `tokenizer_config.json` then arrives without it, and the version has no template until the other file is there.
    @Test func aMovedTemplateIsWaitedFor() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        let files = FakeCache.wholeModel + ["tokenizer_config.json"]
        let first = try cache.addSnapshot("a/Model", commit: "aaaa", files: files)
        let configuration = first.appendingPathComponent("tokenizer_config.json")
        try FileManager.default.removeItem(at: configuration)
        try Data(#"{"chat_template":"text"}"#.utf8).write(to: configuration)
        let running = try cache.catalog()
        let second = try cache.addSnapshot("a/Model", commit: "bbbb", files: files, changed: 1)
        let waiting = try ModelCatalog(cache.configuration(), replacing: running)
        #expect(waiting.models.map(\.model) == [first.path])
        #expect(waiting.warnings.first?.contains("has no chat template") == true)
        try Data("text".utf8).write(to: second.appendingPathComponent("chat_template.jinja"))
        #expect(
            try ModelCatalog(cache.configuration(), replacing: running).models.map(\.model) == [second.path])
    }

    /// A draft model that the settings name follows the same rule as the model itself.
    @Test func aDraftModelWaitsToo() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        try cache.addSnapshot("a/Model")
        let weights = ["config.json", "model.safetensors"]
        let first = try cache.addSnapshot(
            "a/Draft", commit: "aaaa", files: weights + ["tokenizer_config.json"], type: "draft")
        let settings = "[models.\"a/Model\"]\ndraft_model = \"a/Draft\""
        let running = try cache.catalog(settings)
        try cache.addSnapshot("a/Draft", commit: "bbbb", files: weights, type: "draft", changed: 1)
        let waiting = try ModelCatalog(cache.configuration(settings), replacing: running)
        #expect(waiting.models.map(\.draftModel) == [first.path])
        #expect(waiting.warnings.first?.contains("a/Draft stays at version aaaa") == true)
    }

    /// The name comes from the cache entry, because the path of a snapshot ends in a commit.
    @Test func readsNamesFromPathsAndSettings() {
        let snapshot = "/cache/models--owner--Some-Model/snapshots/0123abcd"
        #expect(CheckpointName(path: snapshot).fullName == "owner/Some-Model")
        #expect(CheckpointName(path: "/models/Some-Model/").fullName == "Some-Model")
        #expect(CheckpointName(setting: "owner/Model.1")?.fullName == "owner/Model.1")
        for path in [
            "/owner/Model", "~/Model", "./Model", "../Model", ".hidden/Model", "Model", "a/b/c", "a/", "a b/c",
        ] {
            #expect(CheckpointName(setting: path) == nil, "\(path)")
        }
    }
}

/// Checks the names and the settings tables of models that share a folder.
@Suite struct ModelNamesTests {
    /// The short name is listed while one owner has it, and the full names take over with a second owner.
    @Test func listsTheShortestClearName() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        try cache.addSnapshot("First/Model")
        var catalog = try cache.catalog()
        #expect(catalog.models.map(\.resolvedModelID) == ["Model"])
        #expect(catalog.models[0].acceptedNames == ["Model", "model", "First/Model", "first/model"])

        try cache.addSnapshot("Second/Model")
        catalog = try cache.catalog()
        #expect(catalog.models.map(\.resolvedModelID) == ["First/Model", "Second/Model"])
        #expect(catalog.model(named: "second/model")?.name.owner == "Second")
        #expect(catalog.model(named: "Model") == nil)
        #expect(catalog.ambiguousNames["model"] == ["First/Model", "Second/Model"])
        let error = #expect(throws: ConfigurationError.self) { try catalog.requiredModel(named: "Model") }
        #expect(error?.message.contains("First/Model, Second/Model") == true)

        try cache.addFolder("Model")
        catalog = try cache.catalog()
        #expect(catalog.models.map(\.resolvedModelID) == ["First/Model", "Model", "Second/Model"])
        #expect(catalog.model(named: "Model")?.name.owner == nil)
    }

    /// An alias replaces the listed name, and a download that has the same name does not stop the daemon.
    @Test func aliasesWinFromDownloads() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        try cache.addSnapshot("a/Large")
        try cache.addSnapshot("b/coder")
        let catalog = try cache.catalog("[models.\"a/Large\"]\nmodel_id = \"coder\"")
        #expect(catalog.models.map(\.resolvedModelID) == ["coder", "b/coder"])
        #expect(catalog.models[0].acceptedNames == ["coder", "Large", "large", "a/Large", "a/large"])
        #expect(catalog.model(named: "coder")?.name.fullName == "a/Large")
    }

    /// A table applies by its short or full name, and the full name wins when the file has both.
    @Test func tablesAcceptBothNames() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        try cache.addSnapshot("a/Model")
        let short = "[models.Model]\ncontext_window = 1000\nmax_output_tokens = 100\n"
        let full = "[models.\"a/Model\"]\ncontext_window = 2000\n"
        var model = try #require(try cache.catalog(short).models.first)
        #expect(model.contextWindow == 1000)
        #expect(model.settingsName == "Model")
        model = try #require(try cache.catalog(short + full).models.first)
        #expect((model.contextWindow, model.maxOutputTokens) == (2000, 100))
        #expect(model.settingsName == "a/Model")
        #expect(try cache.catalog().models.first?.settingsName == "a/Model")
    }

    /// The cache can change at any time, so a table without a model gives a warning instead of an error.
    @Test func reportsTablesThatDoNotApply() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        try cache.addSnapshot("a/Model")
        try cache.addSnapshot("b/Model")
        try cache.addSnapshot("a/Speech", type: "whisper")
        let settings =
            "[models.Model]\ncontext_window = 1000\n[models.Gone]\npreload = true\n[models.Speech]\npreload = true\n"
        let catalog = try cache.catalog(settings)
        #expect(catalog.models.allSatisfy { $0.contextWindow != 1000 })
        #expect(catalog.unappliedTables["Model"]?.contains("a/Model and b/Model") == true)
        #expect(catalog.unappliedTables["Gone"] == "no model has this name")
        #expect(catalog.unappliedTables["Speech"]?.contains("unsupported model type whisper") == true)
        #expect(catalog.warnings.count == 3)

        // With one of the two owners off, the short name belongs to the other.
        let one = try cache.catalog("[models.Model]\ncontext_window = 1000\n[models.\"a/Model\"]\nenabled = false")
        #expect(one.models.map(\.resolvedModelID) == ["Model"])
        #expect(one.models.map(\.contextWindow) == [1000])
        #expect(one.models.map(\.name.fullName) == ["b/Model"])
    }

    /// `model` and `draft_model` accept the name of a cache entry, and look it up in `models_directory`.
    @Test func settingsNameCacheEntries() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        let snapshot = try cache.addSnapshot("a/Model")
        let draft = try cache.addSnapshot("a/Draft", files: ["config.json", "model.safetensors"], type: "draft")
        let settings = "model = \"a/Model\"\n[models.\"a/Model\"]\ndraft_model = \"a/Draft\""
        for catalog in [
            try cache.catalog(settings),
            try ModelCatalog(
                cache.configuration("[models.\"a/Model\"]\ndraft_model = \"a/Draft\"", flags: ["model": "a/Model"])),
        ] {
            #expect(catalog.models.map(\.model) == [snapshot.path])
            #expect(catalog.models.map(\.resolvedModelID) == ["Model"])
            #expect(catalog.models.map(\.draftModel) == [draft.path])
        }
        #expect(throws: ConfigurationError.self) { try cache.catalog("model = \"a/Gone\"") }
        // A draft model only makes the answers faster, so the daemon starts without it.
        let without = try cache.catalog("[models.Model]\ndraft_model = \"a/Gone\"")
        #expect(without.models.map(\.draftModel) == [nil])
        #expect(without.warnings.first?.contains("draft_model") == true)
    }

    /// A model name in another case finds the same cache entry, and the model keeps the name from the disk. Otherwise its table and its calibration record are not found.
    @Test func settingsNameCacheEntriesInAnotherCase() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        let snapshot = try cache.addSnapshot("Owner/Model")
        let catalog = try cache.catalog("model = \"owner/model\"\n[models.\"Owner/Model\"]\ncontext_window = 1000")
        let model = try #require(catalog.models.first)
        #expect(model.model == snapshot.path)
        #expect(model.name.fullName == "Owner/Model")
        #expect(model.contextWindow == 1000)
    }

    /// A table for a model that is off says so. A table that only turns a model off needs no warning when the model is skipped or off already.
    @Test func explainsTablesOfModelsThatAreOff() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        try cache.addSnapshot("a/Model")
        try cache.addSnapshot("a/Other")
        try cache.addSnapshot("a/Speech", type: "whisper")
        let off = "[models.\"a/Model\"]\nenabled = false\n[models.Speech]\nenabled = false\n"
        let catalog = try cache.catalog(off + "[models.Model]\ncontext_window = 1000")
        #expect(catalog.unappliedTables == ["Model": "enabled = false turns off a/Model"])
        #expect(try cache.catalog(off + "[models.Model]\nenabled = false").warnings.isEmpty)
    }

    /// With a table under each name, `oiu settings` names the table that holds the value, because `unset` works on that one.
    @Test func showsTheTableOfEachSetting() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        try cache.addSnapshot("a/Model")
        let file = cache.root.appendingPathComponent("config.toml")
        try Data(
            """
            models_directory = "\(cache.root.path)"
            [models.Model]
            context_window = 1000
            max_output_tokens = 100
            [models."a/Model"]
            context_window = 2000
            """.utf8
        ).write(to: file)
        let settings = try Settings(explicit: file.path)
        /// The table in the source of `key`.
        func source(_ key: String) throws -> String? {
            try settings.report(key: "models.a/Model.\(key)", describe: false).first?["source"] as? String
        }
        #expect(try source("context_window")?.hasSuffix("[models.\"a/Model\"]") == true)
        #expect(try source("max_output_tokens")?.hasSuffix("[models.\"Model\"]") == true)
    }

    /// `oiu settings` edits and shows a table whose name has a slash, and refuses a name that fits no model.
    @Test func editsSettingsByFullName() throws {
        let cache = try FakeCache()
        defer { cache.remove() }
        try cache.addSnapshot("a/Model.1")
        let file = cache.root.appendingPathComponent("config.toml")
        try Data("models_directory = \"\(cache.root.path)\"\n".utf8).write(to: file)
        for value in ["3000", "4000"] {
            try Settings.edit(file: file, arguments: ["models.a/Model.1.context_window", value], unset: false)
        }
        let text = try String(contentsOf: file, encoding: .utf8)
        #expect(text.components(separatedBy: "[models.\"a/Model.1\"]").count == 2)
        let settings = try Settings(explicit: file.path)
        for name in ["a/Model.1", "Model.1"] {
            let row = try settings.report(key: "models.\(name).context_window", describe: false).first
            #expect(row?["value"] as? Int == 4000)
        }
        #expect(throws: ConfigurationError.self) {
            try Settings.edit(file: file, arguments: ["models.a/Typo.context_window", "1"], unset: false)
        }
    }
}
