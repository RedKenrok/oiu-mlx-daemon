import Foundation
import Testing

@testable import OIUConfig

/// Tests how settings read and show sizes and times, and what they answer to an older name.
struct SizeAndTimeSettingTests {
    /// The settings that hold a size, each with a way to read it.
    private static let sizes: [(key: String, read: @Sendable (Configuration) -> ByteSize?)] = [
        ("disk_cache", { $0.diskCache }), ("memory_cache", { $0.memoryCache }),
        (
            "expert_memory",
            { configuration in
                guard case .atMost(let size) = configuration.expertMemory else { return nil }
                return size
            }
        ),
    ]

    /// The settings that hold a time, each with a way to read it.
    private static let times: [(key: String, read: @Sendable (Configuration) -> TimeSpan)] = [
        ("exit_after", { $0.exitAfter }), ("unload_after", { $0.unloadAfter }), ("keep_warm", { $0.keepWarm }),
    ]

    /// Forms of a size as TOML holds them, with the bytes and the form that oiu shows.
    private static let sizeForms: [(toml: String, bytes: Int, shown: String)] = [
        ("5", 5_000_000_000, "5GB"), ("4.5", 4_500_000_000, "4.5GB"), ("\"5\"", 5_000_000_000, "5GB"),
        ("\"32GB\"", 32_000_000_000, "32GB"), ("\"32 gb\"", 32_000_000_000, "32GB"),
        ("\"1.5Gb\"", 1_500_000_000, "1.5GB"), ("\"512MB\"", 512_000_000, "512MB"),
        ("\"0.5GB\"", 500_000_000, "500MB"), ("\"2048 mb\"", 2_048_000_000, "2.048GB"),
    ]

    /// Forms of a time as TOML holds them, with the seconds and the form that oiu shows.
    private static let timeForms: [(toml: String, seconds: Int, shown: String)] = [
        ("90", 90, "90s"), ("\"90\"", 90, "90s"), ("\"90s\"", 90, "90s"), ("\"5m\"", 300, "5m"), ("\"5 M\"", 300, "5m"),
        ("\"120s\"", 120, "2m"), ("\"1H\"", 3600, "1h"), ("\"90m\"", 5400, "90m"),
    ]

    /// Creates a directory with one checkpoint, `Model`, and passes the path of its settings file.
    private static func withSettingsFile(_ body: (_ root: URL, _ file: URL) throws -> Void) throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-units-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try LazyModelTests.makeCheckpoint(in: root, name: "Model")
        try body(root, root.appendingPathComponent("config.toml"))
    }

    /// The message of the error that `body` throws, or an empty text when it throws none.
    private static func message(_ body: () throws -> Void) -> String {
        do {
            try body()
            return ""
        } catch {
            return "\(error)"
        }
    }

    /// Checks one form of a value in the file, as a flag, in the table of a model and through `oiu settings set`.
    private static func check<Value: Equatable>(
        _ key: String, toml: String, value: Value, shown: String, read: (Configuration) -> Value?
    ) throws {
        try withSettingsFile { root, file in
            let directory = "models_directory = \"\(root.path)\"\n"
            // `unload_after` may not be longer than `exit_after`.
            let base = key == "unload_after" ? directory + "exit_after = \"2h\"\n" : directory
            try Data((base + "\(key) = \(toml)\n").utf8).write(to: file)
            #expect(
                read(try Configuration.load(arguments: ["--config", file.path])) == value, "file: \(key) = \(toml)")
            let row = try Settings(explicit: file.path).report(key: key, describe: false).first
            #expect(row?["value"] as? String == shown, "file: \(key) = \(toml)")

            let text = toml.replacingOccurrences(of: "\"", with: "")
            let flag = "--" + key.replacingOccurrences(of: "_", with: "-")
            try Data(base.utf8).write(to: file)
            #expect(
                read(try Configuration.load(arguments: ["--config", file.path, flag, text])) == value, "\(flag) \(text)"
            )

            try Settings.edit(file: file, arguments: [key, text], unset: false)
            #expect(
                try String(contentsOf: file, encoding: .utf8).contains("\(key) = \"\(shown)\""), "set \(key) \(text)")
            #expect(read(try Configuration.load(arguments: ["--config", file.path])) == value, "set \(key) \(text)")

            guard SettingDescriptor.knownProfileKeys.contains(key) else { return }
            try Data((base + "[models.\"Model\"]\n\(key) = \(toml)\n").utf8).write(to: file)
            let catalog = try ModelCatalog(Configuration.load(arguments: ["--config", file.path]))
            #expect(try read(#require(catalog.model(named: "Model"))) == value, "models: \(key) = \(toml)")
            let profileRow = try Settings(explicit: file.path).report(key: "models.Model.\(key)", describe: false).first
            #expect(profileRow?["value"] as? String == shown, "models: \(key) = \(toml)")
        }
    }

    /// Every form of a size means the same in each place, and is shown with its unit.
    @Test func readsSizesInEveryPlace() throws {
        for (key, read) in Self.sizes {
            for form in Self.sizeForms {
                try Self.check(key, toml: form.toml, value: ByteSize(bytes: form.bytes), shown: form.shown, read: read)
            }
        }
    }

    /// Every form of a time means the same in each place, and is shown in its largest whole unit.
    @Test func readsTimesInEveryPlace() throws {
        for (key, read) in Self.times {
            for form in Self.timeForms {
                try Self.check(
                    key, toml: form.toml, value: TimeSpan(seconds: form.seconds), shown: form.shown, read: read)
            }
        }
    }

    /// What oiu shows reads back as the same value, also with many decimals.
    @Test func shownValuesReadBack() {
        for bytes in [0, 1, 1_500_000, 999_999_999, 1_000_000_001, 2_048_000_000, 1 << 40] {
            let size = ByteSize(bytes: bytes)
            #expect(ByteSize(size.description) == size, "\(size)")
        }
        for seconds in [0, 1, 59, 60, 61, 3599, 3600, 3660, 86_400] {
            let time = TimeSpan(seconds: seconds)
            #expect(TimeSpan(time.description) == time, "\(time)")
        }
        #expect(ByteSize(bytes: 1_050_000_000).description == "1.05GB")
        #expect(ByteSize.zero.description == "0GB")
        #expect(TimeSpan.zero.description == "0s")
    }

    /// Values that are negative, infinite, too large or in an unknown unit are refused everywhere.
    @Test func refusesOtherValues() throws {
        for text in ["-1", "-1GB", "inf", "nan", "1e300", "0x10", "10000000GB", "5TB", "5GiB", "5G", "GB", "", "1,5GB"]
        {
            #expect(ByteSize(text) == nil, "\(text)")
        }
        for text in [
            "-1", "-5m", "inf", "1.5h", "1e3", "99999999999999999999", "9223372037", "2562048h", "5d", "1h30m", "",
        ] {
            #expect(TimeSpan(text) == nil, "\(text)")
        }
        let bad = Self.sizes.map { ($0.key, "-1") } + Self.times.map { ($0.key, "1.5h") } + [("expert_memory", "0MB")]
        for (key, text) in bad {
            #expect(throws: ConfigurationError.self, "\(key)") {
                try Configuration.resolve(values: [key: text], flags: [:])
            }
            #expect(throws: ConfigurationError.self, "\(key)") {
                try Configuration.resolve(values: [:], flags: [key: text])
            }
            try Self.withSettingsFile { _, file in
                #expect(throws: ConfigurationError.self, "\(key)") {
                    try Settings.edit(file: file, arguments: [key, text], unset: false)
                }
            }
        }
    }

    /// 0 turns these settings off, with and without a unit.
    @Test func zeroTurnsSettingsOff() throws {
        for (key, text) in [("disk_cache", "0"), ("memory_cache", "0MB"), ("unload_after", "0"), ("keep_warm", "0m")] {
            let configuration = try Configuration.resolve(values: [key: text], flags: [:])
            for (name, read) in Self.sizes where name == key { #expect(read(configuration) == .zero, "\(key)") }
            for (name, read) in Self.times where name == key { #expect(read(configuration) == .zero, "\(key)") }
        }
    }

    /// `exit_after` is at least 10 seconds and at least `unload_after`, and a short one lowers the default of `unload_after`.
    @Test func exitAfterIsTheLongerTime() throws {
        #expect(
            try Configuration.resolve(values: ["exit_after": "1m"], flags: [:]).unloadAfter == TimeSpan(seconds: 60))
        #expect(
            Self.message { _ = try Configuration.resolve(values: ["exit_after": "9s"], flags: [:]) }.contains("10s"))
        let tooShort = Self.message {
            _ = try Configuration.resolve(values: ["exit_after": "1m", "unload_after": "90s"], flags: [:])
        }
        #expect(tooShort == "exit_after (1m) must be at least unload_after (90s)")
    }

    /// A size or a time without its quotes gives the right form in the error.
    @Test func showsTheQuotesThatAreMissing() throws {
        try Self.withSettingsFile { _, file in
            for (line, fix) in [
                ("disk_cache = 32gb", #"disk_cache = "32GB""#),
                ("memory_cache = 1.5 GB # room", #"memory_cache = "1.5GB""#),
                ("exit_after = 10m", #"exit_after = "10m""#),
            ] {
                try Data("model = \"/m\"\n\(line)\n".utf8).write(to: file)
                let message = Self.message { _ = try Configuration.load(arguments: ["--config", file.path]) }
                #expect(message.hasSuffix("a value with a unit needs quotes: \(fix)"), "\(message)")
            }
        }
    }

    /// Every older name is refused in each place, and the error gives the new name.
    @Test func refusesOlderNames() throws {
        let names = [
            "ssd_cache_gb": "disk_cache", "cache_memory_mb": "memory_cache", "expert_memory_gb": "expert_memory",
            "idle_seconds": "exit_after", "model_idle_seconds": "unload_after", "keep_warm_seconds": "keep_warm",
        ]
        for (old, new) in names {
            #expect(!SettingDescriptor.knownFileKeys.contains(old))
            let inFile = Self.message { _ = try Configuration.resolve(values: [old: 20], flags: [:]) }
            #expect(inFile.hasPrefix("\(old) is now called \(new),"), "\(inFile)")
            let flag = "--" + old.replacingOccurrences(of: "_", with: "-")
            let newFlag = "--" + new.replacingOccurrences(of: "_", with: "-")
            let asFlag = Self.message {
                _ = try Configuration.load(arguments: ["--config", "/nonexistent", flag, "20"])
            }
            #expect(asFlag.hasPrefix("\(flag) is now called \(newFlag),"), "\(asFlag)")
            let inTable = Self.message {
                _ = try Configuration.resolve(values: ["models": ["Qwen3.5": [old: 20]]], flags: [:])
            }
            #expect(inTable.hasPrefix("models.Qwen3.5.\(old) is now called models.Qwen3.5.\(new),"), "\(inTable)")
            try Self.withSettingsFile { _, file in
                for key in [old, "models.Qwen3.5.\(old)"] {
                    let expected = "\(key) is now called \(key.replacingOccurrences(of: old, with: new)),"
                    let set = Self.message { try Settings.edit(file: file, arguments: [key, "20"], unset: false) }
                    #expect(set.hasPrefix(expected), "\(set)")
                    let get = Self.message { _ = try Settings(explicit: file.path).report(key: key, describe: false) }
                    #expect(get.hasPrefix(expected), "\(get)")
                }
            }
        }
    }

    /// The older values of `embedding_storage` are refused in each place, and the error gives the new value.
    @Test func refusesOlderValuesOfEmbeddingStorage() throws {
        for (old, new) in [("backed", "file"), ("resident", "memory")] {
            let expected = "the value \(old) of embedding_storage is now called \(new)"
            #expect(
                Self.message { _ = try Configuration.resolve(values: ["embedding_storage": old], flags: [:]) }
                    == expected)
            #expect(
                Self.message { _ = try Configuration.resolve(values: [:], flags: ["embedding_storage": old]) }
                    == expected)
            try Self.withSettingsFile { root, file in
                let key = "models.Model.embedding_storage"
                let set = Self.message { try Settings.edit(file: file, arguments: [key, old], unset: false) }
                #expect(set == "the value \(old) of \(key) is now called \(new)")
                let text = "models_directory = \"\(root.path)\"\n[models.\"Model\"]\nembedding_storage = \"\(old)\"\n"
                try Data(text.utf8).write(to: file)
                let inTable = Self.message {
                    _ = try ModelCatalog(Configuration.load(arguments: ["--config", file.path]))
                }
                #expect(inTable == "the value \(old) of \(key) is now called \(new)")
            }
        }
    }

    /// Another spelling of the same value is no change, so a reload does not restart the daemon for it.
    @Test func anotherSpellingIsNoChange() throws {
        /// The names of the settings that change between two tables of one model.
        func changes(from old: [String: Any], to new: [String: Any]) throws -> [String] {
            let (immediate, restart, reinstall) = Configuration.classifyChanges(
                from: try Configuration.resolve(values: ["models": ["Model": old]], flags: [:]),
                to: try Configuration.resolve(values: ["models": ["Model": new]], flags: [:]))
            return immediate + restart + reinstall
        }
        #expect(
            try changes(
                from: ["expert_memory": 4.5, "keep_warm": 300], to: ["expert_memory": "4500MB", "keep_warm": "5m"]
            ).isEmpty)
        #expect(
            try changes(from: ["expert_memory": 4.5], to: ["expert_memory": "5GB"]) == ["models.Model.expert_memory"])
    }

    /// A memory cache that is larger than the memory of the Mac gives a warning with both sizes.
    @Test func warnsAboutAMemoryCacheLargerThanTheMac() throws {
        try Self.withSettingsFile { root, _ in
            let catalog = try ModelCatalog(
                Configuration.resolve(values: ["models_directory": root.path, "memory_cache": "20GB"], flags: [:]))
            #expect(catalog.memoryCacheWarnings(totalMemory: 32_000_000_000).isEmpty)
            #expect(
                catalog.memoryCacheWarnings(totalMemory: 16_000_000_000)
                    == ["memory_cache (20GB) for Model is larger than the memory of this Mac (16.0 GB)"])
        }
    }
}
