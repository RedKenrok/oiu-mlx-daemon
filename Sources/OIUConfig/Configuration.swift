import Foundation
import OIUProtocol
import TOMLDecoder

/// Controls whether lookup-only tables (such as Qwen4's n-gram table) stay in the checkpoint file or load into memory.
public enum EmbeddingStorageMode: String, Sendable, Equatable {
    case auto
    case file
    case memory
}

/// The daemon reads ~/.config/oiu/config.toml unless --config names another file. Flags take precedence.
public struct Configuration: Sendable {
    /// The directory with config.json, the weights and the tokenizer, or `OWNER/NAME` until `ModelCatalog` has looked that up in `searchDirectory`.
    public var model: String = ""
    public var modelsDirectory: String?
    /// The folder in which `OWNER/NAME` in `model` and `draft_model` is looked up. It is the `models_directory`, also when `model` selects one model of it.
    public var searchDirectory = HuggingFaceCache(environment: [:]).path
    /// Where `searchDirectory` comes from when no setting or flag names it, or nil otherwise.
    public var defaultCache: HuggingFaceCache?
    /// The name that discovery found. The path of a snapshot ends in a commit, so the name cannot always come from there.
    var checkpointName: CheckpointName?
    /// The `[models."NAME"]` table that applies to this checkpoint, or nil without one.
    var settingsTable: String?
    /// The table that each setting of this checkpoint comes from, by key, because the file can have one table under its short name and one under its full name.
    var settingsSources: [String: String] = [:]
    /// The name for clients without an alias, when it is not the short name.
    var listedName: String?
    /// The names that lead to this checkpoint when the catalog holds several, without those that another checkpoint has.
    var routedNames: [String]?
    /// What `ModelCatalog` could not apply to this model, for the log and `oiu doctor`.
    var warnings: [String] = []
    public var profiles: [String: [String: String]] = [:]
    /// An optional alias that /v1/models lists instead of the name of the checkpoint. Requests may still use the other names.
    public var modelID: String?
    /// An optional path to a Jinja chat template file for a checkpoint that ships no template.
    public var chatTemplate: String?
    /// An optional path to a separate MTP drafter checkpoint folder for this model.
    public var draftModel: String?
    /// The sampling temperature for requests that send none. When it is unset, the
    /// checkpoint's generation_config.json decides, and after that 0.7.
    public var temperature: Double?
    /// Where context_window and temperature came from, so `oiu settings` can explain
    /// the effective value: flag, file, profile, default, checkpoint or generation_config.json.
    public var sources: [String: String] = [:]
    /// The most tokens one request may use, prompt and answer together. uio
    /// keeps about 12k tokens free for its own reserves (a compaction summary,
    /// the answer and tool output), so a smaller window leaves it no room to work.
    /// The default depends on the Mac's memory (see `memoryDefaults`).
    public var contextWindow = Configuration.memoryDefaults(totalRAM: ProcessInfo.processInfo.physicalMemory)
        .contextWindow
    /// Default output token limit for requests that send no `max_tokens` or `max_output_tokens`.
    public var maxOutputTokens = 16_384
    /// Requests that may wait while another one runs.
    public var queueSize = 32
    public var socket = "~/run/oiu.sock"
    /// Tokens per forward pass while reading a prompt.
    /// The default depends on the Mac's memory (see `memoryDefaults`) and is at most `largeDensePrefillStepSize` for a large dense model.
    public var prefillStepSize = Configuration.memoryDefaults(totalRAM: ProcessInfo.processInfo.physicalMemory)
        .prefillStepSize
    /// Time without generation before a daemon that launchd started exits. launchd starts it again on the next connection. The daemon outlives its model, so this is at least `unloadAfter`.
    public var exitAfter = TimeSpan(seconds: 600)
    /// Holds the lock that keeps a second daemon from using the same caches.
    public var cacheDirectory = "~/Library/Caches/oiu"
    /// Memory for the prompt cache, besides the cache of the most recent request.
    /// The default depends on the Mac's memory (see `memoryDefaults`).
    public var memoryCache = Configuration.memoryDefaults(totalRAM: ProcessInfo.processInfo.physicalMemory)
        .memoryCache

    /// The context window, turn cache memory and prompt step that suit a Mac with `totalRAM` bytes.
    ///
    /// Below 32 GB the defaults suit an 8 GB Mac with a 4B model: the weights and the
    /// running request's own cache leave about 512 MB free. A 32 GB Mac runs Qwen4,
    /// whose 21 GB of weights leave room for a 65,536-token request (about 1.5 GB of
    /// attention cache) and 2 GB of older conversations, measured without swapping.
    /// Prompt steps of 2,048 tokens read Qwen4 prompts about a quarter faster than steps
    /// of 512, because the expert products get more rows per expert, at the same peak
    /// footprint. The memory check before each prompt still refuses what does not fit.
    static func memoryDefaults(totalRAM: UInt64) -> (contextWindow: Int, memoryCache: ByteSize, prefillStepSize: Int) {
        // macOS reports a little less than the nominal size on some Macs.
        if totalRAM >= 120 << 30 {
            return (65_536, .gigabytes(8), 2048)
        }
        if totalRAM >= 60 << 30 {
            return (65_536, .gigabytes(4), 2048)
        }
        if totalRAM >= 30 << 30 {
            return (65_536, .gigabytes(2), 2048)
        }
        return (32_768, .megabytes(512), 512)
    }
    /// The prompt step for large dense models, which gain little from longer steps and can lose speed with INT8. `ModelCatalog` applies it to models that `isLargeDenseModel` recognises.
    static let largeDensePrefillStepSize = 512
    /// The longest prompt step that the daemon chooses itself with `expert_memory`. Longer steps gain little more and need much more memory.
    public static let largestStreamingPrefillStepSize = 8192
    /// Tokens between extra snapshots while a long prompt is read. Each snapshot
    /// costs a copy of the layers that cannot be cut back (about 48 MiB for
    /// Qwen3.5-4B). 0 turns the extra snapshots off.
    public var snapshotInterval = 16_384
    /// Disk space for the prompt caches of all models in the cache directory, which survive an exit of the daemon. 0 turns the disk cache off, globally or for one model.
    public var diskCache = ByteSize.gigabytes(5)
    /// Writes every chat request body into `requests` in the cache directory, so a
    /// real conversation can be replayed for measurements. Off by default, because
    /// the files hold conversation content.
    public var recordRequests = false
    /// Every way to draft tokens. `mtp` drafts with the checkpoint's MTP head (multi-token prediction) or its separate draft model. `copy` drafts up to 15 tokens by copying from the conversation, when the end of the text repeats an earlier part of it, such as a file being edited.
    public static let allDraftingMethods = ["mtp", "copy"]
    /// The ways to draft tokens that are on. The model checks each draft in the same step as the token before it, so the answers stay the same, but decoding is faster.
    public var drafting = Configuration.allDraftingMethods
    /// Whether an MTP head or a draft model may draft tokens.
    public var mtp: Bool { drafting.contains("mtp") }
    /// Whether tokens may be drafted by copying from the conversation.
    public var copyDrafts: Bool { drafting.contains("copy") }
    /// The most tokens that are drafted per model step, from 1 to 15. An MTP head drafts at most 7, and chains each further draft on its own output, so it is accepted less often. Every drafted token makes the step that checks it longer. Above 1, the engine picks the number for each step from the acceptance and the step times so far. When it is not set, a draft model that writes a whole block at once drafts that whole block.
    public var mtpDrafts = 1
    /// Canonical list of Qwen4 prompt-step Metal kernels that can be toggled at run time.
    public static let allPromptKernels = [
        "hyper_connections", "experts", "attention", "gated_delta_net", "expert_tiles",
    ]

    /// Bit width of the KV caches of plain attention layers: 8 (affine), 16, or nil for `auto`. `ModelCatalog.configure` replaces nil by the number that `automaticKVBits` gives for the model.
    public var kvBits: Int?
    /// Bit width of the activations in the prompt steps of quantized models. 8 bits need a GPU with
    /// tensor units (M5 and newer), and cover the projections the model family names. They read long
    /// prompts faster but change the answers more than the other kernels, so 16 is the default.
    public var prefillBits = 16
    /// The prompt-step kernels that are on by default: all of them. The engine leaves out any
    /// kernel that is not faster than MLX on the Mac's GPU, unless the user names it (see
    /// `Engine.applyPromptKernels`): `attention` runs only on GPUs with tensor units by default.
    public static let defaultPromptKernels = allPromptKernels

    /// Qwen4 prompt-step Metal kernels enabled at run time.
    public var promptKernels: [String] = Configuration.defaultPromptKernels
    /// Controls whether lookup-only tables stay in the checkpoint file (`file`), load into memory (`memory`), or decide automatically (`auto`).
    public var embeddingStorage = EmbeddingStorageMode.auto
    /// The most memory for the routed experts of a mixture-of-experts model. The others are read from
    /// the checkpoint file when a step needs them.
    public var expertMemory = ExpertMemory.all
    /// Whether the experts of an MTP head leave memory together with those of the model. When false, all experts of the head stay in memory.
    public var mtpExpertStreaming = true
    /// Keeps MLX weight and cache buffers wired up to the GPU working set so macOS does not compress them between requests.
    public var wireMemory = true
    /// Time to keep the GPU awake after the last request so macOS does not unwire buffers. 0 disables keep-warm ticks.
    public var keepWarm = TimeSpan(seconds: 300)
    /// Whether keep-warm GPU ticks run while the Mac is powered by battery.
    public var keepWarmOnBattery = true
    /// Loads the model at startup instead of waiting for the first generation request.
    public var preload = false
    /// Time without generation before unloading model weights to free memory. 0 disables unloading.
    public var unloadAfter = TimeSpan(seconds: 300)
    /// How much memory pressure the daemon accepts before it refuses prompts or frees caches.
    public var memoryGuard = MemoryGuard.balanced
    public var tls: TLS?
    public var http: HTTP?

    /// The optional HTTPS listener for clients on this Mac or other devices.
    public struct TLS: Equatable, Sendable {
        public var address: String
        public var port: Int
        public var certificate: String
        public var key: String
        public var apiKeyFile: String
        public var bonjour: Bool = false

        /// Creates a TLS listener configuration.
        public init(
            address: String, port: Int, certificate: String, key: String, apiKeyFile: String, bonjour: Bool = false
        ) {
            self.address = address
            self.port = port
            self.certificate = certificate
            self.key = key
            self.apiKeyFile = apiKeyFile
            self.bonjour = bonjour
        }
    }

    /// The optional plain HTTP listener for clients that cannot speak TLS or Unix sockets.
    public struct HTTP: Equatable, Sendable {
        public var address: String
        public var port: Int
        public var apiKeyFile: String

        /// Whether this listener binds only loopback addresses and enforces the loopback Host check.
        public var isLoopbackOnly: Bool {
            NetworkAddressResolver.isLoopbackSpecification(address)
        }

        /// Creates a plain HTTP listener configuration.
        public init(address: String, port: Int, apiKeyFile: String) {
            self.address = address
            self.port = port
            self.apiKeyFile = apiKeyFile
        }
    }

    /// The short name and the owner of the checkpoint.
    public var name: CheckpointName {
        checkpointName ?? CheckpointName(path: model)
    }

    /// The name of the `[models."NAME"]` table for settings of this checkpoint: the one that the file has, or else the full name, because a second owner does not change that one.
    public var settingsName: String {
        settingsTable ?? name.fullName
    }

    /// The one name /v1/models lists for this checkpoint.
    public var resolvedModelID: String {
        modelID ?? listedName ?? name.shortName
    }

    /// Every name a request may use. The lowercase names are for clients that save names in lower case.
    public var acceptedNames: [String] {
        if let routedNames { return routedNames }
        var names: [String] = []
        for candidate in [
            modelID, name.shortName, name.shortName.lowercased(), name.fullName, name.fullName.lowercased(),
        ] {
            if let candidate, !candidate.isEmpty, !names.contains(candidate) { names.append(candidate) }
        }
        return names
    }

    public static func expand(_ path: String) -> String {
        (path as NSString).expandingTildeInPath
    }

    /// launchd does not start a job again within 10 seconds of its previous start.
    /// A daemon that stays alive at least that long never makes a request wait for this limit.
    public static let minimumExitAfter = TimeSpan(seconds: 10)

    public static var usage: String {
        """
        usage: oiu serve [SETTINGS]      run the daemon in the foreground
               oiu install [SETTINGS]    run the daemon on demand with launchd
               oiu uninstall             remove the LaunchAgent and the installed program

        \(SettingDescriptor.cliUsageBlock())
        """
    }

    /// Keep existing installations working until their owners create a TOML file.
    public static func settingsFile(in directory: URL) -> URL {
        let preferred = directory.appendingPathComponent("config.toml")
        let legacy = directory.appendingPathComponent("config.json")
        if !FileManager.default.fileExists(atPath: preferred.path),
            FileManager.default.fileExists(atPath: legacy.path)
        {
            return legacy
        }
        return preferred
    }

    /// Preserve native booleans in both formats. Foundation's JSON numbers turn true and false into 1 and 0 during string conversion.
    public static func readSettings(at file: URL) throws -> [String: Any] {
        guard FileManager.default.fileExists(atPath: file.path) else { return [:] }
        let data = try Data(contentsOf: file)
        let fileType = file.pathExtension.lowercased()
        do {
            // Older --config paths could use any extension.
            let source = String(decoding: data, as: UTF8.self)
            if fileType == "json" || (fileType != "toml" && source.drop(while: \.isWhitespace).first == "{") {
                guard let object = try OrderedJSON.parse(data).plainValue as? [String: Any] else {
                    throw ConfigurationError(message: "expected a JSON object")
                }
                return object
            }
            return try parseTOML(source)
        } catch let error as ConfigurationError {
            throw ConfigurationError(message: "\(file.path): \(error)")
        } catch {
            throw ConfigurationError(message: "\(file.path): \(error)")
        }
    }

    /// Reads TOML `source`, and shows the right form when a size or a time lacks its quotes.
    static func parseTOML(_ source: String) throws -> [String: Any] {
        do {
            return try [String: Any](TOMLTable(source: source))
        } catch {
            guard let fix = unquotedValueFix(in: source) else { throw error }
            throw ConfigurationError(message: "a value with a unit needs quotes: \(fix)")
        }
    }

    /// The first line of `source` that has a size or a time without quotes, such as `disk_cache = 32gb`, in its right form.
    private static func unquotedValueFix(in source: String) -> String? {
        for line in source.split(whereSeparator: \.isNewline) {
            guard let match = line.wholeMatch(of: /\s*([A-Za-z_]+)\s*=\s*([0-9][0-9.]*\s*[A-Za-z]+)\s*(?:#.*)?/),
                let type = SettingDescriptor.byKey[String(match.1)]?.valueType
            else { continue }
            switch type {
            case .size, .time: break
            default: continue
            }
            if let literal = try? type.tomlLiteral(for: String(match.2), key: String(match.1)) {
                return "\(match.1) = \(literal)"
            }
        }
        return nil
    }

    /// Apply flags after flattening the TLS table so each flag overrides only its own field.
    public static func load(
        arguments: [String], environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> Configuration {
        try load(
            arguments: arguments, directory: URL(fileURLWithPath: expand("~/.config/oiu")), environment: environment)
    }

    /// A separate directory lets tests exercise file selection without touching the user's settings.
    /// Accepts both `--flag value` and `--flag=value`.
    public static func load(
        arguments: [String], directory: URL, environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> Configuration {
        let (flags, file) = try parseFlags(arguments: arguments, directory: directory)
        return try resolve(values: readSettings(at: file), flags: flags, environment: environment)
    }

    /// Parses `--flag value` and `--flag=value` arguments into normalized underscore keys plus the resolved config file URL.
    public static func parseFlags(
        arguments: [String], directory: URL = URL(fileURLWithPath: expand("~/.config/oiu"))
    ) throws -> (flags: [String: String], file: URL) {
        var flags: [String: String] = [:]
        var iterator = arguments.makeIterator()
        while let argument = iterator.next() {
            guard argument.hasPrefix("--") else {
                throw ConfigurationError(message: "unexpected argument \(argument)\n\(usage)")
            }
            let body = argument.dropFirst(2)
            let rawName: Substring
            let value: String
            if let equals = body.firstIndex(of: "=") {
                rawName = body[..<equals]
                value = String(body[body.index(after: equals)...])
            } else if let next = iterator.next() {
                rawName = body
                value = next
            } else {
                throw ConfigurationError(message: "unexpected argument \(argument)\n\(usage)")
            }
            guard !rawName.isEmpty else {
                throw ConfigurationError(message: "unexpected argument \(argument)\n\(usage)")
            }
            flags[String(rawName).replacingOccurrences(of: "-", with: "_")] = value
        }

        let file =
            flags.removeValue(forKey: "config").map { URL(fileURLWithPath: expand($0)) }
            ?? settingsFile(in: directory)
        return (flags, file)
    }

    /// Known top-level keys accepted in config.toml / config.json, derived from `SettingDescriptor.all`.
    public static var knownFileKeys: Set<String> { SettingDescriptor.knownFileKeys }

    /// Known keys accepted inside the [tls] table, derived from `SettingDescriptor.all`.
    public static var knownTLSKeys: Set<String> { SettingDescriptor.knownTLSKeys }

    /// Known keys accepted inside the [http] table, derived from `SettingDescriptor.all`.
    public static var knownHTTPKeys: Set<String> { SettingDescriptor.knownHTTPKeys }

    /// Known keys accepted inside each [models."NAME"] profile table, derived from `SettingDescriptor.all`.
    public static var knownProfileKeys: Set<String> { SettingDescriptor.knownProfileKeys }

    /// Known CLI flags (normalized with underscores, excluding --config), derived from `SettingDescriptor.all`.
    public static var knownFlagKeys: Set<String> { SettingDescriptor.knownFlagKeys }

    /// Returns the closest candidate within a small edit distance, for helpful typo messages.
    static func nearestKey(to query: String, in candidates: Set<String>) -> String? {
        let maxDistance = query.count <= 4 ? 1 : 2
        var best: (key: String, distance: Int)?
        for candidate in candidates.sorted() {
            let distance = editDistance(query, candidate)
            if distance <= maxDistance, best == nil || distance < best!.distance {
                best = (candidate, distance)
            }
        }
        return best?.key
    }

    /// Computes Levenshtein edit distance between two ASCII setting names.
    private static func editDistance(_ left: String, _ right: String) -> Int {
        let leftChars = Array(left)
        let rightChars = Array(right)
        if leftChars.isEmpty { return rightChars.count }
        if rightChars.isEmpty { return leftChars.count }
        var previous = Array(0...rightChars.count)
        var current = Array(repeating: 0, count: rightChars.count + 1)
        for i in 1...leftChars.count {
            current[0] = i
            for j in 1...rightChars.count {
                let cost = leftChars[i - 1] == rightChars[j - 1] ? 0 : 1
                current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            }
            swap(&previous, &current)
        }
        return previous[rightChars.count]
    }

    /// Formats an unknown-key error with an optional nearest-key suggestion.
    private static func unknownKeyMessage(_ label: String, query: String, candidates: Set<String>, prefix: String = "")
        -> String
    {
        if let suggestion = nearestKey(to: query, in: candidates) {
            return "\(label) (did you mean \(prefix)\(suggestion)?)"
        }
        return label
    }

    /// A command line model selection replaces the file's selection, including its mode. `environment` only decides where the Hugging Face cache is.
    static func resolve(
        values file: [String: Any], flags: [String: String],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> Configuration {
        for key in file.keys.sorted() where !knownFileKeys.contains(key) {
            if let message = RenamedSettings.message(forKey: key) { throw ConfigurationError(message: message) }
            throw ConfigurationError(
                message: unknownKeyMessage("unknown setting \(key)", query: key, candidates: knownFileKeys))
        }
        for key in flags.keys.sorted() where !knownFlagKeys.contains(key) {
            let flagName = key.replacingOccurrences(of: "_", with: "-")
            if let message = RenamedSettings.message(forFlag: flagName) { throw ConfigurationError(message: message) }
            let flagCandidates = Set(knownFlagKeys.map { $0.replacingOccurrences(of: "_", with: "-") })
            throw ConfigurationError(
                message: unknownKeyMessage(
                    "unknown flag --\(flagName)", query: flagName, candidates: flagCandidates, prefix: "--"))
        }
        var values = file
        if let rawTLS = values["tls"] {
            guard let tls = rawTLS as? [String: Any] else {
                throw ConfigurationError(message: "tls must be a table")
            }
            for key in tls.keys.sorted() where !knownTLSKeys.contains(key) {
                throw ConfigurationError(
                    message: unknownKeyMessage(
                        "unknown setting tls.\(key)", query: key, candidates: knownTLSKeys, prefix: "tls."))
            }
            for (key, value) in tls { values["tls_\(key)"] = value }
        }
        if let rawHTTP = values["http"] {
            guard let http = rawHTTP as? [String: Any] else {
                throw ConfigurationError(message: "http must be a table")
            }
            for key in http.keys.sorted() where !knownHTTPKeys.contains(key) {
                throw ConfigurationError(
                    message: unknownKeyMessage(
                        "unknown setting http.\(key)", query: key, candidates: knownHTTPKeys, prefix: "http."))
            }
            for (key, value) in http { values["http_\(key)"] = value }
        }
        if flags["model"] != nil { values["models_directory"] = nil }
        if flags["models_directory"] != nil {
            values["model"] = nil
            values["model_id"] = nil
        }
        for (key, value) in flags { values[key] = value }

        /// File values and command line flags share the same validation.
        func string(_ key: String) -> String? { values[key].map { "\($0)" } }
        /// Reject malformed numbers before allocating the model.
        func int(_ key: String) throws -> Int? {
            guard let text = string(key) else { return nil }
            guard let value = Int(text) else { throw ConfigurationError(message: "\(key) must be a number") }
            return value
        }
        /// The text of a setting that passes the check of its descriptor, so that the file, a flag and `oiu settings set` refuse the same values with the same words.
        func checked(_ key: String) throws -> String? {
            guard let text = string(key) else { return nil }
            try SettingDescriptor.byKey[key]?.valueType.validate(text, key: key)
            return text
        }
        /// Reads an amount of memory or disk space.
        func size(_ key: String) throws -> ByteSize? { try checked(key).flatMap { ByteSize($0) } }
        /// Reads a length of time.
        func time(_ key: String) throws -> TimeSpan? { try checked(key).flatMap { TimeSpan($0) } }

        var configuration = Configuration()
        configuration.model = string("model").map(expand) ?? ""
        configuration.modelsDirectory = string("models_directory").map(expand)
        configuration.modelID = string("model_id")
        // `values` no longer holds the directory of the file when a flag selects a model, but that model can still be in there.
        if let directory = flags["models_directory"] ?? file["models_directory"].map({ "\($0)" }) {
            configuration.searchDirectory = expand(directory)
        } else {
            let cache = HuggingFaceCache(environment: environment)
            configuration.searchDirectory = cache.path
            configuration.defaultCache = cache
        }
        if CheckpointName(setting: configuration.model) != nil { configuration.modelsDirectory = nil }
        if configuration.modelsDirectory != nil {
            guard configuration.model.isEmpty, configuration.modelID == nil else {
                throw ConfigurationError(message: "choose models_directory or a single model with an optional model_id")
            }
        } else if configuration.model.isEmpty {
            guard configuration.modelID == nil else {
                throw ConfigurationError(
                    message: "model_id needs model. In a directory, set models.\"NAME\".model_id instead")
            }
            configuration.modelsDirectory = configuration.searchDirectory
        }
        // A single model may have a profile too, so moving a checkpoint into a directory keeps its settings.
        if let profiles = values["models"] {
            guard let tables = profiles as? [String: [String: Any]] else {
                throw ConfigurationError(message: "models must contain one table per model name")
            }
            for (name, table) in tables.sorted(by: { $0.key < $1.key }) {
                for key in table.keys.sorted() where !knownProfileKeys.contains(key) {
                    if let message = RenamedSettings.message(forKey: "models.\(name).\(key)") {
                        throw ConfigurationError(message: message)
                    }
                    throw ConfigurationError(
                        message: unknownKeyMessage(
                            "unknown setting models.\(name).\(key)", query: key, candidates: knownProfileKeys,
                            prefix: "models.\(name)."))
                }
            }
            configuration.profiles = tables.mapValues { table in
                table.mapValues { value in
                    if let list = value as? [Any] {
                        return list.map { String(describing: $0) }.joined(separator: ",")
                    }
                    return String(describing: value)
                }
            }
        }
        // A profile may override the file's global value, but never an explicit flag.
        for key in [
            "context_window", "max_output_tokens", "temperature", "prefill_step_size", "snapshot_interval",
            "memory_cache", "disk_cache", "drafting", "mtp_drafts", "kv_bits", "prefill_bits",
            "prompt_kernels", "embedding_storage", "expert_memory", "mtp_expert_streaming", "wire_memory",
            "keep_warm", "keep_warm_on_battery", "preload", "unload_after",
        ] {
            configuration.sources[key] = flags[key] != nil ? "flag" : file[key] != nil ? "file" : "default"
        }
        if let text = string("temperature") {
            guard let value = Double(text), value >= 0, value.isFinite else {
                throw ConfigurationError(message: "temperature must be a number of at least 0")
            }
            configuration.temperature = value
        }
        configuration.contextWindow = try int("context_window") ?? configuration.contextWindow
        configuration.maxOutputTokens = try int("max_output_tokens") ?? configuration.maxOutputTokens
        configuration.queueSize = try int("queue_size") ?? configuration.queueSize
        configuration.socket = expand(string("socket") ?? configuration.socket)
        configuration.prefillStepSize = try int("prefill_step_size") ?? configuration.prefillStepSize
        configuration.exitAfter = try time("exit_after") ?? configuration.exitAfter
        configuration.cacheDirectory = expand(string("cache_directory") ?? configuration.cacheDirectory)
        configuration.memoryCache = try size("memory_cache") ?? configuration.memoryCache
        configuration.snapshotInterval = try int("snapshot_interval") ?? configuration.snapshotInterval
        configuration.diskCache = try size("disk_cache") ?? configuration.diskCache
        if let record = string("record_requests") {
            guard let value = Bool(record) else {
                throw ConfigurationError(message: "record_requests must be true or false")
            }
            configuration.recordRequests = value
        }
        if let rawMethods = values["drafting"] {
            configuration.drafting = try parseAllowedList(
                rawMethods, allowed: Self.allDraftingMethods, key: "drafting")
        }
        if let drafts = try int("mtp_drafts") {
            guard (1...15).contains(drafts) else {
                throw ConfigurationError(message: "mtp_drafts must be from 1 to 15")
            }
            configuration.mtpDrafts = drafts
        }
        if let text = string("kv_bits"), text != "auto" {
            guard let bits = Int(text), bits == 8 || bits == 16 else {
                throw ConfigurationError(message: "kv_bits must be auto, 8 or 16")
            }
            configuration.kvBits = bits
        }
        if let bits = try int("prefill_bits") {
            guard bits == 8 || bits == 16 else {
                throw ConfigurationError(message: "prefill_bits must be 8 or 16")
            }
            configuration.prefillBits = bits
        }
        if let rawKernels = values["prompt_kernels"] {
            configuration.promptKernels = try parseAllowedList(
                rawKernels, allowed: Self.allPromptKernels, key: "prompt_kernels")
        }
        configuration.embeddingStorage =
            try checked("embedding_storage").flatMap { EmbeddingStorageMode(rawValue: $0) }
            ?? configuration.embeddingStorage
        configuration.expertMemory =
            try checked("expert_memory").flatMap { ExpertMemory($0) } ?? configuration.expertMemory
        if let text = string("mtp_expert_streaming") {
            guard let value = Bool(text) else {
                throw ConfigurationError(message: "mtp_expert_streaming must be true or false")
            }
            configuration.mtpExpertStreaming = value
        }
        if let text = string("wire_memory") {
            guard let value = Bool(text) else { throw ConfigurationError(message: "wire_memory must be true or false") }
            configuration.wireMemory = value
        }
        configuration.keepWarm = try time("keep_warm") ?? configuration.keepWarm
        if let text = string("keep_warm_on_battery") {
            guard let value = Bool(text) else {
                throw ConfigurationError(message: "keep_warm_on_battery must be true or false")
            }
            configuration.keepWarmOnBattery = value
        }
        if let text = string("preload") {
            guard let value = Bool(text) else { throw ConfigurationError(message: "preload must be true or false") }
            configuration.preload = value
        }
        // A shorter `exit_after` lowers the default of `unload_after`, so that one setting is enough for it.
        configuration.unloadAfter =
            try time("unload_after") ?? min(configuration.unloadAfter, configuration.exitAfter)
        if let text = string("memory_guard") {
            guard let value = MemoryGuard(rawValue: text) else {
                throw ConfigurationError(message: "memory_guard must be safe, balanced, aggressive or off")
            }
            configuration.memoryGuard = value
        }
        if let port = try int("tls_port") {
            guard (1...65535).contains(port) else { throw ConfigurationError(message: "invalid HTTPS port") }
            guard let certificate = string("tls_certificate"), let key = string("tls_key"),
                let apiKeyFile = string("tls_api_key_file")
            else {
                throw ConfigurationError(message: "the TLS listener needs a certificate, a key and an API key file")
            }
            let address = string("tls_address") ?? NetworkAddressResolver.loopback
            try NetworkAddressResolver.validateSpecification(address)
            var bonjour = false
            if let text = string("tls_bonjour") {
                guard let value = Bool(text) else {
                    throw ConfigurationError(message: "tls.bonjour must be true or false")
                }
                bonjour = value
            }
            configuration.tls = TLS(
                address: address, port: port,
                certificate: expand(certificate), key: expand(key), apiKeyFile: expand(apiKeyFile), bonjour: bonjour)
        }
        if let port = try int("http_port") {
            guard (1...65535).contains(port) else { throw ConfigurationError(message: "invalid HTTP port") }
            guard let apiKeyFile = string("http_api_key_file") ?? string("tls_api_key_file") else {
                throw ConfigurationError(
                    message: "the HTTP listener needs an API key file (http.api_key_file or tls.api_key_file)")
            }
            let address = string("http_insecure_address") ?? NetworkAddressResolver.loopback
            try NetworkAddressResolver.validateSpecification(address)
            configuration.http = HTTP(address: address, port: port, apiKeyFile: expand(apiKeyFile))
        }
        if let tls = configuration.tls, let http = configuration.http, tls.port == http.port {
            throw ConfigurationError(message: "tls.port and http.port cannot be the same")
        }
        guard configuration.contextWindow > 0, configuration.maxOutputTokens > 0, configuration.queueSize >= 0,
            configuration.prefillStepSize > 0,
            configuration.snapshotInterval >= 0
        else {
            throw ConfigurationError(message: "sizes must be positive")
        }
        guard configuration.exitAfter >= configuration.unloadAfter else {
            throw ConfigurationError(
                message:
                    "exit_after (\(configuration.exitAfter)) must be at least unload_after (\(configuration.unloadAfter))"
            )
        }
        return configuration
    }

    /// Compares two resolved configurations and classifies changed setting keys by reload behavior
    /// using `SettingDescriptor.all`, never exposing setting values.
    public static func classifyChanges(
        from old: Configuration, to new: Configuration
    ) -> (immediate: [String], restartDaemon: [String], reinstallLaunchAgent: [String]) {
        var immediate: [String] = []
        var restartDaemon: [String] = []
        var reinstallLaunchAgent: [String] = []

        func record(_ key: String) {
            let behavior = SettingDescriptor.byKey[key]?.reloadBehavior ?? .restartDaemon
            switch behavior {
            case .immediate: immediate.append(key)
            case .restartDaemon: restartDaemon.append(key)
            case .reinstallLaunchAgent: reinstallLaunchAgent.append(key)
            }
        }

        /// Whether `key` has a set value on one side only.
        func changesBetweenDefaultAndSet(_ key: String) -> Bool {
            let isDefault = [old, new].map { ($0.sources[key] ?? "default") == "default" }
            return isDefault[0] != isDefault[1]
        }

        if old.model != new.model { record("model") }
        if old.modelsDirectory != new.modelsDirectory || old.searchDirectory != new.searchDirectory {
            record("models_directory")
        }
        if old.modelID != new.modelID { record("model_id") }
        if old.contextWindow != new.contextWindow { record("context_window") }
        if old.maxOutputTokens != new.maxOutputTokens { record("max_output_tokens") }
        if old.temperature != new.temperature { record("temperature") }
        if old.queueSize != new.queueSize { record("queue_size") }
        if old.socket != new.socket { record("socket") }
        // A set value also replaces the shorter default of large dense models, and stops the daemon from choosing longer steps with streamed experts. So setting the general default changes something.
        if old.prefillStepSize != new.prefillStepSize || changesBetweenDefaultAndSet("prefill_step_size") {
            record("prefill_step_size")
        }
        if old.exitAfter != new.exitAfter { record("exit_after") }
        if old.unloadAfter != new.unloadAfter { record("unload_after") }
        if old.preload != new.preload { record("preload") }
        if old.cacheDirectory != new.cacheDirectory { record("cache_directory") }
        if old.memoryCache != new.memoryCache { record("memory_cache") }
        if old.snapshotInterval != new.snapshotInterval { record("snapshot_interval") }
        if old.diskCache != new.diskCache { record("disk_cache") }
        if old.recordRequests != new.recordRequests { record("record_requests") }
        // A set value also replaces the default of Mistral 5, which leaves out its head.
        if old.drafting != new.drafting || changesBetweenDefaultAndSet("drafting") { record("drafting") }
        if old.mtpDrafts != new.mtpDrafts { record("mtp_drafts") }
        if old.kvBits != new.kvBits { record("kv_bits") }
        if old.prefillBits != new.prefillBits { record("prefill_bits") }
        if old.promptKernels != new.promptKernels { record("prompt_kernels") }
        if old.embeddingStorage != new.embeddingStorage { record("embedding_storage") }
        if old.expertMemory != new.expertMemory { record("expert_memory") }
        if old.mtpExpertStreaming != new.mtpExpertStreaming { record("mtp_expert_streaming") }
        if old.wireMemory != new.wireMemory { record("wire_memory") }
        if old.keepWarm != new.keepWarm { record("keep_warm") }
        if old.keepWarmOnBattery != new.keepWarmOnBattery { record("keep_warm_on_battery") }
        if old.memoryGuard != new.memoryGuard { record("memory_guard") }

        if old.tls?.address != new.tls?.address { record("tls.address") }
        if old.tls?.port != new.tls?.port { record("tls.port") }
        if old.tls?.bonjour != new.tls?.bonjour { record("tls.bonjour") }
        if old.tls?.certificate != new.tls?.certificate { record("tls.certificate") }
        if old.tls?.key != new.tls?.key { record("tls.key") }
        if old.tls?.apiKeyFile != new.tls?.apiKeyFile { record("tls.api_key_file") }

        if old.http?.port != new.http?.port { record("http.port") }
        if old.http?.address != new.http?.address { record("http.insecure_address") }
        if old.http?.apiKeyFile != new.http?.apiKeyFile { record("http.api_key_file") }

        if old.profiles != new.profiles {
            let allFolders = Set(old.profiles.keys).union(new.profiles.keys).sorted()
            for folder in allFolders {
                let oldTable = old.profiles[folder] ?? [:]
                let newTable = new.profiles[folder] ?? [:]
                let keys = Set(oldTable.keys).union(newTable.keys).sorted()
                for key in keys {
                    let descriptor = SettingDescriptor.byKey[key]
                    // `300` and `5m` are the same time, so writing one for the other changes nothing.
                    let values = [oldTable[key], newTable[key]].map { value in
                        value.map { descriptor?.valueType.canonical($0) ?? $0 }
                    }
                    guard values[0] != values[1] else { continue }
                    let behavior = descriptor?.reloadBehavior ?? .restartDaemon
                    let label = "models.\(folder).\(key)"
                    switch behavior {
                    case .immediate: immediate.append(label)
                    case .restartDaemon: restartDaemon.append(label)
                    case .reinstallLaunchAgent: reinstallLaunchAgent.append(label)
                    }
                }
            }
        }
        return (immediate, restartDaemon, reinstallLaunchAgent)
    }
    /// Parses a TOML string array or comma-separated CLI string against `allowed`, returning names
    /// in `allowed`'s canonical order. Accepts `"all"` and `"none"` / `""` on the command line.
    public static func parseAllowedList(_ raw: Any, allowed: [String], key: String) throws -> [String] {
        let items: [String]
        if let array = raw as? [Any] {
            items = try array.map { element in
                guard let text = element as? String else {
                    throw ConfigurationError(message: "\(key) entries must be strings")
                }
                return text.trimmingCharacters(in: .whitespaces)
            }
        } else {
            let text = String(describing: raw).trimmingCharacters(in: .whitespaces)
            if text.isEmpty || text == "none" {
                return []
            }
            if text == "all" {
                return allowed
            }
            items = text.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        }
        let allowedSet = Set(allowed)
        for item in items where !allowedSet.contains(item) {
            throw ConfigurationError(
                message: unknownKeyMessage(
                    "unknown \(key) value '\(item)' (allowed: \(allowed.joined(separator: ", ")))",
                    query: item, candidates: allowedSet))
        }
        let selected = Set(items)
        return allowed.filter { selected.contains($0) }
    }
}

public struct ConfigurationError: Error, CustomStringConvertible {
    public let message: String

    public init(message: String) {
        self.message = message
    }

    public var description: String { message }
}
