import CLaunch
import Foundation
import OIUConfig
import OIUNetwork
import OIUPrompt

/// Management commands must work without loading a model or waking a sleeping service.
public enum Commands {
    /// Build version embedded at compile time via `BuildInfo`.
    public static var version: String { BuildInfo.version }
    /// Git revision embedded at compile time via `BuildInfo`.
    public static var revision: String { BuildInfo.revision }
    /// Default seconds `oiu unload` waits for a running request to finish before cutting it short.
    static let defaultUnloadTimeout = 60
    /// Extra seconds `oiu unload` waits for the daemon to finish writing caches after cutting a request short.
    static let defaultCutShortGraceSeconds = 30

    /// Shell exit code for a process terminated by `signalNumber` (130 for SIGINT, 143 for SIGTERM).
    public static func forcedExitCode(for signalNumber: Int32) -> Int32 {
        128 + signalNumber
    }

    static let help = [
        "serve": "serve [SETTINGS]  Run in the foreground.",
        "install": "install [SETTINGS]  Install or replace the on-demand LaunchAgent.",
        "uninstall": "uninstall  Remove the service and keep its caches.",
        "models":
            "models [template NAME [--from REPO] [--yes]]  List models offline, or download a pinned Jinja chat template for NAME.",
        "status":
            "status [--watch [--interval SECONDS]]  Show the LaunchAgent state, and the memory and requests of a running daemon, without waking it.",
        "load":
            "load [MODEL]  Load a configured model into memory through the daemon's Unix socket.",
        "bench":
            "bench [MODEL] [--prompt-tokens N] [--output-tokens N] [--runs N]  Benchmark cold prefill, cached prefill, and decode speed over the Unix socket.",
        "unload":
            "unload [--timeout SECONDS | --weights-only [--if-idle]]  Stop a running daemon, or drop loaded weights without stopping it.",
        "reload":
            "reload [--config FILE]  Validate settings and send SIGHUP so a running daemon applies keys, certificates, models and live settings.",
        "doctor":
            "doctor [--live]  Check checkpoints, Metal toolchain, disk space and calibrations offline. --live probes the socket and network listeners.",
        "remote":
            "remote enable (--tailscale | --lan | --local) [--port PORT] [--bonjour] | disable | status | renew | keys (list | add LABEL | revoke LABEL)  Manage HTTPS, network listeners, and device keys.",
        "settings": "settings [describe | get KEY | set KEY VALUE ... | unset KEY ...]  Inspect settings or edit TOML.",
        "cache":
            "cache list | clear  Inspect disk usage or remove prompt caches, recorded requests and cached tokenizers while the daemon is idle.",
        "calibrate": String(CalibrationMetadata.usage.dropFirst(4)),
        "env": "env  Print shell exports (OIU_SOCKET and loopback HTTP base URLs) for eval.",
        "logs": "logs [--follow]  Show recent unified log lines (subsystem local.oiu) and optionally stream new ones.",
        "help": "help [COMMAND]  Show commands or explain one command.",
        "--version": "--version  Print the program version.",
    ]

    /// Use one output format for successful reports and machine-readable diagnostics.
    public static func run(_ arguments: [String]) throws -> Int32 {
        let json = arguments.contains("--json")
        let words = arguments.filter { $0 != "--json" }
        do {
            if json, words.first == "logs" { throw ConfigurationError(message: "logs only supports text output") }
            if words.first == "status", words.contains("--watch") || words.contains("--interval") {
                try runStatusWatch(Array(words.dropFirst()), json: json)
                return 0
            }
            let result = try report(words)
            if let result { try output(result, json: json) }
            return 0
        } catch {
            guard json else { throw error }
            try output(["error": String(describing: error)], json: true)
            return 1
        }
    }

    /// Keep scripts independent of column layout and preserve native numbers in JSON.
    static func output(_ report: [String: Any], json: Bool) throws {
        if json {
            var jsonReport = report
            // Keep the raw structured counters in JSON and omit the plain-text summary.
            jsonReport.removeValue(forKey: "counters_summary")
            // `oiu env --json` reports the structured fields rather than raw shell script lines.
            if let envJSON = jsonReport["env_json"] as? [String: Any] {
                jsonReport = envJSON
            }
            let data = try JSONSerialization.data(
                withJSONObject: jsonReport, options: [.sortedKeys, .withoutEscapingSlashes])
            FileHandle.standardOutput.write(data + Data("\n".utf8))
            return
        }
        if let shell = report["env_shell"] as? String {
            print(shell)
            return
        }
        for key in report.keys.sorted() {
            if key == "counters" { continue }
            let displayKey = key == "counters_summary" ? "counters" : key
            if let rows = report[key] as? [[String: Any]] {
                for row in rows {
                    if let name = row["key"] {
                        let description = row["description"].map { "  \($0)" } ?? ""
                        print("\(name) = \(row["value"] ?? "") (\(row["source"] ?? ""))\(description)")
                    } else {
                        print(row.keys.sorted().map { "\($0)=\(row[$0]!)" }.joined(separator: "  "))
                    }
                }
            } else if report.count == 1 {
                let value = report[key] is NSNull ? "none" : "\(report[key]!)"
                print(value)
            } else {
                let value = report[key] is NSNull ? "none" : "\(report[key]!)"
                print("\(displayKey) = \(value)")
            }
        }
    }

    /// Only commands that inspect the service inherit its saved flags.
    static func report(_ arguments: [String]) throws -> [String: Any]? {
        var words = arguments
        let command = words.isEmpty ? "help" : words.removeFirst()
        if command == "--version", words.isEmpty {
            return [
                "version": version,
                "revision": revision,
                "mlx_swift_lm_commit": BuildInfo.mlxSwiftLMCommit,
                "mlx_swift_lm_patches": BuildInfo.mlxSwiftLMPatches,
                "mlx_swift_commit": BuildInfo.mlxSwiftCommit,
                "mlx_commit": BuildInfo.mlxCommit,
                "mlx_patches": BuildInfo.mlxPatches,
                "disk_cache_format": CacheDirectorySupport.diskCacheFormat,
            ]
        }
        if command == "help" || command == "--help" || words == ["--help"] {
            let topic = words == ["--help"] ? command : words.first
            if let topic {
                guard let text = help[topic] else { throw ConfigurationError(message: "unknown command: \(topic)") }
                return ["help": ["serve", "install"].contains(topic) ? Configuration.usage : "oiu " + text]
            }
            return [
                "help":
                    (["oiu COMMAND", ""] + help.keys.sorted().map { "  " + help[$0]! } + [
                        "", "Use --json for inspection commands. Select a settings file with --config FILE.",
                        "Default: ~/.config/oiu/config.toml.",
                        "Without model or models_directory, oiu serves the models in the Hugging Face cache, where hf download puts them.",
                        "Example: models_directory = \"~/Models\"",
                    ]).joined(separator: "\n")
            ]
        }
        if command == "logs" {
            guard words.isEmpty || words == ["--follow"] else { throw ConfigurationError(message: help["logs"]!) }
            return try logs(follow: !words.isEmpty)
        }
        var explicit: String?
        if let index = words.firstIndex(of: "--config") {
            guard index + 1 < words.count else { throw ConfigurationError(message: "missing --config path") }
            explicit = words[index + 1]
            words.removeSubrange(index...index + 1)
        } else if let index = words.firstIndex(where: { $0.hasPrefix("--config=") }) {
            let value = String(words[index].dropFirst("--config=".count))
            guard !value.isEmpty else { throw ConfigurationError(message: "missing --config path") }
            explicit = value
            words.remove(at: index)
        }
        let installed = (try? Data(contentsOf: LaunchAgent.propertyListFile)).flatMap {
            try? PropertyListSerialization.propertyList(from: $0, format: nil) as? [String: Any]
        }
        if command == "status", words.isEmpty {
            let loadedSettings = try? Settings(explicit: explicit, installed: installed)
            return status(
                cacheDirectory: loadedSettings?.configuration.cacheDirectory,
                configuration: loadedSettings?.configuration)
        }
        if command == "unload" {
            let options = try parseUnloadOptions(words)
            if options.weightsOnly {
                let settings = try Settings(explicit: explicit, installed: installed)
                return try unloadWeights(
                    configuration: settings.configuration,
                    ifIdle: options.ifIdle,
                    hasExplicitConfig: explicit != nil)
            }
            return try unload(timeoutSeconds: options.timeoutSeconds)
        }
        if command == "load" {
            guard words.count <= 1 else {
                throw ConfigurationError(message: "usage: oiu load [MODEL]")
            }
            let settings = try Settings(explicit: explicit, installed: installed)
            return try loadModel(configuration: settings.configuration, model: words.first)
        }
        if let explicit, !FileManager.default.fileExists(atPath: Configuration.expand(explicit)),
            !(command == "settings" && words.first == "set"),
            !(command == "remote" && words.first == "enable")
        {
            throw ConfigurationError(message: "no configuration file at \(explicit)")
        }
        let settings = try Settings(explicit: explicit, installed: installed)
        let configuration = settings.configuration
        switch command {
        case "bench":
            let options = try parseBenchOptions(words)
            return try bench(configuration: configuration, options: options)
        case "env" where words.isEmpty:
            let env = EndpointDiscovery.environmentReport(for: configuration)
            return ["env_shell": env.shell, "env_json": env.json]
        case "reload" where words.isEmpty:
            return try reload(configuration: configuration)
        case "remote":
            return try RemoteCommand.run(words, settings: settings, explicitConfig: explicit)
        case "settings":
            if words.first == "set" || words.first == "unset" {
                let changed = try Settings.edit(
                    file: settings.file, arguments: Array(words.dropFirst()), unset: words.first == "unset",
                    environment: settings.environment)
                if !changed {
                    return ["status": "unchanged", "file": settings.file.path]
                }
                let reloaded = reloadIfRunning()
                return [
                    "saved": settings.file.path, "overrides": settings.flags.keys.sorted().joined(separator: ", "),
                    "reloaded": reloaded,
                    "applies": reloaded ? "reloaded running daemon via SIGHUP" : "at the next start",
                ]
            }
            guard words.isEmpty || words == ["describe"] || (words.count == 2 && words.first == "get") else {
                throw ConfigurationError(message: help["settings"]!)
            }
            return [
                "file": settings.file.path,
                "settings": try settings.report(
                    key: words.count == 2 ? words.last : nil, describe: words == ["describe"]),
            ]
        case "cache" where words == ["list"] || words == ["clear"]:
            return try cache(configuration, clear: words == ["clear"])
        case "models" where words.isEmpty, "doctor" where words.isEmpty || words == ["--live"]:
            let service = serviceConfiguration(for: settings, installed: installed)
            let catalog: ModelCatalog
            do {
                catalog = try ModelCatalog(configuration)
            } catch let error as ConfigurationError {
                // The models can be in the cache of this shell, while the LaunchAgent looks in another one.
                guard
                    let warning = movedCacheWarning(
                        service ?? configuration, shell: ProcessInfo.processInfo.environment)
                else { throw error }
                throw ConfigurationError(message: "\(error). Also, \(warning)")
            }
            // Show every accepted name, so a user can see which short, full and lowercase names work.
            let models = catalog.models.map {
                [
                    "id": $0.resolvedModelID, "names": $0.acceptedNames.joined(separator: ","), "path": $0.model,
                    "context_window": $0.contextWindow,
                ] as [String: Any]
            }
            let skipped = catalog.skipped.map {
                ["name": $0.name.fullName, "path": $0.path, "skipped": $0.skipReason ?? ""] as [String: Any]
            }
            if command == "models" { return ["models": models, "skipped": skipped] }
            let diagnostics = try diagnose(
                configuration, catalog: catalog, service: service, live: words == ["--live"])
            var result: [String: Any] = [
                "file": settings.file.path, "models": models, "skipped": skipped, "socket": configuration.socket,
                "cache_directory": configuration.cacheDirectory, "live": !words.isEmpty, "status": "ok",
            ]
            result.merge(diagnostics) { _, new in new }
            return result
        default: throw ConfigurationError(message: "unknown command or arguments. Run oiu help")
        }
    }

    /// Downloads a pinned Jinja chat template for one configured model and saves `models.NAME.chat_template`.
    public static func runModelsTemplate(
        _ arguments: [String],
        fetcher: ChatTemplateFetcher.DataFetcher = ChatTemplateFetcher.defaultFetch,
        confirm: ((String) throws -> Bool)? = nil
    ) async throws -> Int32 {
        let json = arguments.contains("--json")
        var words = arguments.filter { $0 != "--json" }
        do {
            let result = try await modelsTemplateReport(&words, fetcher: fetcher, confirm: confirm)
            try output(result, json: json)
            return 0
        } catch {
            guard json else { throw error }
            try output(["error": String(describing: error)], json: true)
            return 1
        }
    }

    /// Prompts interactively on a terminal before downloading a template from a README-derived repository.
    private static func defaultConfirmTemplateRepository(_ repository: String) throws -> Bool {
        guard isatty(STDIN_FILENO) != 0 else {
            throw ConfigurationError(
                message:
                    "refusing to download from \(repository) without confirmation; pass --from \(repository) or --yes"
            )
        }
        FileHandle.standardError.write(
            Data("Download chat_template.jinja from Hugging Face repository \(repository)? [y/N] ".utf8))
        guard let line = readLine()?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() else {
            return false
        }
        return line == "y" || line == "yes"
    }

    /// Resolves the model name, repository, and settings file for `oiu models template NAME`, then fetches a pinned commit.
    static func modelsTemplateReport(
        _ words: inout [String],
        fetcher: ChatTemplateFetcher.DataFetcher = ChatTemplateFetcher.defaultFetch,
        confirm: ((String) throws -> Bool)? = nil
    ) async throws -> [String: Any] {
        var explicit: String?
        var fromRepository: String?
        var skipConfirmation = false
        var index = 0
        while index < words.count {
            let word = words[index]
            if word == "--config" {
                guard index + 1 < words.count else { throw ConfigurationError(message: "missing --config path") }
                explicit = words[index + 1]
                words.removeSubrange(index...index + 1)
            } else if word.hasPrefix("--config=") {
                let value = String(word.dropFirst("--config=".count))
                guard !value.isEmpty else { throw ConfigurationError(message: "missing --config path") }
                explicit = value
                words.remove(at: index)
            } else if word == "--from" {
                guard index + 1 < words.count else { throw ConfigurationError(message: "missing --from repository") }
                fromRepository = words[index + 1]
                words.removeSubrange(index...index + 1)
            } else if word.hasPrefix("--from=") {
                let value = String(word.dropFirst("--from=".count))
                guard !value.isEmpty else { throw ConfigurationError(message: "missing --from repository") }
                fromRepository = value
                words.remove(at: index)
            } else if word == "--yes" || word == "-y" {
                skipConfirmation = true
                words.remove(at: index)
            } else {
                index += 1
            }
        }
        guard words.count == 1, !words[0].isEmpty else {
            throw ConfigurationError(
                message: "usage: oiu models template NAME [--from REPO] [--yes] [--config FILE]")
        }
        let requestedName = words[0]
        let installed = (try? Data(contentsOf: LaunchAgent.propertyListFile)).flatMap {
            try? PropertyListSerialization.propertyList(from: $0, format: nil) as? [String: Any]
        }
        if let explicit, !FileManager.default.fileExists(atPath: Configuration.expand(explicit)) {
            throw ConfigurationError(message: "no configuration file at \(explicit)")
        }
        let settings = try Settings(explicit: explicit, installed: installed)
        let catalog = try ModelCatalog(settings.configuration)
        let model = try catalog.requiredModel(named: requestedName)
        let targetRepository = try ChatTemplateFetcher.resolveRepository(for: model, fromRepository: fromRepository)
        if fromRepository == nil && !skipConfirmation {
            let confirmHandler = confirm ?? defaultConfirmTemplateRepository
            guard try confirmHandler(targetRepository) else {
                throw ConfigurationError(message: "aborted downloading chat template from \(targetRepository)")
            }
        }
        let fetched = try await ChatTemplateFetcher.fetch(
            for: model, settingsFile: settings.file, fromRepository: targetRepository,
            environment: settings.environment, fetcher: fetcher)
        let reloaded = reloadIfRunning()
        return [
            "model": fetched.model,
            "repository": fetched.baseModel,
            "commit": fetched.commit,
            "sha256": fetched.sha256,
            "status": fetched.changeStatus,
            "source": fetched.sourceURL,
            "saved": fetched.savedPath,
            "metadata": fetched.metadataPath,
            "setting": fetched.settingKey,
            "config": fetched.configPath,
            "reloaded": reloaded,
            "applies": reloaded ? "reloaded running daemon via SIGHUP" : "at the next start",
        ]
    }

    /// Shows the last 50 unified log lines for subsystem `local.oiu`, or streams new lines with `--follow`.
    static func logs(
        follow: Bool,
        runLogCommand: ([String]) throws -> (status: Int32, output: String) = Commands.defaultRunLogCommand
    ) throws -> [String: Any]? {
        let predicate = "subsystem == \"\(LogConfiguration.subsystem)\""
        if follow {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/log")
            process.arguments = ["stream", "--style", "compact", "--predicate", predicate]
            try process.run()
            process.waitUntilExit()
            if process.terminationStatus != 0 {
                throw ConfigurationError(
                    message: "cannot stream the unified log (subsystem \(LogConfiguration.subsystem))")
            }
            return nil
        }
        let result = try runLogCommand(["show", "--style", "compact", "--last", "1h", "--predicate", predicate])
        guard result.status == 0 else {
            throw ConfigurationError(message: "cannot read the unified log (subsystem \(LogConfiguration.subsystem))")
        }
        let lines = result.output.split(separator: "\n", omittingEmptySubsequences: true)
            .filter { !$0.hasPrefix("Filtering the log data") && !$0.hasPrefix("Timestamp") }
        guard !lines.isEmpty else {
            return ["logs": "no log entries in the last hour (subsystem \(LogConfiguration.subsystem))"]
        }
        return ["logs": lines.suffix(50).joined(separator: "\n")]
    }

    /// Executes `/usr/bin/log` with `arguments` and returns its exit status and UTF-8 output.
    private static func defaultRunLogCommand(_ arguments: [String]) throws -> (status: Int32, output: String) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/log")
        process.arguments = arguments
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        try process.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        return (process.terminationStatus, String(decoding: data, as: UTF8.self))
    }

    /// Inspects or clears prompt caches (`prompts/`), recorded request bodies (`requests/`), and cached
    /// derived tokenizers (`tokenizers/`), sharing the daemon lock on clear so an active daemon is never raced.
    static func cache(_ configuration: Configuration, clear: Bool) throws -> [String: Any] {
        let manager = FileManager.default
        let lock = clear ? try CacheLock(directory: configuration.cacheDirectory) : nil
        defer { withExtendedLifetime(lock) {} }

        let promptsRoot = URL(fileURLWithPath: configuration.cacheDirectory).appendingPathComponent("prompts")
        var rows: [[String: Any]] = []
        var promptsBytes = 0
        if manager.fileExists(atPath: promptsRoot.path) {
            for folder in try manager.contentsOfDirectory(
                at: promptsRoot, includingPropertiesForKeys: [.isDirectoryKey])
            {
                let name = folder.lastPathComponent
                guard name.count == 16, name.allSatisfy(\.isHexDigit),
                    try folder.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true
                else { continue }
                let bytes = CacheDirectorySupport.directorySize(of: folder)
                promptsBytes += bytes
                rows.append(["fingerprint": name, "bytes": bytes])
                if clear { try manager.removeItem(at: folder) }
            }
            if clear {
                for indexName in ["index.sqlite", "index.sqlite-wal", "index.sqlite-shm"] {
                    let indexURL = promptsRoot.appendingPathComponent(indexName)
                    if manager.fileExists(atPath: indexURL.path) {
                        try? manager.removeItem(at: indexURL)
                    }
                }
            }
        }

        let requestsUsage = RecordedRequestsStore.usage(in: configuration.cacheDirectory)
        let requestsBytes = clear ? RecordedRequestsStore.clear(in: configuration.cacheDirectory) : requestsUsage.bytes
        let tokenizersBytes =
            clear
            ? RecordedRequestsStore.clearTokenizers(in: configuration.cacheDirectory)
            : RecordedRequestsStore.tokenizersBytes(in: configuration.cacheDirectory)
        let total = promptsBytes + requestsBytes + tokenizersBytes
        return [
            clear ? "cleared_bytes" : "bytes": total,
            "prompts_bytes": promptsBytes,
            "requests_bytes": requestsBytes,
            "requests_count": requestsUsage.count,
            "tokenizers_bytes": tokenizersBytes,
            "models": rows,
        ]
    }

    /// Validates `configuration` (models, TLS files, API keys) and sends `SIGHUP` to a running
    /// LaunchAgent daemon so live settings, keys, certificates, and models apply without restart.
    static func reload(
        configuration: Configuration,
        servicePID: () -> Int32? = { Commands.servicePID() },
        runLaunchctl: ([String]) throws -> String = { try LaunchAgent.runSystemLaunchctl($0) }
    ) throws -> [String: Any] {
        // Validate every configured profile, checkpoint list, TLS cert/key, and API key before signaling.
        for (table, profileSettings) in configuration.profiles {
            try ModelCatalog.validateProfileSettings(table: table, settings: profileSettings)
        }
        _ = try ModelCatalog(configuration)
        if let tls = configuration.tls {
            _ = try TLSContextBuilder.makeTLSContext(tls, logWarnings: false)
            _ = try APIKeyStore.read(at: tls.apiKeyFile)
        }
        if let http = configuration.http {
            _ = try APIKeyStore.read(at: http.apiKeyFile)
        }
        guard let pid = servicePID() else {
            return ["status": "not running", "reloaded": false]
        }
        _ = try runLaunchctl(["kill", "SIGHUP", "\(LaunchAgent.domain)/\(LaunchAgent.label)"])
        return ["status": "reloaded", "reloaded": true, "pid": Int(pid)]
    }

    /// Sends `SIGHUP` to a running LaunchAgent daemon when one is active, returning true if signaled.
    @discardableResult
    static func reloadIfRunning(
        servicePID: () -> Int32? = { Commands.servicePID() },
        runLaunchctl: ([String]) throws -> String = { try LaunchAgent.runSystemLaunchctl($0) }
    ) -> Bool {
        guard servicePID() != nil else { return false }
        return (try? runLaunchctl(["kill", "SIGHUP", "\(LaunchAgent.domain)/\(LaunchAgent.label)"])) != nil
    }
}
