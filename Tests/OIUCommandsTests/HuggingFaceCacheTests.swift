import Foundation
import Testing

@testable import OIUCommands
@testable import OIUConfig

/// Checks where oiu looks for models without settings, in the shell and under launchd. All folders and variables are made up, so the real cache and the real LaunchAgent stay out of it.
@Suite struct HuggingFaceCacheTests {
    /// Each variable wins over the ones after it, and an empty one counts as not set.
    @Test func followsTheOrderOfTheHuggingFaceTools() {
        /// The path and the variable that the lookup gives.
        func lookup(_ environment: [String: String]) -> [String?] {
            let cache = HuggingFaceCache(environment: environment)
            return [cache.path, cache.variable]
        }
        var environment = [
            "HF_HUB_CACHE": "/hub-cache/", "HUGGINGFACE_HUB_CACHE": "/old-name", "HF_HOME": "/home-of-hf",
            "XDG_CACHE_HOME": "/xdg",
        ]
        #expect(lookup(environment) == ["/hub-cache", "HF_HUB_CACHE"])
        environment["HF_HUB_CACHE"] = ""
        #expect(lookup(environment) == ["/old-name", "HUGGINGFACE_HUB_CACHE"])
        environment["HUGGINGFACE_HUB_CACHE"] = nil
        #expect(lookup(environment) == ["/home-of-hf/hub", "HF_HOME"])
        environment["HF_HOME"] = nil
        #expect(lookup(environment) == ["/xdg/huggingface/hub", "XDG_CACHE_HOME"])
        #expect(lookup([:]) == [Configuration.expand("~/.cache/huggingface/hub"), nil])
        #expect(lookup(["HF_HOME": "~/hf"]) == [Configuration.expand("~/hf/hub"), "HF_HOME"])
    }

    /// The Hugging Face tools replace variables in the values. The LaunchAgent does not have the other variables, so the installation saves the result.
    @Test func replacesVariablesInTheValues() {
        var environment = ["DISK": "/disk", "HF_HOME": "$DISK/${NAME}/$GONE", "NAME": "hf $DISK"]
        #expect(HuggingFaceCache(environment: environment).path == "/disk/hf /disk/$GONE/hub")
        environment["HUGGINGFACE_HUB_CACHE"] = "${DISK}/old"
        #expect(HuggingFaceCache(environment: environment).path == "/disk/old")
        #expect(
            HuggingFaceCache.variables(in: environment) == [
                "HUGGINGFACE_HUB_CACHE": "/disk/old", "HF_HOME": "/disk/hf /disk/$GONE",
            ])
    }

    /// A model that the settings name by its full name comes from the same cache, and a folder in the settings replaces it.
    @Test func settingsReplaceTheCache() throws {
        let environment = ["HF_HUB_CACHE": "/hub"]
        let named = try Configuration.resolve(values: ["model": "a/Model"], flags: [:], environment: environment)
        #expect(named.searchDirectory == "/hub")
        #expect(named.modelsDirectory == nil)
        let own = try Configuration.resolve(
            values: ["models_directory": "/own"], flags: [:], environment: environment)
        #expect(own.modelsDirectory == "/own")
        #expect(own.searchDirectory == "/own")
        #expect(own.defaultCache == nil)
    }

    /// `oiu settings` shows the folder and the variable that gave it. With a LaunchAgent, those of its installation count, because the daemon does not see the shell.
    @Test func settingsShowTheFolder() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-hf-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("config.toml")
        /// The value and the source of `models_directory`.
        func row(_ settings: Settings) throws -> [String] {
            let row = try #require(try settings.report(key: "models_directory", describe: false).first)
            return ["\(row["value"] ?? "")", "\(row["source"] ?? "")"]
        }
        let shell = ["HF_HOME": "\(root.path)/shell"]
        try Data().write(to: file)
        #expect(
            try row(Settings(explicit: file.path, shell: shell)) == ["\(root.path)/shell/hub", "HF_HOME"])
        let installed: [String: Any] = [
            "ProgramArguments": ["/bin/oiud", "serve", "--config", file.path], "WorkingDirectory": root.path,
            "EnvironmentVariables": ["HF_HUB_CACHE": "\(root.path)/installed"],
        ]
        let settings = try Settings(explicit: nil, installed: installed, shell: shell)
        #expect(try row(settings) == ["\(root.path)/installed", "HF_HUB_CACHE in the LaunchAgent"])

        let warning = try #require(Commands.movedCacheWarning(settings.configuration, shell: shell))
        #expect(warning.contains("\(root.path)/installed"))
        #expect(warning.contains("\(root.path)/shell/hub because of HF_HOME"))
        #expect(
            Commands.movedCacheWarning(settings.configuration, shell: ["HF_HUB_CACHE": "\(root.path)/installed/"])
                == nil)

        // With `--config`, the settings use the shell. The daemon still uses its own variables when it reads the same file.
        let explicit = try Settings(explicit: "\(root.path)/./config.toml", installed: installed, shell: shell)
        #expect(try row(explicit) == ["\(root.path)/shell/hub", "HF_HOME"])
        #expect(Commands.movedCacheWarning(explicit.configuration, shell: shell) == nil)
        let service = try #require(Commands.serviceConfiguration(for: explicit, installed: installed))
        #expect(Commands.movedCacheWarning(service, shell: shell) == warning)
        let otherFile = root.appendingPathComponent("other.toml")
        try Data().write(to: otherFile)
        let other = try Settings(explicit: otherFile.path, installed: installed, shell: shell)
        #expect(Commands.serviceConfiguration(for: other, installed: installed) == nil)
        #expect(Commands.serviceConfiguration(for: explicit, installed: nil) == nil)
        try Data("models_directory = \"/own\"".utf8).write(to: file)
        let own = try Settings(explicit: nil, installed: installed, shell: shell)
        #expect(try row(own) == ["/own", file.path])
        #expect(Commands.movedCacheWarning(own.configuration, shell: shell) == nil)
    }

    /// The error for a new user names the folder and the download command, and says why it skips what is there.
    @Test func explainsAnEmptyCache() throws {
        let cache = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-hf-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: cache) }
        /// The message for the present cache.
        func message(_ values: [String: Any] = [:]) throws -> String {
            let configuration = try Configuration.resolve(
                values: values, flags: [:], environment: ["HF_HUB_CACHE": cache.path])
            return try #require(throws: ConfigurationError.self) { try ModelCatalog(configuration) }.message
        }
        #expect(try message().contains("no models to serve in \(cache.path)."))
        #expect(try message().contains("hf download mlx-community/Qwen3.5-4B-OptiQ-4bit"))
        #expect(try !message().contains("Skipped"))
        try Self.addModel("a/Speech", type: "whisper", to: cache)
        #expect(try message().contains("Skipped: a/Speech (unsupported model type whisper)"))
        try Self.addModel("a/Model", to: cache)
        #expect(
            try message(["models": ["a/Model": ["enabled": false]]]).contains("Turned off in the settings: a/Model."))
    }

    /// launchd passes on no variables, so the installation saves those of the cache and no others. A change of the listeners keeps them.
    @Test func theLaunchAgentKeepsTheVariables() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-hf-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.addModel("a/Model", to: root.appendingPathComponent("hf/hub"))
        let program = root.appendingPathComponent("source/oiu")
        try FileManager.default.createDirectory(
            at: program.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("program".utf8).write(to: program)
        let propertyListFile = root.appendingPathComponent("local.oiu.plist")
        var environment = LaunchAgent.Environment(
            propertyListFile: propertyListFile, programDirectory: root.appendingPathComponent("bin"),
            logFile: root.appendingPathComponent("oiu.log"), sourceExecutable: program, domain: "gui/501",
            runLaunchctl: { arguments in
                if arguments.first == "print" { throw ConfigurationError(message: "not loaded") }
                return ""
            },
            waitForSocket: { _ in true })
        let arguments = [
            "--config", root.appendingPathComponent("config.toml").path,
            "--socket", root.appendingPathComponent("oiu.sock").path,
            "--cache-directory", root.appendingPathComponent("cache").path,
        ]
        /// The variables in the installed property list.
        func saved() throws -> [String: String]? {
            let contents = try PropertyListSerialization.propertyList(
                from: Data(contentsOf: propertyListFile), format: nil)
            return (contents as? [String: Any])?["EnvironmentVariables"] as? [String: String]
        }
        environment.variables = ["HF_HOME": "\(root.path)/hf", "HF_TOKEN": "secret", "XDG_CACHE_HOME": ""]
        try LaunchAgent.install(arguments: arguments, environment: environment)
        #expect(try saved() == ["HF_HOME": "\(root.path)/hf"])

        // The other folder has no models, so an installation with it would fail.
        environment.variables = ["HF_HOME": "\(root.path)/other"]
        try LaunchAgent.reinstall(arguments: arguments, environment: environment)
        #expect(try saved() == ["HF_HOME": "\(root.path)/hf"])
        #expect(throws: ConfigurationError.self) {
            try LaunchAgent.install(arguments: arguments, environment: environment)
        }
        #expect(try saved() == ["HF_HOME": "\(root.path)/hf"])
    }

    /// Adds an entry with empty weights to the folder `cache`.
    private static func addModel(_ name: String, type: String = "llama", to cache: URL) throws {
        let entry = cache.appendingPathComponent("models--" + name.replacingOccurrences(of: "/", with: "--"))
        let snapshot = entry.appendingPathComponent("snapshots/aaaa")
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "model.safetensors"] {
            try Data(#"{"model_type":"\#(type)"}"#.utf8).write(to: snapshot.appendingPathComponent(file))
        }
    }
}
