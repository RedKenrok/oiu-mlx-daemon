import Foundation
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// Tests for `bugs-commands.md`: `calibrate` locking and search edge cases, `settings` validation,
/// symlinks, and unchanged no-ops, foreground `status`, outdated binary warnings, `install` socket
/// verification and rollback error reporting, `remote` settings restore, missing `logs`, and
/// `models template` size limits.
struct CommandBugTests {
    /// Creates an isolated temporary directory for one test.
    private static func temporaryDirectory(_ label: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-\(label)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// `calibrate` never connects to the socket when a LaunchAgent plist is installed, and refuses
    /// when `launchctl` reports a running daemon.
    @Test func calibrateNeverProbesSocketWhenLaunchAgentIsInstalled() throws {
        let directory = try Self.temporaryDirectory("cal-lock")
        defer { try? FileManager.default.removeItem(at: directory) }
        var model = Configuration()
        model.cacheDirectory = directory.path
        model.socket = directory.appendingPathComponent("oiu.sock").path

        var probed = false
        let lock = try Calibration.acquireExclusiveDaemonLock(
            model: model,
            isLaunchAgentInstalled: { true },
            servicePID: { nil },
            otherModelPrograms: { [] },
            socketAnswers: { _ in
                probed = true
                return true
            })
        #expect(!probed)
        _ = lock

        // When launchctl reports a running daemon, calibrate refuses without touching the socket.
        #expect(throws: ConfigurationError.self) {
            _ = try Calibration.acquireExclusiveDaemonLock(
                model: model,
                isLaunchAgentInstalled: { true },
                servicePID: { 9999 },
                otherModelPrograms: { [] },
                socketAnswers: { _ in
                    probed = true
                    return false
                })
        }
        #expect(!probed)
    }

    /// Calibration handles special tokens at ID 0, small windows (512, 4096, 8192, 65536),
    /// early stops, repeated confirming failures, and builds its usage text from `share`.
    @Test func calibrationEdgeCasesAndSearchWindows() async throws {
        // Usage text reflects `share` (95%).
        #expect(Calibration.usage.contains("95%"))

        // Special token at ID 0 must not produce vocabulary 0 or crash random token sampling.
        let folder = try Self.temporaryDirectory("cal-tok0")
        defer { try? FileManager.default.removeItem(at: folder) }
        let tokJSON = """
            {
              "added_tokens": [{"id": 0, "content": "<pad>"}, {"id": 1, "content": "<eos>"}],
              "model": {"vocab": {"<pad>": 0, "<eos>": 1, "a": 2, "b": 3, "c": 4}}
            }
            """
        try Data(tokJSON.utf8).write(to: folder.appendingPathComponent("tokenizer.json"))
        #expect(Calibration.regularTokenCount(folder) == 3)
        let sampler = Calibration.randomTokenSampler(for: folder)
        let drawn = (0..<20).map { _ in sampler() }
        #expect(drawn.allSatisfy { $0 >= 2 && $0 <= 4 })

        // Small and large checkpoint limits all run trials and return valid windows.
        for limit in [512, 4096, 8192, 65_536] {
            var tried: [Int] = []
            let result = try await Calibration.searchWindow(checkpointLimit: limit) { length in
                tried.append(length)
                return length <= limit
            }
            #expect(!tried.isEmpty)
            #expect(result.largestPrompt > 0)
            #expect(result.contextWindow > 0 && result.contextWindow <= limit)
        }

        // Repeated confirming failures stop with a clear error instead of looping down to <= 0.
        var passSearch = true
        await #expect(throws: ConfigurationError.self) {
            _ = try await Calibration.searchWindow(checkpointLimit: 8192) { length in
                if passSearch {
                    passSearch = false
                    return length <= 4096
                }
                return false
            }
        }
    }

    /// `settings set` validates per-model profile keys in single-model mode, allows unrelated edits
    /// when the models directory is empty, preserves symlinks (file and folder), refuses group-writable symlink
    /// targets, and leaves the file byte-for-byte unchanged when values already match.
    @Test func settingsValidationSymlinksAndUnchangedNoOp() throws {
        let directory = try Self.temporaryDirectory("settings-bugs")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)

        let emptyModels = directory.appendingPathComponent("empty-models")
        try FileManager.default.createDirectory(at: emptyModels, withIntermediateDirectories: true)

        // 1. Single-model mode refuses invalid per-model `mtp_drafts = 16`, leaving file intact.
        let singleConfig = directory.appendingPathComponent("single.toml")
        let initialSingle = "model = \"/tmp/fake\"\nexit_after = 600\n"
        try Data(initialSingle.utf8).write(to: singleConfig)
        #expect(throws: ConfigurationError.self) {
            try Settings.edit(file: singleConfig, arguments: ["models.Example.mtp_drafts", "16"], unset: false)
        }
        #expect(try String(contentsOf: singleConfig, encoding: .utf8) == initialSingle)

        // 2. Unrelated edit (`exit_after`) succeeds even when `models_directory` is empty.
        let emptyDirConfig = directory.appendingPathComponent("empty-dir.toml")
        try Data("models_directory = \"\(emptyModels.path)\"\nexit_after = 600\n".utf8).write(to: emptyDirConfig)
        let changed = try Settings.edit(file: emptyDirConfig, arguments: ["exit_after", "300"], unset: false)
        #expect(changed == true)

        // 3. Setting the current value leaves the file untouched and returns unchanged (`false`).
        let beforeBytes = try Data(contentsOf: emptyDirConfig)
        let beforeMtime =
            try FileManager.default.attributesOfItem(atPath: emptyDirConfig.path)[.modificationDate] as? Date
        let unchanged = try Settings.edit(file: emptyDirConfig, arguments: ["exit_after", "300"], unset: false)
        #expect(unchanged == false)
        #expect(try Data(contentsOf: emptyDirConfig) == beforeBytes)
        let afterMtime =
            try FileManager.default.attributesOfItem(atPath: emptyDirConfig.path)[.modificationDate] as? Date
        #expect(beforeMtime == afterMtime)

        // 4. Symlinked file stays a symlink and writes through to its target.
        let dotfilesDir = directory.appendingPathComponent("dotfiles")
        try FileManager.default.createDirectory(
            at: dotfilesDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let realFile = dotfilesDir.appendingPathComponent("config.toml")
        try Data("exit_after = 600\n".utf8).write(to: realFile)
        let linkedFile = directory.appendingPathComponent("linked.toml")
        try FileManager.default.createSymbolicLink(at: linkedFile, withDestinationURL: realFile)
        #expect(try Settings.edit(file: linkedFile, arguments: ["exit_after", "450"], unset: false) == true)
        var linkStat = stat()
        #expect(lstat(linkedFile.path, &linkStat) == 0 && (linkStat.st_mode & S_IFMT) == S_IFLNK)
        #expect(try String(contentsOf: realFile, encoding: .utf8).contains("exit_after = \"450s\""))

        // 5. Symlinked config directory stays a symlink and writes through to its target.
        let linkedFolder = directory.appendingPathComponent("linked-config-dir")
        try FileManager.default.createSymbolicLink(at: linkedFolder, withDestinationURL: dotfilesDir)
        let fileInLinkedFolder = linkedFolder.appendingPathComponent("config.toml")
        #expect(try Settings.edit(file: fileInLinkedFolder, arguments: ["exit_after", "500"], unset: false) == true)
        var dirLinkStat = stat()
        #expect(lstat(linkedFolder.path, &dirLinkStat) == 0 && (dirLinkStat.st_mode & S_IFMT) == S_IFLNK)
        #expect(try String(contentsOf: realFile, encoding: .utf8).contains("exit_after = \"500s\""))

        // 6. Symlink into a group-writable folder is refused.
        let sharedDir = directory.appendingPathComponent("group-writable")
        try FileManager.default.createDirectory(at: sharedDir, withIntermediateDirectories: true)
        chmod(sharedDir.path, 0o775)
        let unsafeTarget = sharedDir.appendingPathComponent("config.toml")
        try Data("exit_after = 600\n".utf8).write(to: unsafeTarget)
        let unsafeLink = directory.appendingPathComponent("unsafe.toml")
        try FileManager.default.createSymbolicLink(at: unsafeLink, withDestinationURL: unsafeTarget)
        #expect(throws: ConfigurationError.self) {
            try Settings.edit(file: unsafeLink, arguments: ["exit_after", "200"], unset: false)
        }
    }

    /// `oiu status` detects a foreground daemon started with `oiu serve` via `daemon.json`, and
    /// both `status` and `doctor` warn when the installed LaunchAgent binary is outdated.
    @Test func statusDetectsForegroundDaemonAndVersionMismatch() throws {
        let directory = try Self.temporaryDirectory("status-fg")
        defer { try? FileManager.default.removeItem(at: directory) }
        let state = DaemonState(cacheDirectory: directory.path)
        state.publish()
        state.update { $0.model = "Qwen3.5-0.8B" }

        let report = Commands.status(
            cacheDirectory: directory.path,
            propertyListExists: { true },
            launchctlPrint: { nil },
            readInstalledVersion: { ("0.0.1", "oldrev") },
            isProcessAlive: { $0 == getpid() })
        #expect(report["state"] as? String == "running (foreground)")
        #expect(report["pid"] as? Int == Int(getpid()))
        #expect(report["model"] as? String == "Qwen3.5-0.8B")
        let warning = try #require(report["warning"] as? String)
        #expect(warning.contains("run oiu install to update it"))
    }

    /// `oiu install` fails and rolls back when launchd never creates the socket, and surfaces
    /// rollback errors when rollback itself fails.
    @Test func installFailsWhenSocketMissingAndSurfacesRollbackErrors() throws {
        let directory = try Self.temporaryDirectory("install-sock")
        defer { try? FileManager.default.removeItem(at: directory) }
        let modelDir = directory.appendingPathComponent("model")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "weights.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDir.appendingPathComponent(file))
        }
        let programDir = directory.appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: programDir, withIntermediateDirectories: true)
        let installedBin = programDir.appendingPathComponent("oiu")
        try Data("v1".utf8).write(to: installedBin)
        let v2Bin = directory.appendingPathComponent("v2")
        try Data("v2".utf8).write(to: v2Bin)
        let plistURL = directory.appendingPathComponent("local.oiu.plist")
        try Data("<plist>v1</plist>".utf8).write(to: plistURL)

        let noSocketEnv = LaunchAgent.Environment(
            propertyListFile: plistURL,
            programDirectory: programDir,
            logFile: directory.appendingPathComponent("oiu.log"),
            sourceExecutable: v2Bin,
            domain: "gui/501",
            runLaunchctl: { args in
                if args.first == "print" { throw ConfigurationError(message: "not loaded") }
                return ""
            },
            waitForSocket: { _ in false })

        #expect(throws: ConfigurationError.self) {
            try LaunchAgent.install(
                arguments: [
                    "--config", directory.appendingPathComponent("config.toml").path,
                    "--model", modelDir.path,
                    "--socket", directory.appendingPathComponent("oiu.sock").path,
                    "--cache-directory", directory.appendingPathComponent("cache").path,
                ],
                environment: noSocketEnv)
        }
        // Previous binary and plist were restored because backup survived until socket verification.
        #expect(try Data(contentsOf: installedBin) == Data("v1".utf8))
        #expect(try Data(contentsOf: plistURL) == Data("<plist>v1</plist>".utf8))

        // Rollback failure is surfaced instead of swallowed.
        var bootstrapCount = 0
        var printCount = 0
        let rollbackFailsEnv = LaunchAgent.Environment(
            propertyListFile: plistURL,
            programDirectory: programDir,
            logFile: directory.appendingPathComponent("oiu.log"),
            sourceExecutable: v2Bin,
            domain: "gui/501",
            runLaunchctl: { args in
                if args.first == "print" {
                    printCount += 1
                    if printCount == 1 { return "loaded" }
                    throw ConfigurationError(message: "unloaded")
                }
                if args.first == "bootstrap" {
                    bootstrapCount += 1
                    throw ConfigurationError(message: "bootstrap failed #\(bootstrapCount)")
                }
                return ""
            },
            waitForSocket: { _ in true })
        do {
            try LaunchAgent.install(
                arguments: [
                    "--config", directory.appendingPathComponent("config.toml").path,
                    "--model", modelDir.path,
                    "--socket", directory.appendingPathComponent("oiu.sock").path,
                    "--cache-directory", directory.appendingPathComponent("cache").path,
                ],
                environment: rollbackFailsEnv)
            Issue.record("expected install and rollback failure")
        } catch let error as ConfigurationError {
            #expect(error.message.contains("rollback also failed"))
        }
    }

    /// `oiu remote` restores the previous settings file when reinstalling the LaunchAgent fails.
    @Test func remoteRestoresSettingsWhenReinstallFails() throws {
        let directory = try Self.temporaryDirectory("remote-restore")
        defer { try? FileManager.default.removeItem(at: directory) }
        let modelDir = directory.appendingPathComponent("model")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "weights.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDir.appendingPathComponent(file))
        }
        let configFile = directory.appendingPathComponent("config.toml")
        let original = "model = \"\(modelDir.path)\"\n"
        try Data(original.utf8).write(to: configFile)

        let settings = try Settings(explicit: configFile.path)
        let failingEnv = RemoteCommand.Environment(
            runTailscale: { _ in "" },
            localHostName: { "box.local" },
            localAddresses: { ["127.0.0.1"] },
            isLaunchAgentInstalled: { true },
            installedArguments: { ["--model", modelDir.path] },
            reinstallLaunchAgent: { _ in throw ConfigurationError(message: "simulated reinstall failure") },
            now: { Date() })

        #expect(throws: ConfigurationError.self) {
            _ = try RemoteCommand.run(
                ["enable", "--local", "--port", "8443"],
                settings: settings, explicitConfig: nil, environment: failingEnv)
        }
        #expect(try String(contentsOf: configFile, encoding: .utf8) == original)
    }

    /// `oiu logs` reports a clean message when the unified log has no entries yet, and
    /// `oiu models template` refuses responses larger than 1 MiB.
    @Test func logsMissingFileAndTemplateSizeLimit() async throws {
        let directory = try Self.temporaryDirectory("logs-tpl")
        defer { try? FileManager.default.removeItem(at: directory) }
        let report = try Commands.logs(
            follow: false,
            runLogCommand: { _ in
                (0, "Filtering the log data using \"subsystem == \\\"local.oiu\\\"\"\nTimestamp Ty PID\n")
            })
        #expect((report?["logs"] as? String)?.contains("no log entries in the last hour") == true)

        let modelDir = directory.appendingPathComponent("ModelB")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        try Data("---\nbase_model: org/base\n---\n".utf8).write(to: modelDir.appendingPathComponent("README.md"))
        let configFile = directory.appendingPathComponent("config.toml")
        var model = Configuration()
        model.model = modelDir.path
        let oversized = Data(repeating: 0x41, count: ChatTemplateFetcher.maxResponseBytes + 1)
        await #expect(throws: ConfigurationError.self) {
            _ = try await ChatTemplateFetcher.fetch(
                for: model, settingsFile: configFile,
                fetcher: { url in
                    if url.path.contains("/api/models/") {
                        return (
                            Data(
                                #"[{"type":"file","path":"chat_template.jinja","lastCommit":{"id":"0123456789abcdef"}}]"#
                                    .utf8),
                            200
                        )
                    }
                    return (oversized, 200)
                })
        }
    }

    /// `oiu models template` saves the fetched template outside the checkpoint folder and clears the `oiu status` warning.
    @Test func modelsTemplateFetchesSavesOutsideCheckpointAndClearsWarning() async throws {
        let root = try Self.temporaryDirectory("models-tpl")
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("TestTiktoken")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent("config.json"))
        try Data().write(to: folder.appendingPathComponent("model.safetensors"))

        var lines: [String] = []
        for byte in 0..<256 {
            lines.append("\(Data([UInt8(byte)]).base64EncodedString()) \(byte)")
        }
        for (text, rank) in [("he", 256), ("lo", 257), ("hel", 258), ("hello", 259), ("world", 260)] {
            lines.append("\(Data(text.utf8).base64EncodedString()) \(rank)")
        }
        try Data((lines.joined(separator: "\r\n") + "\r\n").utf8).write(
            to: folder.appendingPathComponent("tiktoken.model"))

        let tokenizerConfig: [String: Any] = [
            "tokenizer_class": "Qwen4Tokenizer",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "clean_up_tokenization_spaces": false,
            "pretokenize_regex": #"\S+|\s+"#,
            "added_tokens_decoder": [
                "261": [
                    "content": "<|endoftext|>", "lstrip": false, "normalized": false, "rstrip": false,
                    "single_word": false, "special": true,
                ],
                "262": [
                    "content": "<|im_start|>", "lstrip": false, "normalized": false, "rstrip": false,
                    "single_word": false, "special": true,
                ],
                "263": [
                    "content": "<|im_end|>", "lstrip": false, "normalized": false, "rstrip": false,
                    "single_word": false, "special": true,
                ],
            ],
        ]
        try JSONSerialization.data(withJSONObject: tokenizerConfig).write(
            to: folder.appendingPathComponent("tokenizer_config.json"))
        let readme = "---\nlibrary_name: mlx\nbase_model: ExampleOrg/Example-Model\n---\n\n# Example\n"
        try Data(readme.utf8).write(to: folder.appendingPathComponent("README.md"))

        let configFile = root.appendingPathComponent("config.toml")
        try Data("models_directory = \"\(root.path)\"\n".utf8).write(to: configFile)

        let tokenizer = TokenizerBridge(upstream: try TiktokenTokenizer.deriveTokenizer(from: folder))
        let renderError = #expect(throws: APIError.self) {
            _ = try PromptRenderer(modelDirectory: folder, tokenizer: tokenizer, modelName: "TestTiktoken")
        }
        #expect(renderError?.message.contains("oiu models template TestTiktoken") == true)
        #expect(renderError?.message.contains("ExampleOrg/Example-Model") == true)
        #expect(renderError?.message.contains("models.TestTiktoken.chat_template") == true)

        let beforeStatus = try Commands.report(["status", "--config", configFile.path])
        let warning = try #require(beforeStatus?["warning"] as? String)
        #expect(warning.contains("oiu models template TestTiktoken"))
        #expect(warning.contains("ExampleOrg/Example-Model"))

        let commitHash = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
        let jinjaSource =
            "{% for message in messages %}<|im_start|>{{ message.role }}:{{ message.content }}<|im_end|>{% endfor %}"
        let mockFetcher: ChatTemplateFetcher.DataFetcher = { url in
            if url.absoluteString
                == "https://huggingface.co/api/models/ExampleOrg/Example-Model/tree/main?recursive=true&expand=true"
            {
                let json = """
                    [{"type":"file","path":"encoding.py"},{"type":"file","path":"tokenizer-compat/chat_template.jinja","lastCommit":{"id":"\(commitHash)"}}]
                    """
                return (Data(json.utf8), 200)
            }
            if url.absoluteString
                == "https://huggingface.co/ExampleOrg/Example-Model/raw/\(commitHash)/tokenizer-compat/chat_template.jinja"
            {
                return (Data(jinjaSource.utf8), 200)
            }
            return (Data(), 404)
        }

        // Declining confirmation aborts before downloading.
        var declinedArgs = ["TestTiktoken", "--config", configFile.path]
        await #expect(throws: ConfigurationError.self) {
            _ = try await Commands.modelsTemplateReport(
                &declinedArgs, fetcher: mockFetcher, confirm: { _ in false })
        }

        var arguments = ["TestTiktoken", "--config", configFile.path]
        let fetched = try await Commands.modelsTemplateReport(
            &arguments, fetcher: mockFetcher, confirm: { $0 == "ExampleOrg/Example-Model" })
        let savedPath = try #require(fetched["saved"] as? String)
        let digest = try #require(fetched["sha256"] as? String)
        #expect(fetched["commit"] as? String == commitHash)
        #expect(fetched["status"] as? String == "created")
        #expect(
            fetched["source"] as? String
                == "https://huggingface.co/ExampleOrg/Example-Model/blob/\(commitHash)/tokenizer-compat/chat_template.jinja"
        )
        #expect(fetched["setting"] as? String == "models.TestTiktoken.chat_template")
        #expect(!savedPath.hasPrefix(folder.path))
        #expect(!FileManager.default.fileExists(atPath: folder.appendingPathComponent("chat_template.jinja").path))
        #expect(FileManager.default.fileExists(atPath: savedPath + ".meta.json"))

        // Re-running with identical content reports unchanged; `--from` skips confirmation.
        var secondArgs = ["TestTiktoken", "--from", "ExampleOrg/Example-Model", "--config", configFile.path]
        let refetched = try await Commands.modelsTemplateReport(&secondArgs, fetcher: mockFetcher)
        #expect(refetched["status"] as? String == "unchanged")
        #expect(refetched["sha256"] as? String == digest)

        // `oiu settings get models.FOLDER.chat_template` shows commit and sha256.
        let settings = try Settings(explicit: configFile.path, installed: nil)
        let templateSetting = try settings.report(key: "models.TestTiktoken.chat_template", describe: false)
        let sourceNote = try #require(templateSetting.first?["source"] as? String)
        #expect(sourceNote.contains(commitHash))
        #expect(sourceNote.contains(digest))

        let afterStatus = try Commands.report(["status", "--config", configFile.path])
        let afterWarning = afterStatus?["warning"] as? String ?? ""
        #expect(!afterWarning.contains("chat_template") && !afterWarning.contains("TestTiktoken"))

        let loadedConfig = try Configuration.load(arguments: ["--config", configFile.path])
        let catalog = try ModelCatalog(loadedConfig)
        let model = try #require(catalog.model(named: "TestTiktoken"))
        #expect(model.chatTemplate == savedPath)

        let renderer = try PromptRenderer(
            modelDirectory: folder, tokenizer: tokenizer, chatTemplate: model.chatTemplate,
            modelName: model.resolvedModelID)
        let request = try ChatRequest.parse(
            Data("{\"model\":\"TestTiktoken\",\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}]}".utf8))
        let rendered = try renderer.render(request)
        #expect(rendered.tokens.contains(262))
        #expect(rendered.tokens.contains(259))
        #expect(rendered.tokens.contains(260))
        #expect(rendered.tokens.contains(263))
    }

    /// `oiu status` and `oiu doctor` verify that the sibling `oiud` executable exists and matches
    /// the running `oiu` CLI version and revision, and LaunchAgent version checks prefer `oiud`.
    @Test func siblingDaemonParityAndLaunchAgentExecutableChecks() throws {
        let directory = try Self.temporaryDirectory("daemon-parity")
        defer { try? FileManager.default.removeItem(at: directory) }

        let cliURL = directory.appendingPathComponent("oiu")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: cliURL)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: cliURL.path)

        // Missing sibling oiud produces a clear warning.
        let missing = Commands.siblingDaemonParity(
            currentExecutable: cliURL, currentVersion: "1.2.3", currentRevision: "abc1234")
        #expect(missing.status == "missing")
        #expect(missing.warning?.contains("sibling daemon binary not found") == true)

        // Create executable sibling oiud next to oiu.
        let daemonURL = directory.appendingPathComponent("oiud")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: daemonURL)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: daemonURL.path)

        // Matching version and revision reports ok with no warning.
        let matching = Commands.siblingDaemonParity(
            currentExecutable: cliURL,
            readVersion: { _ in ("1.2.3", "abc1234") },
            currentVersion: "1.2.3",
            currentRevision: "abc1234")
        #expect(matching.status == "ok (1.2.3 abc1234)")
        #expect(matching.warning == nil)

        // Mismatched revision reports mismatch and warning.
        let mismatched = Commands.siblingDaemonParity(
            currentExecutable: cliURL,
            readVersion: { _ in ("1.2.3", "old9999") },
            currentVersion: "1.2.3",
            currentRevision: "abc1234")
        #expect(mismatched.status == "mismatch (1.2.3 old9999)")
        #expect(mismatched.warning?.contains("old9999") == true)
        #expect(mismatched.warning?.contains("abc1234") == true)

        // Non-oiu executable (such as xctest) returns nil so tests do not report false warnings.
        let nonCLI = Commands.siblingDaemonParity(
            currentExecutable: directory.appendingPathComponent("xctest"),
            currentVersion: "1.2.3",
            currentRevision: "abc1234")
        #expect(nonCLI.status == nil)
        #expect(nonCLI.warning == nil)

        // LaunchAgent executable lookup prefers ProgramArguments[0] from plist, then oiud in directory.
        let plistURL = directory.appendingPathComponent("local.oiu.plist")
        let plistData = try PropertyListSerialization.data(
            fromPropertyList: ["ProgramArguments": [daemonURL.path, "serve"]], format: .xml, options: 0)
        try plistData.write(to: plistURL)
        #expect(
            Commands.installedLaunchAgentExecutable(propertyListFile: plistURL, programDirectory: directory).path
                == daemonURL.path)
        try FileManager.default.removeItem(at: plistURL)
        #expect(
            Commands.installedLaunchAgentExecutable(propertyListFile: plistURL, programDirectory: directory).path
                == daemonURL.path)

        // Both status and doctor surface sibling daemon warnings and doctor includes sibling_daemon.
        let statusReport = Commands.status(
            cacheDirectory: nil,
            propertyListExists: { false },
            launchctlPrint: { nil },
            siblingDaemonCheck: { mismatched })
        let statusWarning = try #require(statusReport["warning"] as? String)
        #expect(statusWarning.contains("old9999"))

        let modelDir = directory.appendingPathComponent("ModelA")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "model.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDir.appendingPathComponent(file))
        }
        var config = Configuration()
        config.model = modelDir.path
        config.socket = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-p.sock").path
        config.cacheDirectory = directory.appendingPathComponent("cache").path
        let catalog = try ModelCatalog(config)
        let doctorReport = try Commands.diagnose(
            config,
            catalog: catalog,
            live: false,
            propertyListExists: { false },
            siblingDaemonCheck: { mismatched },
            checkMetalToolchain: { (true, "Apple metal") })
        #expect(doctorReport["sibling_daemon"] as? String == "mismatch (1.2.3 old9999)")
        let doctorWarnings = try #require(doctorReport["warnings"] as? String)
        #expect(doctorWarnings.contains("old9999"))
    }
}
