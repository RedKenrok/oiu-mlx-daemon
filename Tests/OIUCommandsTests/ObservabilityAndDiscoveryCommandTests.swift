import Foundation
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUServer

/// Unit tests for `observability.md` and `discovery.md` CLI and LaunchAgent behaviour:
/// unified-log plist cleanup, legacy log deletion on install, `endpoint.json` lifecycle,
/// `oiu env`, and `oiu logs`.
struct ObservabilityAndDiscoveryCommandTests {
    /// LaunchAgent plist omits `StandardOutPath`/`StandardErrorPath`, `install` deletes any legacy
    /// `oiu.log` and writes `endpoint.json`, and `uninstall` removes `endpoint.json`.
    @Test func installRemovesLegacyLogAndManagesEndpointDiscoveryFile() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-disc-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let modelDir = root.appendingPathComponent("ModelA")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "weights.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDir.appendingPathComponent(file))
        }
        let apiKeyFile = root.appendingPathComponent("api-key")
        try Data("super-secret-api-key\n".utf8).write(to: apiKeyFile)
        let sourceBin = root.appendingPathComponent("source-oiu")
        try Data("bin".utf8).write(to: sourceBin)
        let legacyLog = root.appendingPathComponent("oiu.log")
        try Data("old log line\n".utf8).write(to: legacyLog)
        let plistFile = root.appendingPathComponent("local.oiu.plist")
        let programDir = root.appendingPathComponent("bin")
        let endpointFile = root.appendingPathComponent("endpoint.json")
        let socketPath = root.appendingPathComponent("oiu.sock").path

        let environment = LaunchAgent.Environment(
            propertyListFile: plistFile,
            programDirectory: programDir,
            logFile: legacyLog,
            endpointFile: endpointFile,
            sourceExecutable: sourceBin,
            domain: "gui/501",
            runLaunchctl: { args in
                if args.first == "print" { throw ConfigurationError(message: "not loaded") }
                return ""
            },
            waitForSocket: { _ in true })

        try LaunchAgent.install(
            arguments: [
                "--config", root.appendingPathComponent("config.toml").path,
                "--model", modelDir.path,
                "--socket", socketPath,
                "--cache-directory", root.appendingPathComponent("cache").path,
                "--http-port", "18080",
                "--http-api-key-file", apiKeyFile.path,
            ],
            environment: environment)

        // Plist no longer redirects stdout/stderr to oiu.log, and legacy log was removed.
        let plist =
            try #require(
                try PropertyListSerialization.propertyList(from: Data(contentsOf: plistFile), format: nil)
                    as? [String: Any])
        #expect(plist["StandardOutPath"] == nil)
        #expect(plist["StandardErrorPath"] == nil)
        #expect(!FileManager.default.fileExists(atPath: legacyLog.path))

        // endpoint.json holds socket, APIs, HTTP URL, and key path, never the secret key itself.
        let rawDiscovery = try String(contentsOf: endpointFile, encoding: .utf8)
        #expect(!rawDiscovery.contains("super-secret-api-key"))
        let discovery = try #require(EndpointDiscovery.read(from: endpointFile))
        #expect(discovery["version"] as? Int == 1)
        #expect(discovery["socket"] as? String == socketPath)
        let http = try #require(discovery["http"] as? [String: Any])
        #expect(http["url"] as? String == "http://127.0.0.1:18080")
        #expect(http["api_key_file"] as? String == apiKeyFile.path)

        // Uninstall removes endpoint.json cleanly.
        try LaunchAgent.uninstall(environment: environment)
        #expect(!FileManager.default.fileExists(atPath: endpointFile.path))
    }

    /// `oiu env` prints only `OIU_SOCKET` plus a hint when loopback HTTP is off, and adds
    /// `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` when loopback HTTP is enabled.
    @Test func envCommandOutputsSocketAndLoopbackURLs() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-env-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let socketOnlyConfig = root.appendingPathComponent("socket-only.toml")
        try Data("socket = \"/tmp/my oiu.sock\"\n".utf8).write(to: socketOnlyConfig)
        let socketOnly = try #require(try Commands.report(["env", "--config", socketOnlyConfig.path]))
        let socketOnlyShell = try #require(socketOnly["env_shell"] as? String)
        #expect(socketOnlyShell.contains("export OIU_SOCKET='/tmp/my oiu.sock'"))
        #expect(!socketOnlyShell.contains("OPENAI_BASE_URL"))
        #expect(socketOnlyShell.contains("# HTTP clients need"))

        let keyFile = root.appendingPathComponent("key")
        try Data("k\n".utf8).write(to: keyFile)
        let httpConfig = root.appendingPathComponent("http.toml")
        try Data(
            """
            socket = "/tmp/oiu.sock"
            [http]
            port = 11435
            api_key_file = "\(keyFile.path)"
            """.utf8
        ).write(to: httpConfig)
        let withHTTP = try #require(try Commands.report(["env", "--config", httpConfig.path]))
        let withHTTPShell = try #require(withHTTP["env_shell"] as? String)
        #expect(withHTTPShell.contains("export OIU_SOCKET='/tmp/oiu.sock'"))
        #expect(withHTTPShell.contains("export OPENAI_BASE_URL='http://127.0.0.1:11435/v1'"))
        #expect(withHTTPShell.contains("export ANTHROPIC_BASE_URL='http://127.0.0.1:11435'"))
        let withHTTPJSON = try #require(withHTTP["env_json"] as? [String: Any])
        #expect(withHTTPJSON["openai_base_url"] as? String == "http://127.0.0.1:11435/v1")
        #expect(withHTTPJSON["anthropic_base_url"] as? String == "http://127.0.0.1:11435")
    }

    /// `oiu logs` queries the `local.oiu` unified log subsystem and strips header boilerplate.
    @Test func logsCommandQueriesUnifiedLogSubsystem() throws {
        var capturedArguments: [String] = []
        let report = try Commands.logs(
            follow: false,
            runLogCommand: { arguments in
                capturedArguments = arguments
                return (
                    0,
                    """
                    Filtering the log data using "subsystem == \\"local.oiu\\""
                    Timestamp                       Ty Process[PID:TID]
                    2026-12-19 20:00:00.000 Df oiu[123:456] [local.oiu:server] req=req_abc request queue=0.00s
                    """
                )
            })
        #expect(capturedArguments.contains("show"))
        #expect(capturedArguments.contains("subsystem == \"local.oiu\""))
        let output = try #require(report?["logs"] as? String)
        #expect(output.contains("req=req_abc"))
        #expect(!output.contains("Filtering the log data"))
    }
}
