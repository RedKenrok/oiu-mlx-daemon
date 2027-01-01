import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOHTTP1
import NIOPosix
import NIOSSL
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUProtocol
@testable import OIUServer

/// Tests for `settings.md` and `reload.md`:
/// single `SettingDescriptor` table, `--flag=value`, RAM-scaled defaults, `basic` before `tuning`
/// grouping, locked `Settings.edit`, and fake-engine live `reload()` (API keys, TLS certificate
/// swap, active stream survival, model-setting drain-and-exit, and invalid-file resilience).
struct SettingsAndReloadTests {
    /// Verifies RAM-scaled defaults, `--flag=value` parsing, and `basic` before `tuning` ordering.
    @Test func settingDescriptorsGroupBasicBeforeTuningAndScaleByRAM() throws {
        let small = Configuration.memoryDefaults(totalRAM: 8 << 30)
        let medium = Configuration.memoryDefaults(totalRAM: 32 << 30)
        let large = Configuration.memoryDefaults(totalRAM: 64 << 30)
        let huge = Configuration.memoryDefaults(totalRAM: 128 << 30)
        #expect(small == (32_768, .megabytes(512), 512))
        #expect(medium == (65_536, .gigabytes(2), 2048))
        #expect(large == (65_536, .gigabytes(4), 2048))
        #expect(huge == (65_536, .gigabytes(8), 2048))

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-set-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let configFile = root.appendingPathComponent("config.toml")
        try Data("exit_after = 900\n".utf8).write(to: configFile)

        let parsed = try Configuration.load(
            arguments: ["--config=\(configFile.path)", "--max-output-tokens=4096", "--queue-size", "16"])
        #expect(parsed.exitAfter.seconds == 900)
        #expect(parsed.maxOutputTokens == 4096)
        #expect(parsed.queueSize == 16)

        let settings = try Settings(explicit: configFile.path)
        let rows = try settings.report(key: nil, describe: true)
        let groups = rows.compactMap { $0["group"] as? String }
        let lastBasic = try #require(groups.lastIndex(of: "basic"))
        let firstTuning = try #require(groups.firstIndex(of: "tuning"))
        #expect(lastBasic < firstTuning)
    }

    /// Hot-reloading an API key switches new requests to the new key while an active stream keeps
    /// running, an invalid config file changes nothing, and a `context_window` change lets the
    /// active stream finish before ending the daemon cleanly.
    @Test func reloadSwapsAPIKeyPreservesActiveStreamIgnoresInvalidConfigAndDrainsOnModelChange() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-reload-\(UUID().uuidString)")
        let modelDir = try LazyModelTests.makeCheckpoint(in: root, name: "Alpha")
        let keyFile = root.appendingPathComponent("api-key")
        try Data("key-one\n".utf8).write(to: keyFile)
        let configFile = root.appendingPathComponent("config.toml")
        let socketPath = "/tmp/oiu-rel-\(UUID().uuidString.prefix(8)).sock"
        let httpPort = Int.random(in: 20_000..<40_000)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(atPath: socketPath)
        }

        func writeConfig(contextWindow: Int, keyPath: String = keyFile.path) throws {
            let toml = """
                model = "\(modelDir.path)"
                socket = "\(socketPath)"
                cache_directory = "\(root.appendingPathComponent("cache").path)"
                context_window = \(contextWindow)

                [http]
                port = \(httpPort)
                api_key_file = "\(keyPath)"
                """
            try Data(toml.utf8).write(to: configFile)
        }
        try writeConfig(contextWindow: 16_384)

        let gate = Gate()
        let engine = FakeHostedEngine(script: [.content("streamed-ok")], gate: gate)
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {},
            engineLoader: { _, _, _ in engine })
        let initialConfig = try Configuration.load(arguments: ["--config", configFile.path])
        let server = try Server(
            configuration: initialConfig, sockets: nil, readTimeout: .seconds(5),
            reloadArguments: ["--config", configFile.path], host: host)
        let running = Task { try await server.run() }
        for _ in 0..<250 where !FileManager.default.fileExists(atPath: socketPath) {
            try await Task.sleep(for: .milliseconds(20))
        }
        defer {
            gate.open()
            server.stop()
            Task { _ = try? await running.value }
        }

        // Start a streaming request held at `gate` before reloading.
        let streamBody = #"{"model":"Alpha","stream":true,"messages":[{"role":"user","content":"hold"}]}"#
        let activeStream = try await RawConnection(
            path: socketPath,
            request:
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(streamBody.utf8.count)\r\n\r\n\(streamBody)"
        )
        #expect(await activeStream.waitFor("200 OK"))
        for _ in 0..<100 where engine.started.withLockedValue({ $0 }) < 1 {
            try await Task.sleep(for: .milliseconds(10))
        }

        // 1. Rotate API key and reload: old key gets 401, new key gets 200, active stream stays open.
        try Data("key-two\n".utf8).write(to: keyFile)
        let keyReloaded = await server.reload()
        #expect(keyReloaded)
        var oldHead = HTTPRequestHead(version: .http1_1, method: .GET, uri: "/health")
        oldHead.headers.add(name: "Host", value: "localhost:\(httpPort)")
        oldHead.headers.add(name: "Authorization", value: "Bearer key-one")
        #expect(server.checkAccess(oldHead, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat)?.status == 401)
        var newHead = HTTPRequestHead(version: .http1_1, method: .GET, uri: "/health")
        newHead.headers.add(name: "Host", value: "localhost:\(httpPort)")
        newHead.headers.add(name: "Authorization", value: "Bearer key-two")
        #expect(server.checkAccess(newHead, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat) == nil)
        #expect(!activeStream.isClosed)

        // 2. Write malformed TOML and reload: returns false and preserves the active key.
        try Data("context_window = [broken\n".utf8).write(to: configFile)
        let badReload = await server.reload()
        #expect(!badReload)
        #expect(server.checkAccess(newHead, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat) == nil)

        // 3. Change `context_window` (model-level setting) and reload: active stream finishes, then daemon exits cleanly.
        try writeConfig(contextWindow: 8_192)
        let modelChangeReload = await server.reload()
        #expect(modelChangeReload)
        // A graceful reload does not abort the active stream: it still ends normally, and then the daemon exits.
        gate.open()
        #expect(await activeStream.waitFor("streamed-ok"))
        #expect(await activeStream.waitFor("[DONE]"))
        await activeStream.close()
        try await running.value
    }

    /// Renewing a TLS certificate and calling `server.reload()` serves the new certificate on the
    /// next TLS connection without restarting the daemon.
    @Test func reloadServesRenewedTLSCertificateToNewConnections() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-tls-rel-\(UUID().uuidString)")
        let modelDir = try LazyModelTests.makeCheckpoint(in: root, name: "Alpha")
        let certFile = root.appendingPathComponent("cert.pem")
        let keyFile = root.appendingPathComponent("key.pem")
        let apiKeyFile = root.appendingPathComponent("api-key")
        let configFile = root.appendingPathComponent("config.toml")
        let socketPath = "/tmp/oiu-tls-\(UUID().uuidString.prefix(8)).sock"
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(atPath: socketPath)
        }
        try Data("secret-key\n".utf8).write(to: apiKeyFile)

        let firstCert = try CertificateManager.generateSelfSigned(
            commonName: "first.local", dnsNames: ["first.local", "localhost"], ipAddresses: ["127.0.0.1"],
            certificatePath: certFile.path, keyPath: keyFile.path)
        let port = Int.random(in: 25_000..<45_000)
        let toml = """
            model = "\(modelDir.path)"
            socket = "\(socketPath)"
            cache_directory = "\(root.appendingPathComponent("cache").path)"

            [tls]
            address = "127.0.0.1"
            port = \(port)
            certificate = "\(certFile.path)"
            key = "\(keyFile.path)"
            api_key_file = "\(apiKeyFile.path)"
            """
        try Data(toml.utf8).write(to: configFile)

        let engine = FakeHostedEngine()
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {}, engineLoader: { _, _, _ in engine })
        let config = try Configuration.load(arguments: ["--config", configFile.path])
        let server = try Server(
            configuration: config, sockets: nil, readTimeout: .seconds(5),
            reloadArguments: ["--config", configFile.path], host: host)
        let running = Task { try await server.run() }
        for _ in 0..<250 where !FileManager.default.fileExists(atPath: socketPath) {
            try await Task.sleep(for: .milliseconds(20))
        }
        // Wait until the TCP TLS listener is also bound before reloading and probing it.
        for _ in 0..<100 {
            if let probe = try? await ClientBootstrap(group: MultiThreadedEventLoopGroup.singleton)
                .connect(host: "127.0.0.1", port: port).get()
            {
                try? await probe.close()
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        defer {
            server.stop()
            Task { _ = try? await running.value }
        }

        // Renew certificate with a distinct subject and reload.
        let secondCert = try CertificateManager.generateSelfSigned(
            commonName: "second.local", dnsNames: ["second.local", "localhost"], ipAddresses: ["127.0.0.1"],
            certificatePath: certFile.path, keyPath: keyFile.path)
        #expect(firstCert.sha256Fingerprint != secondCert.sha256Fingerprint)
        let reloaded = await server.reload()
        #expect(reloaded)

        // Probe the live TLS listener and capture the exact peer certificate DER bytes served.
        let expectedDER = try NIOSSLCertificate.fromPEMFile(certFile.path).first?.toDERBytes()
        let capturedDER = NIOLockedValueBox<[UInt8]?>(nil)
        var clientTLSConfig = TLSConfiguration.makeClientConfiguration()
        clientTLSConfig.certificateVerification = .none
        let clientTLS = try NIOSSLContext(configuration: clientTLSConfig)
        let channel = try await ClientBootstrap(group: MultiThreadedEventLoopGroup.singleton)
            .connect(host: "127.0.0.1", port: port) { channel in
                channel.eventLoop.makeCompletedFuture {
                    try channel.pipeline.syncOperations.addHandler(
                        try NIOSSLClientHandler(
                            context: clientTLS, serverHostname: "second.local",
                            customVerificationCallback: { certificates, promise in
                                if let leaf = certificates.first, let der = try? leaf.toDERBytes() {
                                    capturedDER.withLockedValue { $0 = der }
                                }
                                promise.succeed(.certificateVerified)
                            }))
                    return try NIOAsyncChannel<ByteBuffer, ByteBuffer>(wrappingChannelSynchronously: channel)
                }
            }
        let responseText = try await channel.executeThenClose { inbound, outbound -> String in
            try await outbound.write(
                ByteBuffer(
                    string:
                        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nAuthorization: Bearer secret-key\r\n\r\n"))
            var collected = ""
            for try await buffer in inbound {
                collected += String(buffer: buffer)
                if collected.contains("\"status\":\"ok\"") { break }
            }
            return collected
        }
        #expect(responseText.contains("200 OK"))
        #expect(capturedDER.withLockedValue { $0 } == expectedDER)

        server.stop()
        _ = try? await running.value
    }

    /// `oiu reload` validates before sending `SIGHUP`, does nothing when stopped, and signals when running.
    @Test func reloadCommandValidatesAndSignalsRunningDaemon() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-relcmd-\(UUID().uuidString)")
        let modelDir = try LazyModelTests.makeCheckpoint(in: root, name: "Alpha")
        defer { try? FileManager.default.removeItem(at: root) }

        var config = Configuration()
        config.model = modelDir.path
        let stopped = try Commands.reload(configuration: config, servicePID: { nil }, runLaunchctl: { _ in "" })
        #expect(stopped["reloaded"] as? Bool == false)

        var signaledArgs: [String] = []
        let running = try Commands.reload(
            configuration: config,
            servicePID: { 4242 },
            runLaunchctl: { args in
                signaledArgs = args
                return ""
            })
        #expect(running["reloaded"] as? Bool == true)
        #expect(running["pid"] as? Int == 4242)
        #expect(signaledArgs.prefix(2) == ["kill", "SIGHUP"])
    }
}
