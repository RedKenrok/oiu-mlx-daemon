import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOPosix
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUProtocol
@testable import OIUServer

/// Verifies the four management improvements: automatic catalog refresh for new checkpoints,
/// expanded `oiu doctor` offline and native `--live` probes, and recorded request size/age limits.
struct ManagementFixesTests {
    /// Sends a raw HTTP/1.1 request over a Unix socket and returns the HTTP status code and decoded body text.
    private static func sendHTTP(socketPath: String, request: String) async throws -> (status: Int, body: String) {
        let channel = try await ClientBootstrap(group: MultiThreadedEventLoopGroup.singleton)
            .connect(unixDomainSocketPath: socketPath) { channel in
                channel.eventLoop.makeCompletedFuture {
                    try NIOAsyncChannel<ByteBuffer, ByteBuffer>(wrappingChannelSynchronously: channel)
                }
            }
        let received = NIOLockedValueBox("")
        try await channel.executeThenClose { inbound, outbound in
            try await outbound.write(ByteBuffer(string: request))
            for try await buffer in inbound {
                received.withLockedValue { $0 += String(buffer: buffer) }
            }
        }
        let raw = received.withLockedValue { $0 }
        let parts = raw.components(separatedBy: "\r\n\r\n")
        let statusLine = parts.first?.components(separatedBy: "\r\n").first ?? ""
        let statusCode = Int(statusLine.split(separator: " ").dropFirst().first ?? "0") ?? 0
        let body = parts.dropFirst().joined(separator: "\r\n\r\n")
        return (status: statusCode, body: body)
    }

    /// Waits for `socketPath` to accept connections. A busy Mac can block every task for more than 6 seconds while MLX starts, so the limit is generous. A test that passes never waits for it.
    private static func waitForSocket(_ socketPath: String) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(60))
        while ContinuousClock.now < deadline {
            if Server.socketAnswers(socketPath) { return }
            try await Task.sleep(for: .milliseconds(20))
        }
        throw ConfigurationError(message: "socket did not appear at \(socketPath)")
    }

    /// Allocates two unused ephemeral TCP ports on loopback for live HTTPS/HTTP listener tests.
    private static func pickFreePorts() throws -> (Int, Int) {
        func bindOne() throws -> Int32 {
            let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            guard fd >= 0 else { throw ConfigurationError(message: "socket failed") }
            var address = sockaddr_in()
            address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            address.sin_family = sa_family_t(AF_INET)
            address.sin_addr.s_addr = inet_addr("127.0.0.1")
            address.sin_port = 0
            let bound = withUnsafePointer(to: &address) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            guard bound == 0 else {
                Darwin.close(fd)
                throw ConfigurationError(message: "bind failed")
            }
            return fd
        }
        func port(of fd: Int32) -> Int {
            var address = sockaddr_in()
            var length = socklen_t(MemoryLayout<sockaddr_in>.size)
            _ = withUnsafeMutablePointer(to: &address) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.getsockname(fd, $0, &length)
                }
            }
            return Int(UInt16(bigEndian: address.sin_port))
        }
        let fd1 = try bindOne()
        let fd2 = try bindOne()
        let port1 = port(of: fd1)
        let port2 = port(of: fd2)
        Darwin.close(fd1)
        Darwin.close(fd2)
        return (port1, port2)
    }

    /// Adding a new checkpoint folder to `models_directory` makes it visible to `/v1/models` and to
    /// direct chat requests without restarting the daemon or unloading the already-loaded model.
    @Test func newCheckpointAppearsWithoutRestartOrUnloadingLoadedModel() async throws {
        let root = URL(fileURLWithPath: "/tmp/oiu-mgmt-\(UUID().uuidString.prefix(8))")
        defer { try? FileManager.default.removeItem(at: root) }
        let modelsRoot = root.appendingPathComponent("models")
        _ = try LazyModelTests.makeCheckpoint(in: modelsRoot, name: "Alpha")

        var configuration = Configuration()
        configuration.modelsDirectory = modelsRoot.path
        configuration.socket = root.appendingPathComponent("oiu.sock").path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.contextWindow = 4_096

        let loadCounts = NIOLockedValueBox<[String: Int]>([:])
        let host = ModelHost(engineLoader: { modelConfig, _, _ in
            loadCounts.withLockedValue { $0[modelConfig.resolvedModelID, default: 0] += 1 }
            return FakeHostedEngine(script: [.content("ok")])
        })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)
        let runTask = Task { try await server.run() }
        defer {
            server.stop()
            runTask.cancel()
        }
        try await Self.waitForSocket(configuration.socket)

        // Load Alpha first.
        let alphaBody = #"{"model":"Alpha","messages":[{"role":"user","content":"hi"}],"stream":false}"#
        let alphaResponse = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(alphaBody.utf8.count)\r\n\r\n\(alphaBody)"
        )
        #expect(alphaResponse.status == 200)
        #expect(await host.loadedModel == "Alpha")

        // Add Beta on disk and bump directory mtime so `/v1/models` detects the change.
        _ = try LazyModelTests.makeCheckpoint(in: modelsRoot, name: "Beta")
        let futureDate = Date().addingTimeInterval(5)
        try FileManager.default.setAttributes([.modificationDate: futureDate], ofItemAtPath: modelsRoot.path)

        let listed = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request: "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
        #expect(listed.status == 200)
        #expect(listed.body.contains("\"Beta\""))
        // Rescanning must leave Alpha loaded.
        #expect(await host.loadedModel == "Alpha")

        // Add Gamma and request it directly without calling `/v1/models` first.
        _ = try LazyModelTests.makeCheckpoint(in: modelsRoot, name: "Gamma")
        let gammaBody = #"{"model":"Gamma","messages":[{"role":"user","content":"hi"}],"stream":false}"#
        let gammaResponse = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(gammaBody.utf8.count)\r\n\r\n\(gammaBody)"
        )
        #expect(gammaResponse.status == 200)
        #expect(loadCounts.withLockedValue { $0["Alpha"] } == 1)
        #expect(loadCounts.withLockedValue { $0["Gamma"] } == 1)
    }

    /// `RecordedRequestsStore` enforces both age and total-size limits (oldest first) and surfaces counts in `oiu status`.
    @Test func recordedRequestsPrunesByAgeAndSizeAndReportsInStatus() throws {
        let root = URL(fileURLWithPath: "/tmp/oiu-rec-\(UUID().uuidString.prefix(8))")
        defer { try? FileManager.default.removeItem(at: root) }
        let requestsDir = RecordedRequestsStore.directory(in: root.path)
        try FileManager.default.createDirectory(at: requestsDir, withIntermediateDirectories: true)

        let now = Date()
        let oldFile = requestsDir.appendingPathComponent("001-old.json")
        let midFile = requestsDir.appendingPathComponent("002-mid.json")
        let newFile = requestsDir.appendingPathComponent("003-new.json")
        try Data(repeating: 0x61, count: 100).write(to: oldFile)
        try Data(repeating: 0x62, count: 100).write(to: midFile)
        try Data(repeating: 0x63, count: 100).write(to: newFile)

        try FileManager.default.setAttributes(
            [.modificationDate: now.addingTimeInterval(-10 * 24 * 3600)], ofItemAtPath: oldFile.path)
        try FileManager.default.setAttributes(
            [.modificationDate: now.addingTimeInterval(-3600)], ofItemAtPath: midFile.path)
        try FileManager.default.setAttributes(
            [.modificationDate: now], ofItemAtPath: newFile.path)

        // Age limit drops `oldFile`, then size limit (150 bytes) drops `midFile`, keeping `newFile`.
        let removed = RecordedRequestsStore.prune(
            in: root.path, maxBytes: 150, maxAgeSeconds: 7 * 24 * 3600, now: now)
        #expect(removed == 200)
        #expect(!FileManager.default.fileExists(atPath: oldFile.path))
        #expect(!FileManager.default.fileExists(atPath: midFile.path))
        #expect(FileManager.default.fileExists(atPath: newFile.path))

        let usage = RecordedRequestsStore.usage(in: root.path)
        #expect(usage.count == 1)
        #expect(usage.bytes == 100)

        let status = Commands.status(
            cacheDirectory: root.path, propertyListExists: { false }, launchctlPrint: { nil })
        #expect(status["recorded_requests_count"] as? Int == 1)
        #expect(status["recorded_requests_bytes"] as? Int == 100)
    }

    /// `oiu doctor` reports missing Metal toolchain, missing chat templates, low disk space, stale
    /// calibrations, and `iogpu.wired_limit_mb` mismatch, and `doctor --live` probes Unix, HTTPS, and HTTP natively.
    @Test func doctorOfflineChecksAndNativeLiveProbes() async throws {
        let root = URL(fileURLWithPath: "/tmp/oiu-doc-\(UUID().uuidString.prefix(8))")
        defer { try? FileManager.default.removeItem(at: root) }
        let modelsRoot = root.appendingPathComponent("models")
        let checkpoint = try LazyModelTests.makeCheckpoint(in: modelsRoot, name: "Alpha")
        // Remove chat_template.jinja so offline doctor reports the missing chat template.
        try? FileManager.default.removeItem(at: checkpoint.appendingPathComponent("chat_template.jinja"))

        let keyFile = root.appendingPathComponent("api.key")
        try Data("doctor-secret-key\n".utf8).write(to: keyFile)
        let certFile = root.appendingPathComponent("cert.pem")
        let privateKeyFile = root.appendingPathComponent("key.pem")
        _ = try CertificateManager.generateSelfSigned(
            commonName: "localhost", dnsNames: ["localhost"], ipAddresses: ["127.0.0.1", "::1"],
            certificatePath: certFile.path, keyPath: privateKeyFile.path)

        let (httpsPort, httpPort) = try Self.pickFreePorts()
        var configuration = Configuration()
        configuration.modelsDirectory = modelsRoot.path
        configuration.socket = root.appendingPathComponent("oiu.sock").path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.diskCache = .gigabytes(5)
        configuration.contextWindow = 4_096
        configuration.tls = Configuration.TLS(
            address: "127.0.0.1", port: httpsPort, certificate: certFile.path, key: privateKeyFile.path,
            apiKeyFile: keyFile.path)
        configuration.http = Configuration.HTTP(
            address: "127.0.0.1", port: httpPort, apiKeyFile: keyFile.path)

        let catalog = try ModelCatalog(configuration)
        let model = try #require(catalog.models.first)
        // Write a calibration record whose working set exceeds our mocked wired limit and mismatches prefillStepSize.
        let staleRecord = Calibration.Record(
            contextWindow: 4_096,
            largestPrompt: 4_096,
            workingSetBytes: 16_000_000_000,
            fingerprint: try Calibration.checkpointFingerprintForCalibration(for: model),
            mtp: model.mtp,
            mtpDrafts: model.mtpDrafts,
            prefillStepSize: model.prefillStepSize + 256,
            wireMemory: model.wireMemory)
        try staleRecord.save(name: model.name.fullName, cacheDirectory: configuration.cacheDirectory)

        // Start a real Server with Unix + HTTPS + HTTP listeners and probe all three with `doctor --live`.
        let host = ModelHost(engineLoader: { _, _, _ in FakeHostedEngine() })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)
        let runTask = Task { try await server.run() }
        defer {
            server.stop()
            runTask.cancel()
        }
        try await Self.waitForSocket(configuration.socket)

        let diagnostics = try await runBlockingCommand { [configuration] in
            try Commands.diagnose(
                configuration,
                catalog: catalog,
                live: true,
                localAddresses: { ["127.0.0.1", "::1"] },
                propertyListExists: { false },
                checkMetalToolchain: { (false, "metal compiler missing") },
                availableDiskBytes: { _ in 1_000_000_000 },
                wiredLimitMB: { 8_192 },
                totalMemory: 1_000_000)
        }

        let warnings = try #require(diagnostics["warnings"] as? String)
        #expect(warnings.contains("Metal toolchain"))
        #expect(warnings.contains("chat_template"))
        #expect(warnings.contains("free disk space"))
        #expect(warnings.contains("is smaller than disk_cache (5GB)"))
        #expect(warnings.contains("is larger than the memory of this Mac"))
        #expect(warnings.contains("prefill_step_size"))
        #expect(warnings.contains("iogpu.wired_limit_mb"))
        #expect(diagnostics["live_socket"] as? String == "ok")
        #expect((diagnostics["live_https"] as? String)?.contains("401") == true)
        #expect((diagnostics["live_http"] as? String)?.contains("401") == true)
    }
}
