import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOEmbedded
import NIOHTTP1
import NIOPosix
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// Downstream channel handler that records any error propagated past `AcceptErrorFilter`.
private final class ErrorRecorderHandler: ChannelInboundHandler, @unchecked Sendable {
    typealias InboundIn = Channel

    var errors: [Error] = []

    /// Records any error that was not swallowed upstream.
    func errorCaught(context: ChannelHandlerContext, error: Error) {
        errors.append(error)
    }
}

/// Tests HTTP connection limits, monotonic total read deadlines, duplicate `Host` rejection,
/// `Expect: 100-continue` and 413 at the head, transient accept errors, `RLIMIT_NOFILE`,
/// private file modes (`0600`), and the shared request-body byte budget.
@Suite(.serialized) struct HTTPHardeningTests {
    /// Reads POSIX permission bits (`0o777`) for a path.
    private static func posixMode(at path: String) throws -> UInt16 {
        let attributes = try FileManager.default.attributesOfItem(atPath: path)
        let number = try #require(attributes[.posixPermissions] as? NSNumber)
        return UInt16(number.uint16Value & 0o777)
    }

    /// Starts a temporary daemon with customizable HTTP limits backed by a fake engine.
    private static func startDaemon(
        maxConnections: Int? = nil,
        readTimeout: Duration = .seconds(5),
        headReadDeadline: Duration = .seconds(5),
        bodyReadDeadline: Duration = .seconds(5),
        bodyBudgetBytes: Int = Server.defaultBodyBudgetBytes,
        engine: FakeHostedEngine = FakeHostedEngine()
    ) async throws -> (server: Server, socket: String, root: URL, running: Task<Void, Error>) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-http-\(UUID().uuidString)")
        let folder = root.appendingPathComponent("models/Alpha")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "model.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent(file))
        }
        var configuration = Configuration()
        configuration.modelsDirectory = root.appendingPathComponent("models").path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.socket = "/tmp/oiu-http-\(UUID().uuidString.prefix(8)).sock"
        configuration.queueSize = 8
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            engineLoader: { _, _, _ in engine })
        let server = try Server(
            configuration: configuration, sockets: nil, readTimeout: readTimeout,
            headReadDeadline: headReadDeadline, bodyReadDeadline: bodyReadDeadline,
            maxConnections: maxConnections, bodyBudgetBytes: bodyBudgetBytes, host: host)
        _ = try await host.loadHosted(for: server.catalog.models[0])
        let running = Task { try await server.run() }
        let socket = configuration.socket
        for _ in 0..<250 where !FileManager.default.fileExists(atPath: socket) {
            try await Task.sleep(for: .milliseconds(20))
        }
        return (server, socket, root, running)
    }

    /// Opens a raw Unix socket channel to `path`.
    private static func connectRaw(to path: String) async throws -> NIOAsyncChannel<ByteBuffer, ByteBuffer> {
        try await ClientBootstrap(group: MultiThreadedEventLoopGroup.singleton)
            .connect(unixDomainSocketPath: path) { channel in
                channel.eventLoop.makeCompletedFuture {
                    try NIOAsyncChannel<ByteBuffer, ByteBuffer>(wrappingChannelSynchronously: channel)
                }
            }
    }

    /// Connections above `maxConnections` are closed at accept time while normal requests succeed once slots free.
    @Test func connectionCapClosesExcessConnections() async throws {
        let daemon = try await Self.startDaemon(maxConnections: 2, headReadDeadline: .seconds(10))
        defer {
            daemon.server.stop()
            try? FileManager.default.removeItem(at: daemon.root)
        }

        // Hold two idle open connections (sending nothing yet so they stay open inside `handle`).
        let releaseHold = Gate()
        let firstHeld = Task {
            let channel = try await Self.connectRaw(to: daemon.socket)
            try await channel.executeThenClose { _, _ in try await releaseHold.wait() }
        }
        let secondHeld = Task {
            let channel = try await Self.connectRaw(to: daemon.socket)
            try await channel.executeThenClose { _, _ in try await releaseHold.wait() }
        }
        try await Task.sleep(for: .milliseconds(100))

        // A third connection exceeds the cap of 2 and must be closed at once without any HTTP response.
        let thirdChannel = try await Self.connectRaw(to: daemon.socket)
        let thirdOutput = try await thirdChannel.executeThenClose { inbound, outbound -> String in
            try? await outbound.write(ByteBuffer(string: "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"))
            var text = ""
            for try await buffer in inbound { text += String(buffer: buffer) }
            return text
        }
        #expect(thirdOutput.isEmpty)

        // Release the held connections; a new request now gets 200 OK.
        releaseHold.open()
        _ = try? await (firstHeld.value, secondHeld.value)
        try await Task.sleep(for: .milliseconds(50))

        let healthyChannel = try await Self.connectRaw(to: daemon.socket)
        let healthyOutput = try await healthyChannel.executeThenClose { inbound, outbound -> String in
            try await outbound.write(ByteBuffer(string: "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"))
            var text = ""
            for try await buffer in inbound { text += String(buffer: buffer) }
            return text
        }
        #expect(healthyOutput.contains("HTTP/1.1 200"))

        daemon.server.stop()
        _ = try? await daemon.running.value
    }

    /// A trickle client that sends bytes faster than the per-part inactivity timeout is closed at the total body deadline.
    @Test func slowTrickleBodyClosesAtTotalDeadline() async throws {
        let daemon = try await Self.startDaemon(
            readTimeout: .seconds(5), headReadDeadline: .seconds(5), bodyReadDeadline: .milliseconds(250))
        defer {
            daemon.server.stop()
            try? FileManager.default.removeItem(at: daemon.root)
        }

        let started: ContinuousClock.Instant = .now
        let channel = try await Self.connectRaw(to: daemon.socket)
        let closed = try await channel.executeThenClose { inbound, outbound -> Bool in
            let head =
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                + "Content-Length: 1000\r\n\r\n"
            try await outbound.write(ByteBuffer(string: head))
            // Keep trickling one byte every 50 ms so the 5 s inactivity timer never fires.
            let reader = Task {
                for try await _ in inbound {}
            }
            for _ in 0..<25 {
                try await Task.sleep(for: .milliseconds(50))
                do {
                    try await outbound.write(ByteBuffer(string: " "))
                } catch {
                    reader.cancel()
                    return true
                }
                if reader.isCancelled { return true }
            }
            _ = try? await reader.value
            return true
        }
        let elapsed = started.duration(to: .now).secondsDouble
        #expect(closed)
        // Without the 250 ms body deadline, the 5 s inactivity timer would close the connection after the last byte, so more than 6 s in.
        #expect(elapsed < 5)

        daemon.server.stop()
        _ = try? await daemon.running.value
    }

    /// Loopback plain HTTP rejects duplicate or missing `Host` headers with HTTP 403.
    @Test func duplicateHostHeaderIsRefusedOnLoopbackHTTP() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let keyFile = root.appendingPathComponent("api.key")
        try CertificateManager.writePrivateFile(Data("secret-key\n".utf8), to: keyFile.path)

        var configuration = Configuration()
        configuration.model = root.path
        configuration.http = Configuration.HTTP(address: "loopback", port: 8080, apiKeyFile: keyFile.path)
        let server = try Server(configuration: configuration, sockets: nil)

        let singleHost = HTTPRequestHead(
            version: .http1_1, method: .GET, uri: "/v1/models",
            headers: HTTPHeaders([("Host", "localhost:8080"), ("Authorization", "Bearer secret-key")]))
        #expect(server.checkAccess(singleHost, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat) == nil)

        let duplicateHost = HTTPRequestHead(
            version: .http1_1, method: .GET, uri: "/v1/models",
            headers: HTTPHeaders([
                ("Host", "localhost:8080"),
                ("Host", "evil.example:8080"),
                ("Authorization", "Bearer secret-key"),
            ]))
        #expect(
            server.checkAccess(duplicateHost, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat)?.status == 403)

        let missingHost = HTTPRequestHead(
            version: .http1_1, method: .GET, uri: "/v1/models",
            headers: HTTPHeaders([("Authorization", "Bearer secret-key")]))
        #expect(
            server.checkAccess(missingHost, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat)?.status == 403)
    }

    /// `Expect: 100-continue` receives `100 Continue` before the body is sent, and an oversized
    /// `Content-Length` is rejected with 413 at the head without `100 Continue`.
    @Test func expect100ContinueAndOversizedContentLengthAtHead() async throws {
        let daemon = try await Self.startDaemon()
        defer {
            daemon.server.stop()
            try? FileManager.default.removeItem(at: daemon.root)
        }

        // 1. Valid request with Expect: 100-continue gets 100 Continue first, then sends body and gets 200.
        let body = #"{"model":"Alpha","stream":false,"messages":[{"role":"user","content":"hi"}]}"#
        let head =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            + "Expect: 100-continue\r\nContent-Length: \(body.utf8.count)\r\n\r\n"
        let channel = try await Self.connectRaw(to: daemon.socket)
        let (gotContinueFirst, fullResponse) = try await channel.executeThenClose {
            inbound, outbound -> (Bool, String) in
            try await outbound.write(ByteBuffer(string: head))
            var iterator = inbound.makeAsyncIterator()
            var received = ""
            while let buffer = try await iterator.next() {
                received += String(buffer: buffer)
                if received.contains("100 Continue") { break }
            }
            let sawContinue = received.contains("HTTP/1.1 100 Continue")
            // Only now transmit the body.
            try await outbound.write(ByteBuffer(string: body))
            while let buffer = try await iterator.next() {
                received += String(buffer: buffer)
            }
            return (sawContinue, received)
        }
        #expect(gotContinueFirst)
        #expect(fullResponse.contains("HTTP/1.1 200 OK"))
        #expect(fullResponse.contains("Hello."))

        // 2. Oversized Content-Length gets 413 immediately at the head without 100 Continue.
        let oversizedHead =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            + "Expect: 100-continue\r\nContent-Length: \(Server.unixBodyLimit + 1)\r\n\r\n"
        let oversizedChannel = try await Self.connectRaw(to: daemon.socket)
        let oversizedResponse = try await oversizedChannel.executeThenClose { inbound, outbound -> String in
            try await outbound.write(ByteBuffer(string: oversizedHead))
            var received = ""
            for try await buffer in inbound { received += String(buffer: buffer) }
            return received
        }
        #expect(!oversizedResponse.contains("100 Continue"))
        #expect(oversizedResponse.contains("HTTP/1.1 413"))
        #expect(oversizedResponse.contains("request_too_large"))

        daemon.server.stop()
        _ = try? await daemon.running.value
    }

    /// Transient accept errors (`ECONNABORTED`, `EMFILE`) are swallowed by `AcceptErrorFilter` instead of
    /// ending the server, and `EMFILE` briefly pauses and resumes reading after `emfileBackoff`.
    @Test func acceptErrorFilterDropsTransientErrorsAndBacksOffOnEMFILE() throws {
        let loop = EmbeddedEventLoop()
        let pauseEvents = NIOLockedValueBox<[Bool]>([])
        let filter = AcceptErrorFilter(emfileBackoff: .milliseconds(50)) { paused in
            pauseEvents.withLockedValue { $0.append(paused) }
        }
        let recorder = ErrorRecorderHandler()
        let channel = EmbeddedChannel(handlers: [filter, recorder], loop: loop)

        channel.pipeline.fireErrorCaught(IOError(errnoCode: ECONNABORTED, reason: "aborted"))
        #expect(recorder.errors.isEmpty)
        #expect(pauseEvents.withLockedValue { $0 }.isEmpty)

        channel.pipeline.fireErrorCaught(IOError(errnoCode: EMFILE, reason: "too many open files"))
        #expect(recorder.errors.isEmpty)
        #expect(pauseEvents.withLockedValue { $0 } == [true])

        loop.advanceTime(by: .milliseconds(60))
        #expect(pauseEvents.withLockedValue { $0 } == [true, false])

        _ = try channel.finish()
    }

    /// LaunchAgent sets `SoftResourceLimits.NumberOfFiles` to 4096 and `raiseFileDescriptorLimit` works.
    @Test func fileDescriptorLimitInLaunchAgentAndProcess() throws {
        var configuration = Configuration()
        configuration.model = "/tmp/model"
        configuration.socket = "/tmp/oiu.sock"
        let plist = try LaunchAgent.propertyList(
            configuration: configuration, program: "/tmp/oiu", arguments: [])
        let limits = try #require(plist["SoftResourceLimits"] as? [String: Any])
        #expect(limits["NumberOfFiles"] as? Int == 4096)

        let raised = Server.raiseFileDescriptorLimit(to: 4096)
        #expect(raised >= 256)
    }

    /// Private files (`daemon.json`, `calibration.json`, derived tokenizer JSON, fetched templates, and
    /// Tailscale private keys) are all created with mode 0600.
    @Test func privateFilesAreCreatedWithMode0600() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-perms-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        // 1. DaemonState (`daemon.json`).
        let state = DaemonState(cacheDirectory: root.path)
        state.publish()
        #expect(try Self.posixMode(at: state.file.path) == 0o600)

        // 2. Calibration record (`calibration.json`).
        let record = Calibration.Record(contextWindow: 4096, largestPrompt: 4096, workingSetBytes: 8 << 30)
        try record.save(name: "TestModel", cacheDirectory: root.path)
        #expect(try Self.posixMode(at: Calibration.Record.file(cacheDirectory: root.path).path) == 0o600)

        // 3. ChatTemplateFetcher saved Jinja template.
        let modelDir = root.appendingPathComponent("ModelA")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        try Data("---\nbase_model: org/base\n---\n".utf8).write(to: modelDir.appendingPathComponent("README.md"))
        let configFile = root.appendingPathComponent("config/config.toml")
        try FileManager.default.createDirectory(
            at: configFile.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("model = \"\(modelDir.path)\"\n".utf8).write(to: configFile)
        var modelConfig = Configuration()
        modelConfig.model = modelDir.path
        let fetched = try await ChatTemplateFetcher.fetch(
            for: modelConfig, settingsFile: configFile,
            fetcher: { url in
                if url.path.contains("/api/models/") {
                    return (
                        Data(
                            #"[{"type":"file","path":"chat_template.jinja","lastCommit":{"id":"0123456789abcdef"}}]"#
                                .utf8),
                        200
                    )
                }
                return (Data("{% for m in messages %}{{ m.content }}{% endfor %}".utf8), 200)
            })
        #expect(try Self.posixMode(at: fetched.savedPath) == 0o600)
        #expect(try Self.posixMode(at: fetched.metadataPath) == 0o600)

        // 4. Tailscale key via RemoteCommand.
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDir.appendingPathComponent("config.json"))
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDir.appendingPathComponent("tokenizer.json"))
        try Data().write(to: modelDir.appendingPathComponent("weights.safetensors"))
        let settings = try Settings(explicit: configFile.path)
        let environment = RemoteCommand.Environment(
            runTailscale: { args in
                if args == ["ip"] { return "100.64.0.1\n" }
                if args == ["status", "--json"] { return #"{"Self":{"DNSName":"box.ts.net."}}"# }
                if args.first == "cert",
                    let certIdx = args.firstIndex(of: "--cert-file"),
                    let keyIdx = args.firstIndex(of: "--key-file")
                {
                    _ = try CertificateManager.generateSelfSigned(
                        commonName: "box.ts.net", dnsNames: ["box.ts.net"], ipAddresses: ["100.64.0.1"],
                        validityDays: 90, certificatePath: args[certIdx + 1], keyPath: args[keyIdx + 1])
                    return ""
                }
                throw ConfigurationError(message: "unexpected tailscale args")
            },
            localHostName: { "box.local" },
            localAddresses: { ["127.0.0.1"] },
            isLaunchAgentInstalled: { false },
            installedArguments: { [] },
            reinstallLaunchAgent: { _ in },
            now: { Date() })
        _ = try RemoteCommand.run(
            ["enable", "--tailscale", "--port", "8443"],
            settings: settings, explicitConfig: configFile.path, environment: environment)
        let updated = try Settings(explicit: configFile.path)
        let keyPath = try #require(updated.configuration.tls?.key)
        #expect(try Self.posixMode(at: keyPath) == 0o600)
    }

    /// Shared `BodyByteBudget` bounds peak concurrent upload bytes and returns to zero after completion or disconnect.
    @Test func bodyByteBudgetBoundsConcurrentUploadsAndReleasesToZero() async throws {
        // Budget allows two 4 KiB uploads at a time; send six concurrent uploads of ~4 KiB each.
        let daemon = try await Self.startDaemon(bodyBudgetBytes: 8192)
        defer {
            daemon.server.stop()
            try? FileManager.default.removeItem(at: daemon.root)
        }

        let padding = String(repeating: "a", count: 3800)
        let body = #"{"model":"Alpha","stream":false,"messages":[{"role":"user","content":"\#(padding)"}]}"#
        let request =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            + "Content-Length: \(body.utf8.count)\r\n\r\n" + body

        let socket = daemon.socket
        try await withThrowingTaskGroup(of: Bool.self) { group in
            for _ in 0..<6 {
                group.addTask {
                    let channel = try await Self.connectRaw(to: socket)
                    let text = try await channel.executeThenClose { inbound, outbound -> String in
                        try await outbound.write(ByteBuffer(string: request))
                        var result = ""
                        for try await buffer in inbound { result += String(buffer: buffer) }
                        return result
                    }
                    return text.contains("HTTP/1.1 200 OK")
                }
            }
            for try await ok in group {
                #expect(ok)
            }
        }

        // Wait briefly for `defer { Task { await budgetLease.releaseAll() } }` tasks to settle.
        for _ in 0..<50 {
            if await daemon.server.bodyBudget.used == 0 { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(await daemon.server.bodyBudget.peakUsed <= 8192)
        #expect(await daemon.server.bodyBudget.used == 0)

        daemon.server.stop()
        _ = try? await daemon.running.value
    }
}
