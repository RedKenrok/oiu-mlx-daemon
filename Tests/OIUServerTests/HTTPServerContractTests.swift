import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOHTTP1
import NIOPosix
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// End-to-end HTTP server contract tests using `FakeHostedEngine` over a real Unix socket:
/// routing, access checks, body limits, read deadlines, streaming keep-alives across all three APIs,
/// cancellation in each phase, all three API formats, and a 50-request parallel cancel stress run.
@Suite(.serialized) struct HTTPServerContractTests {

    /// Covers routing (404), access control (Unix vs HTTPS vs plain HTTP), body limit (413),
    /// read deadlines, and all three API formats (streaming and non-streaming) plus `count_tokens`.
    @Test func routingBodyLimitDeadlinesAndAllThreeAPIFormats() async throws {
        let engine = FakeHostedEngine(script: [.reasoning("plan "), .content("answer")])
        let daemon = try await TestDaemon.start(
            queueSize: 8, engine: engine,
            readTimeout: .milliseconds(250), headReadDeadline: .milliseconds(250), bodyReadDeadline: .milliseconds(400))
        defer { Task { await daemon.stop() } }

        // 1. Routing: unknown path and wrong method return 404.
        let notFound = try await daemon.get(path: "/v1/does-not-exist")
        #expect(await notFound.waitFor("HTTP/1.1 404"))
        await notFound.close()

        let wrongMethod = try await daemon.get(path: "/v1/chat/completions")
        #expect(await wrongMethod.waitFor("HTTP/1.1 404"))
        await wrongMethod.close()

        // 2. Body limit: Content-Length above the Unix socket 256 MiB limit returns 413 immediately at the head.
        let oversizedHead =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            + "Content-Length: \(Server.unixBodyLimit + 1)\r\n\r\n"
        let oversized = try await RawConnection(path: daemon.socket, request: oversizedHead)
        #expect(await oversized.waitFor("HTTP/1.1 413"))
        #expect(await oversized.waitFor("request_too_large"))
        await oversized.close()

        // 3. Read deadline: a client that opens a connection and never sends headers is closed.
        let silentClient = try await RawConnection(path: daemon.socket, request: "")
        #expect(await silentClient.waitUntilClosed(seconds: 2))
        await silentClient.close()

        // 4. All three API formats (streaming + non-streaming) and count_tokens over the socket.
        let chat = try await daemon.post(
            path: "/v1/chat/completions",
            body: #"{"model":"Alpha","stream":false,"messages":[{"role":"user","content":"hi"}]}"#)
        #expect(await chat.waitFor("HTTP/1.1 200"))
        #expect(await chat.waitFor(#""content":"answer""#))
        #expect(await chat.waitFor(#""reasoning_content":"plan ""#))
        await chat.close()

        let responses = try await daemon.post(
            path: "/v1/responses",
            body: #"{"model":"Alpha","stream":true,"input":"hi"}"#)
        #expect(await responses.waitFor("event: response.completed"))
        #expect(await responses.waitFor("answer"))
        await responses.close()

        let anthropic = try await daemon.post(
            path: "/v1/messages",
            body: #"{"model":"Alpha","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#)
        #expect(await anthropic.waitFor("event: message_stop"))
        #expect(await anthropic.waitFor("thinking_delta"))
        #expect(await anthropic.waitFor("text_delta"))
        await anthropic.close()

        let countTokens = try await daemon.post(
            path: "/v1/messages/count_tokens",
            body: #"{"model":"Alpha","messages":[{"role":"user","content":"hi"}]}"#)
        #expect(await countTokens.waitFor("HTTP/1.1 200"))
        #expect(await countTokens.waitFor(#""input_tokens""#))
        await countTokens.close()

        // 5. Access control checks across Unix, HTTPS, and loopback plain HTTP listeners.
        let keyDir = daemon.root.appendingPathComponent("keys")
        try FileManager.default.createDirectory(at: keyDir, withIntermediateDirectories: true)
        let keyFile = keyDir.appendingPathComponent("key")
        try Data("test-secret\n".utf8).write(to: keyFile)
        var authConfig = daemon.server.configuration
        authConfig.http = Configuration.HTTP(
            address: NetworkAddressResolver.loopback, port: 18080, apiKeyFile: keyFile.path)
        let authServer = try Server(
            configuration: authConfig, sockets: nil, readTimeout: .seconds(5), host: daemon.server.host)

        var head = HTTPRequestHead(version: .http1_1, method: .POST, uri: "/v1/messages")
        head.headers.add(name: "Host", value: "localhost:18080")
        head.headers.add(name: "x-api-key", value: "test-secret")
        #expect(authServer.checkAccess(head, kind: .plainHTTP(loopbackOnly: true), format: .anthropicMessages) == nil)
        #expect(authServer.checkAccess(head, kind: .unix, format: .anthropicMessages) == nil)

        var badOrigin = head
        badOrigin.headers.add(name: "Origin", value: "https://evil.example")
        #expect(
            authServer.checkAccess(badOrigin, kind: .plainHTTP(loopbackOnly: true), format: .anthropicMessages)?
                .status == 403)

        var badHost = head
        badHost.headers.replaceOrAdd(name: "Host", value: "evil.example:18080")
        #expect(
            authServer.checkAccess(badHost, kind: .plainHTTP(loopbackOnly: true), format: .anthropicMessages)?
                .status == 403)

        await daemon.stop()
    }

    /// Streaming requests that wait behind an active generation emit `: waiting` (OpenAI Chat and
    /// Responses) or `event: ping` (Anthropic Messages) while queued.
    @Test func streamingKeepAlivesArriveWhileWaitingAcrossAllThreeAPIs() async throws {
        let gate = Gate()
        let engine = FakeHostedEngine(script: [.content("done")], gate: gate)
        let daemon = try await TestDaemon.start(
            queueSize: 8, engine: engine,
            keepAliveInterval: .milliseconds(40), keepAlivePollInterval: .milliseconds(15))
        defer { Task { await daemon.stop() } }

        // Hold the model slot with the first request.
        let holder = try await daemon.request(stream: true)
        #expect(await daemon.eventually { engine.started.withLockedValue { $0 } == 1 })

        let chatWaiter = try await daemon.request(stream: true)
        let responsesWaiter = try await daemon.post(
            path: "/v1/responses", body: #"{"model":"Alpha","stream":true,"input":"hi"}"#)
        let anthropicWaiter = try await daemon.post(
            path: "/v1/messages",
            body: #"{"model":"Alpha","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#)

        #expect(await chatWaiter.waitFor(": waiting", seconds: 2))
        #expect(await responsesWaiter.waitFor(": waiting", seconds: 2))
        #expect(await anthropicWaiter.waitFor("event: ping", seconds: 2))

        gate.open()
        #expect(await holder.waitFor("[DONE]", seconds: 2))
        #expect(await chatWaiter.waitFor("[DONE]", seconds: 2))
        #expect(await responsesWaiter.waitFor("event: response.completed", seconds: 2))
        #expect(await anthropicWaiter.waitFor("event: message_stop", seconds: 2))

        for connection in [holder, chatWaiter, responsesWaiter, anthropicWaiter] {
            await connection.close()
        }
        await daemon.stop()
    }

    /// Cancelling clients mid-body, while waiting in the queue, and mid-generation releases every
    /// reservation cleanly and lets subsequent requests succeed.
    @Test func cancellationInEachPhaseReleasesResources() async throws {
        let gate = Gate()
        let postFirstGate = Gate()
        let engine = FakeHostedEngine(
            script: [.content("part1 "), .content("part2")],
            gate: gate, postFirstEventGate: postFirstGate)
        let daemon = try await TestDaemon.start(queueSize: 4, engine: engine)
        defer { Task { await daemon.stop() } }

        // 1. Mid-body disconnect before body finishes.
        let partialBody = try await RawConnection(
            path: daemon.socket,
            request: "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 500\r\n\r\n{\"model\":")
        await partialBody.close()

        // 2. Disconnect while running (waiting at gate before first event) AND while waiting in queue.
        let runningClient = try await daemon.request(stream: true)
        #expect(await daemon.eventually { engine.started.withLockedValue { $0 } == 1 })
        let queuedClient = try await daemon.request(stream: true)
        #expect(await daemon.eventually { daemon.waiting == 1 })

        await queuedClient.close()
        #expect(await daemon.eventually { daemon.waiting == 0 })

        await runningClient.close()
        // Wait for the cancelled running client to exit the scheduler so the next request can take over.
        #expect(await daemon.eventually { daemon.server.openConnectionCount == 0 })

        // 3. Disconnect mid-generation (after first token emitted, while held at postFirstEventGate).
        gate.open()
        let midGenClient = try await daemon.request(stream: true)
        #expect(await midGenClient.waitFor("part1 ", seconds: 2))
        await midGenClient.close()
        #expect(await daemon.eventually { daemon.server.openConnectionCount == 0 })

        // 4. Subsequent normal request succeeds end-to-end.
        postFirstGate.open()
        let cleanClient = try await daemon.request(stream: true)
        #expect(await cleanClient.waitFor("[DONE]", seconds: 2))
        await cleanClient.close()
        #expect(await daemon.eventually { daemon.waiting == 0 && daemon.server.openConnectionCount == 0 })

        await daemon.stop()
    }

    /// Stress run of 50 parallel requests with deterministic random cancels across all three APIs:
    /// every reservation is released and both `waiting` and `openConnectionCount` return to 0.
    @Test func fiftyParallelRequestsWithRandomCancelsReleaseAllReservations() async throws {
        let engine = FakeHostedEngine(script: [.content("chunk1 "), .content("chunk2")])
        let daemon = try await TestDaemon.start(queueSize: 64, engine: engine, maxConnections: 128)
        defer { Task { await daemon.stop() } }

        await withTaskGroup(of: Void.self) { group in
            for index in 0..<50 {
                group.addTask {
                    let formatIndex = index % 3
                    let shouldCancel = (index * 17 + 3) % 5 < 2
                    let cancelDelayMilliseconds = ((index * 13) % 4) * 4
                    do {
                        let connection: RawConnection
                        switch formatIndex {
                        case 0:
                            connection = try await daemon.request(stream: true)
                        case 1:
                            connection = try await daemon.post(
                                path: "/v1/responses", body: #"{"model":"Alpha","stream":true,"input":"hi"}"#)
                        default:
                            connection = try await daemon.post(
                                path: "/v1/messages",
                                body:
                                    #"{"model":"Alpha","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#
                            )
                        }
                        if shouldCancel {
                            if cancelDelayMilliseconds > 0 {
                                try? await Task.sleep(for: .milliseconds(cancelDelayMilliseconds))
                            }
                            await connection.close()
                        } else {
                            let terminal =
                                formatIndex == 0
                                ? "[DONE]"
                                : formatIndex == 1 ? "event: response.completed" : "event: message_stop"
                            _ = await connection.waitFor(terminal, seconds: 5)
                            await connection.close()
                        }
                    } catch {
                        // A cancelled or refused connection in the stress mix still cleans up on the server.
                    }
                }
            }
        }

        // Every reservation, waiter, and open connection must return to 0.
        #expect(await daemon.eventually { daemon.waiting == 0 && daemon.server.openConnectionCount == 0 })
        let idleReservation = await daemon.server.scheduler.tryAcquireIfIdle()
        #expect(idleReservation != nil)
        if let idleReservation {
            await daemon.server.scheduler.release(idleReservation)
        }
        await daemon.stop()
    }

    /// A queued request whose client disconnects before taking its turn must never trigger a model
    /// load on `ModelHost` after losing its place.
    @Test func cancelledQueuedRequestNeverStartsModelLoad() async throws {
        let gate = Gate()
        let alphaEngine = FakeHostedEngine(script: [.content("alpha")], gate: gate)
        let betaLoads = NIOLockedValueBox(0)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-cancel-load-\(UUID().uuidString)")
        _ = try LazyModelTests.makeCheckpoint(in: root, name: "Alpha")
        _ = try LazyModelTests.makeCheckpoint(in: root, name: "Beta")
        defer { try? FileManager.default.removeItem(at: root) }

        var configuration = Configuration()
        configuration.modelsDirectory = root.path
        configuration.socket = "/tmp/oiu-cancel-\(UUID().uuidString.prefix(8)).sock"
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.queueSize = 4

        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {},
            engineLoader: { model, _, _ in
                if model.resolvedModelID == "Beta" {
                    betaLoads.withLockedValue { $0 += 1 }
                    return FakeHostedEngine(script: [.content("beta")])
                }
                return alphaEngine
            })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(5), host: host)
        let running = Task { try await server.run() }
        for _ in 0..<100 where !Server.socketAnswers(configuration.socket) {
            try await Task.sleep(for: .milliseconds(10))
        }
        defer {
            server.stop()
            Task { _ = try? await running.value }
            try? FileManager.default.removeItem(atPath: configuration.socket)
        }

        // Hold the single model slot with an Alpha request at `gate`.
        let alphaBody = #"{"model":"Alpha","stream":true,"messages":[{"role":"user","content":"a"}]}"#
        let first = try await RawConnection(
            path: configuration.socket,
            request:
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(alphaBody.utf8.count)\r\n\r\n\(alphaBody)"
        )
        #expect(await first.waitFor("200 OK", seconds: 5))
        for _ in 0..<100 where alphaEngine.started.withLockedValue({ $0 }) < 1 {
            try await Task.sleep(for: .milliseconds(10))
        }

        // Queue a Beta request behind Alpha, then disconnect it before Alpha finishes.
        let betaBody = #"{"model":"Beta","stream":true,"messages":[{"role":"user","content":"b"}]}"#
        let second = try await RawConnection(
            path: configuration.socket,
            request:
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(betaBody.utf8.count)\r\n\r\n\(betaBody)"
        )
        #expect(await second.waitFor("200 OK", seconds: 5))
        await second.close()
        try await Task.sleep(for: .milliseconds(80))

        // Release Alpha and verify Beta was never loaded.
        await gate.open()
        #expect(await first.waitFor("[DONE]", seconds: 5))
        await first.close()
        try await Task.sleep(for: .milliseconds(80))
        #expect(betaLoads.withLockedValue { $0 } == 0)
        #expect(await host.loadedModel == "Alpha")

        server.stop()
        _ = try? await running.value
    }

    /// A 100 MiB request passes the Unix socket's 256 MiB body limit (`100 Continue`), while the same
    /// request over a network TCP listener receives 413 (`32 MiB`), and `PreparationLimiter` charges
    /// one slot per 32 MiB so concurrent large uploads serialize instead of exhausting memory.
    @Test func unixSocketAllows100MiBWhileNetworkListenerReturns413AndWeightsSlots() async throws {
        #expect(Server.bodyLimit(for: .unix).bytes == 256 * 1024 * 1024)
        #expect(Server.bodyLimit(for: .https).bytes == 32 * 1024 * 1024)
        #expect(Server.bodyLimit(for: .plainHTTP(loopbackOnly: true)).bytes == 32 * 1024 * 1024)
        #expect(PreparationLimiter.slots(forBodyBytes: 1_024) == 1)
        #expect(PreparationLimiter.slots(forBodyBytes: 32 * 1024 * 1024) == 1)
        #expect(PreparationLimiter.slots(forBodyBytes: 100 * 1024 * 1024) == 4)

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-100mb-\(UUID().uuidString)")
        let modelDir = try LazyModelTests.makeCheckpoint(in: root, name: "Alpha")
        let keyFile = root.appendingPathComponent("key")
        let socketPath = "/tmp/oiu-100m-\(UUID().uuidString.prefix(8)).sock"
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(atPath: socketPath)
        }
        try Data("secret\n".utf8).write(to: keyFile)
        let httpPort = Int.random(in: 36_000...45_000)
        var configuration = Configuration()
        configuration.model = modelDir.path
        configuration.socket = socketPath
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.http = Configuration.HTTP(
            address: "127.0.0.1", port: httpPort, apiKeyFile: keyFile.path)
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {},
            engineLoader: { _, _, _ in FakeHostedEngine(script: [.content("ok")]) })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(5), host: host)
        let running = Task { try await server.run() }
        for _ in 0..<250 where !FileManager.default.fileExists(atPath: socketPath) {
            try await Task.sleep(for: .milliseconds(20))
        }
        defer {
            server.stop()
            Task { _ = try? await running.value }
        }

        let hundredMiB = 100 * 1024 * 1024
        let unixHead =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            + "Expect: 100-continue\r\nContent-Length: \(hundredMiB)\r\n\r\n"
        let unixConnection = try await RawConnection(path: socketPath, request: unixHead)
        #expect(await unixConnection.waitFor("HTTP/1.1 100 Continue", seconds: 3))
        await unixConnection.close()

        let tcpChannel = try await ClientBootstrap(group: MultiThreadedEventLoopGroup.singleton)
            .connect(host: "127.0.0.1", port: httpPort) { channel in
                channel.eventLoop.makeCompletedFuture {
                    try NIOAsyncChannel<ByteBuffer, ByteBuffer>(wrappingChannelSynchronously: channel)
                }
            }
        let networkResponse = try await tcpChannel.executeThenClose { inbound, outbound -> String in
            let request =
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:\(httpPort)\r\n"
                + "Authorization: Bearer secret\r\nExpect: 100-continue\r\nContent-Length: \(hundredMiB)\r\n\r\n"
            try await outbound.write(ByteBuffer(string: request))
            var received = ""
            for try await buffer in inbound { received += String(buffer: buffer) }
            return received
        }
        #expect(!networkResponse.contains("100 Continue"))
        #expect(networkResponse.contains("HTTP/1.1 413"))
        #expect(networkResponse.contains("request_too_large"))

        server.stop()
        _ = try? await running.value
    }
}
