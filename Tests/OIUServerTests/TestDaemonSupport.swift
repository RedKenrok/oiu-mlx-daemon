import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOPosix

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// A client connection that sends raw HTTP bytes over a Unix socket and collects the answer.
final class RawConnection: Sendable {
    private let received = NIOLockedValueBox("")
    private let finished = NIOLockedValueBox(false)
    private let closeGate = Gate()
    private let task: Task<Void, Error>

    /// Connects to `path` and sends `request`.
    init(path: String, request: String) async throws {
        let channel = try await ClientBootstrap(group: MultiThreadedEventLoopGroup.singleton)
            .connect(unixDomainSocketPath: path) { channel in
                channel.eventLoop.makeCompletedFuture {
                    try NIOAsyncChannel<ByteBuffer, ByteBuffer>(wrappingChannelSynchronously: channel)
                }
            }
        let received = received
        let finished = finished
        let closeGate = closeGate
        task = Task {
            defer { finished.withLockedValue { $0 = true } }
            try await channel.executeThenClose { inbound, outbound in
                if !request.isEmpty {
                    try await outbound.write(ByteBuffer(string: request))
                }
                try await withThrowingTaskGroup(of: Void.self) { group in
                    group.addTask {
                        for try await buffer in inbound {
                            received.withLockedValue { $0 += String(buffer: buffer) }
                        }
                    }
                    group.addTask { try await closeGate.wait() }
                    _ = try await group.next()
                    group.cancelAll()
                }
            }
        }
    }

    /// Everything received so far.
    var text: String { received.withLockedValue { $0 } }

    /// Whether the server closed the connection or the read loop finished.
    var isClosed: Bool { finished.withLockedValue { $0 } }

    /// Waits until the answer contains `expected`, or returns false after `seconds`. The limit is generous, because a busy Mac can pause any test, and a test that passes never waits for it.
    func waitFor(_ expected: String, seconds: Double = 60) async -> Bool {
        let deadline = ContinuousClock.now.advanced(by: .seconds(seconds))
        while ContinuousClock.now < deadline {
            if text.contains(expected) { return true }
            try? await Task.sleep(for: .milliseconds(15))
        }
        return text.contains(expected)
    }

    /// Waits until the server closes the connection, or returns false after `seconds`.
    func waitUntilClosed(seconds: Double = 5) async -> Bool {
        let deadline = ContinuousClock.now.advanced(by: .seconds(seconds))
        while ContinuousClock.now < deadline {
            if isClosed { return true }
            try? await Task.sleep(for: .milliseconds(15))
        }
        return isClosed
    }

    /// Closes the connection, as a client that leaves does.
    func close() async {
        closeGate.open()
        _ = try? await task.value
    }
}

/// A daemon on a temporary Unix socket whose model is backed by a `FakeHostedEngine`.
struct TestDaemon {
    let server: Server
    let socket: String
    let root: URL
    let running: Task<Void, Error>

    /// Starts a daemon with `queueSize` waiting places that serves `engine` as the model `Alpha`.
    static func start(
        queueSize: Int,
        engine: FakeHostedEngine,
        readTimeout: Duration = .seconds(30),
        headReadDeadline: Duration = .seconds(60),
        bodyReadDeadline: Duration = .seconds(300),
        keepAliveInterval: Duration = .seconds(15),
        keepAlivePollInterval: Duration = .seconds(5),
        maxConnections: Int? = nil
    ) async throws -> TestDaemon {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-daemon-\(UUID().uuidString)")
        let folder = root.appendingPathComponent("models/Alpha")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "model.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent(file))
        }
        var configuration = Configuration()
        configuration.modelsDirectory = root.appendingPathComponent("models").path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        // A Unix socket path may hold about 100 bytes, so it stays short.
        configuration.socket = "/tmp/oiu-test-\(UUID().uuidString.prefix(8)).sock"
        configuration.queueSize = queueSize
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {},
            engineLoader: { _, _, _ in engine })
        let server = try Server(
            configuration: configuration, sockets: nil, readTimeout: readTimeout,
            headReadDeadline: headReadDeadline, bodyReadDeadline: bodyReadDeadline,
            maxConnections: maxConnections,
            keepAliveInterval: keepAliveInterval, keepAlivePollInterval: keepAlivePollInterval,
            host: host)
        _ = try await host.loadHosted(for: server.catalog.models[0])
        let running = Task { try await server.run() }
        let socket = configuration.socket
        for _ in 0..<250 where !FileManager.default.fileExists(atPath: socket) {
            try await Task.sleep(for: .milliseconds(20))
        }
        return TestDaemon(server: server, socket: socket, root: root, running: running)
    }

    /// Sends a raw HTTP POST request to `path` with JSON `body`.
    func post(path: String, body: String, extraHeaders: String = "") async throws -> RawConnection {
        let head =
            "POST \(path) HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            + "\(extraHeaders)Content-Length: \(body.utf8.count)\r\n\r\n"
        return try await RawConnection(path: socket, request: head + body)
    }

    /// Sends a raw HTTP GET request to `path`.
    func get(path: String) async throws -> RawConnection {
        try await RawConnection(path: socket, request: "GET \(path) HTTP/1.1\r\nHost: localhost\r\n\r\n")
    }

    /// Sends a chat request for the model, streamed or not.
    func request(stream: Bool) async throws -> RawConnection {
        let body = #"{"model":"Alpha","stream":\#(stream),"messages":[{"role":"user","content":"hi"}]}"#
        return try await post(path: "/v1/chat/completions", body: body)
    }

    /// The requests that wait for the model, as `oiu status` shows them.
    var waiting: Int {
        var count = 0
        server.state.update { count = $0.waiting }
        return count
    }

    /// Waits until `condition` holds, for at most a minute.
    func eventually(_ condition: () -> Bool) async -> Bool {
        for _ in 0..<3_000 {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return condition()
    }

    /// Stops the daemon and removes its files.
    func stop() async {
        server.stop()
        _ = try? await running.value
        try? FileManager.default.removeItem(at: root)
    }
}

/// Carries the result of blocking work back to the test. Only one side touches the value at a time.
private struct BlockingOutcome<Value>: @unchecked Sendable {
    let result: Result<Value, any Error>
}

/// Runs a command that blocks its thread until the daemon answers. In real use the command and the daemon are separate processes. Here they share Swift's few task threads, so a command that blocks one of them can leave the daemon without a thread to answer on. A dispatch thread of its own prevents that deadlock.
func runBlockingCommand<Value>(_ command: @escaping @Sendable () throws -> Value) async throws -> Value {
    let outcome = await withCheckedContinuation { (continuation: CheckedContinuation<BlockingOutcome<Value>, Never>) in
        DispatchQueue.global().async {
            continuation.resume(returning: BlockingOutcome(result: Result { try command() }))
        }
    }
    return try outcome.result.get()
}
