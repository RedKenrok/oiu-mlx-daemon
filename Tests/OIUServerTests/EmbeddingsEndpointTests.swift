import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOPosix
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUProtocol
@testable import OIUServer

/// Deterministic fake embedding engine used to verify `/v1/embeddings` routing and co-residence with chat models.
private final class FakeHostedEmbeddingEngine: HostedEmbeddingEngine, @unchecked Sendable {
    let modelName: String
    let estimatedMemoryBytes: Int
    let callCount = NIOLockedValueBox(0)

    /// Creates a fake embedding engine reporting `estimatedMemoryBytes`.
    init(modelName: String, estimatedMemoryBytes: Int = 100_000_000) {
        self.modelName = modelName
        self.estimatedMemoryBytes = estimatedMemoryBytes
    }

    /// Returns deterministic 4-element L2-normalized vectors derived from each input's length.
    func embed(_ request: EmbeddingsRequest) async throws -> (vectors: [[Float]], promptTokens: Int) {
        callCount.withLockedValue { $0 += 1 }
        var vectors: [[Float]] = []
        var totalTokens = 0
        for item in request.inputs {
            let count: Int
            switch item {
            case .text(let text): count = max(1, text.split(separator: " ").count)
            case .tokens(let tokens): count = tokens.count
            }
            totalTokens += count
            let base: [Float] = [Float(count), 1.0, 0.5, 0.25]
            let dimension = request.dimensions ?? base.count
            guard dimension <= base.count else {
                throw APIError.invalidRequest("Requested dimensions exceeds hidden size.")
            }
            let slice = Array(base.prefix(dimension))
            let norm = sqrt(slice.reduce(0) { $0 + $1 * $1 })
            vectors.append(slice.map { $0 / max(norm, 1e-6) })
        }
        return (vectors: vectors, promptTokens: totalTokens)
    }
}

/// Verifies `/v1/models` embedding capability discovery, `/v1/embeddings` endpoint behaviour,
/// cross-type 400 refusals, and co-resident chat + embedding execution without reloading the chat model.
struct EmbeddingsEndpointTests {
    /// Creates a minimal embedding checkpoint folder recognized by `ModelCatalog`.
    private static func makeEmbeddingCheckpoint(in root: URL, name: String) throws -> URL {
        let folder = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let config: [String: Any] = [
            "model_type": "bert",
            "architectures": ["BertModel"],
            "hidden_size": 4,
            "max_position_embeddings": 512,
        ]
        try JSONSerialization.data(withJSONObject: config).write(to: folder.appendingPathComponent("config.json"))
        try Data().write(to: folder.appendingPathComponent("model.safetensors"))
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent("tokenizer.json"))
        try Data(#"[{"type":"sentence_transformers.models.Normalize"}]"#.utf8).write(
            to: folder.appendingPathComponent("modules.json"))
        return folder
    }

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

    /// Waits for `socketPath` to accept Unix socket connections. A busy Mac can block every task for more than 6 seconds while MLX starts, so the limit is generous. A test that passes never waits for it.
    private static func waitForSocket(_ socketPath: String) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(60))
        while ContinuousClock.now < deadline {
            if Server.socketAnswers(socketPath) { return }
            try await Task.sleep(for: .milliseconds(20))
        }
        throw ConfigurationError(message: "socket did not appear at \(socketPath)")
    }

    /// A response far larger than the socket buffer arrives in full, although the daemon closes the
    /// connection right after it.
    @Test func largeResponseArrivesInFull() async throws {
        let root = URL(fileURLWithPath: "/tmp/oiu-emb-\(UUID().uuidString.prefix(8))")
        defer { try? FileManager.default.removeItem(at: root) }
        let modelsRoot = root.appendingPathComponent("models")
        _ = try Self.makeEmbeddingCheckpoint(in: modelsRoot, name: "EmbedModel")

        var configuration = Configuration()
        configuration.modelsDirectory = modelsRoot.path
        configuration.socket = root.appendingPathComponent("oiu.sock").path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        let host = ModelHost(
            engineLoader: { _, _, _ in FakeHostedEngine(script: [.content("hi")]) },
            embeddingLoader: { FakeHostedEmbeddingEngine(modelName: $0.resolvedModelID) },
            availableMemoryBytes: { _ in 8_000_000_000 })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)
        let runTask = Task { try await server.run() }
        defer {
            server.stop()
            runTask.cancel()
        }
        try await Self.waitForSocket(configuration.socket)

        let inputCount = 8_000
        let inputs = Array(repeating: #""a""#, count: inputCount).joined(separator: ",")
        let body = #"{"model":"EmbedModel","input":[\#(inputs)]}"#
        let response = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(body.utf8.count)\r\n\r\n\(body)")
        #expect(response.status == 200)
        let parsed = try #require(
            JSONSerialization.jsonObject(with: Data(response.body.utf8)) as? [String: Any])
        #expect((parsed["data"] as? [Any])?.count == inputCount)
    }

    /// Alternates chat and embedding requests over HTTP and verifies that `/v1/models` advertises
    /// `embeddings: true`, wrong-type requests get HTTP 400, and the chat model is loaded only once.
    @Test func chatAndEmbeddingModelsCoexistWithoutReloadingChatModel() async throws {
        let root = URL(fileURLWithPath: "/tmp/oiu-emb-\(UUID().uuidString.prefix(8))")
        defer { try? FileManager.default.removeItem(at: root) }
        let modelsRoot = root.appendingPathComponent("models")
        _ = try LazyModelTests.makeCheckpoint(in: modelsRoot, name: "ChatModel")
        _ = try Self.makeEmbeddingCheckpoint(in: modelsRoot, name: "EmbedModel")

        var configuration = Configuration()
        configuration.modelsDirectory = modelsRoot.path
        configuration.socket = root.appendingPathComponent("oiu.sock").path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.contextWindow = 4_096

        let chatLoadCount = NIOLockedValueBox(0)
        let embedLoadCount = NIOLockedValueBox(0)
        let host = ModelHost(
            engineLoader: { _, _, _ in
                chatLoadCount.withLockedValue { $0 += 1 }
                return FakeHostedEngine(script: [.content("hi")])
            },
            embeddingLoader: { modelConfiguration in
                embedLoadCount.withLockedValue { $0 += 1 }
                return FakeHostedEmbeddingEngine(modelName: modelConfiguration.resolvedModelID)
            },
            availableMemoryBytes: { _ in 8_000_000_000 })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)
        let runTask = Task { try await server.run() }
        defer {
            server.stop()
            runTask.cancel()
        }
        try await Self.waitForSocket(configuration.socket)

        // /v1/models advertises embeddings: true for EmbedModel and false for ChatModel.
        let modelsResponse = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request: "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
        #expect(modelsResponse.status == 200)
        let modelsJSON = try #require(
            JSONSerialization.jsonObject(with: Data(modelsResponse.body.utf8)) as? [String: Any])
        let listed = try #require(modelsJSON["data"] as? [[String: Any]])
        let embedEntry = try #require(listed.first { ($0["id"] as? String) == "EmbedModel" })
        let chatEntry = try #require(listed.first { ($0["id"] as? String) == "ChatModel" })
        #expect((embedEntry["capabilities"] as? [String: Any])?["embeddings"] as? Bool == true)
        #expect((chatEntry["capabilities"] as? [String: Any])?["embeddings"] as? Bool == false)

        // Chat request to embedding model gets 400; embedding request to chat model gets 400.
        let chatToEmbedBody = #"{"model":"EmbedModel","messages":[{"role":"user","content":"hi"}]}"#
        let chatToEmbed = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(chatToEmbedBody.utf8.count)\r\n\r\n\(chatToEmbedBody)"
        )
        #expect(chatToEmbed.status == 400)

        let embedToChatBody = #"{"model":"ChatModel","input":"hello"}"#
        let embedToChat = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(embedToChatBody.utf8.count)\r\n\r\n\(embedToChatBody)"
        )
        #expect(embedToChat.status == 400)

        // Alternate chat -> embed -> chat -> embed: each model loads once and stays co-resident.
        let chatBody = #"{"model":"ChatModel","messages":[{"role":"user","content":"hello"}],"stream":false}"#
        let chat1 = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(chatBody.utf8.count)\r\n\r\n\(chatBody)"
        )
        #expect(chat1.status == 200)

        let embedBody = #"{"model":"EmbedModel","input":["hello world","code search"],"dimensions":2}"#
        let embed1 = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(embedBody.utf8.count)\r\n\r\n\(embedBody)"
        )
        #expect(embed1.status == 200)
        let embedJSON = try #require(
            JSONSerialization.jsonObject(with: Data(embed1.body.utf8)) as? [String: Any])
        let vectors = try #require(embedJSON["data"] as? [[String: Any]])
        #expect(vectors.count == 2)
        #expect((vectors[0]["embedding"] as? [Any])?.count == 2)

        let chat2 = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(chatBody.utf8.count)\r\n\r\n\(chatBody)"
        )
        #expect(chat2.status == 200)

        let embedBase64Body = #"{"model":"EmbedModel","input":"hello","encoding_format":"base64"}"#
        let embed2 = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(embedBase64Body.utf8.count)\r\n\r\n\(embedBase64Body)"
        )
        #expect(embed2.status == 200)

        #expect(chatLoadCount.withLockedValue { $0 } == 1)
        #expect(embedLoadCount.withLockedValue { $0 } == 1)
    }
}
