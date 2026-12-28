import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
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

/// Verifies lazy model loading across single-model and directory modes, generation-only idle
/// tracking, `model_idle_seconds` unloading, `preload`, `keep_warm_on_battery`, background
/// priority transitions, and `/health` + `daemon.json` model state reporting.
struct LazyModelTests {
    /// Memory pressure frees memory of the experts after the cold prompt caches, but not of a model that was unloaded in the meantime.
    @Test func memoryPressureShrinksOnlyTheLoadedModel() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-relieve-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var configuration = Configuration()
        configuration.model = try Self.makeCheckpoint(in: root, name: "Alpha").path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        for isUnloaded in [false, true] {
            let gate = Gate()
            let engine = FakeHostedEngine(shedGate: gate)
            let host = ModelHost(
                readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
                releaseWiredBuffers: {}, engineLoader: { _, _, _ in engine })
            _ = try await host.loadHosted(for: configuration)
            // Asking does not wait for the model, so it reaches a running request.
            await host.requestRelief()
            #expect(engine.reliefRequests.withLockedValue { $0 } == 1)
            let relief = Task { await host.relievePressure() }
            while engine.shedCalls.withLockedValue({ $0 }) == 0 { try await Task.sleep(for: .milliseconds(5)) }
            if isUnloaded { await host.unload() }
            gate.open()
            await relief.value
            #expect(engine.expertShrinks.withLockedValue { $0 } == (isUnloaded ? 0 : 1))
        }
    }

    /// Creates a minimal valid synthetic checkpoint folder with a chat template and offline tokenizer.
    static func makeCheckpoint(in root: URL, name: String) throws -> URL {
        let folder = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: folder.appendingPathComponent("config.json"))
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
        let template = "{% for message in messages %}{{ message.role }}:{{ message.content }}{% endfor %}"
        try Data(template.utf8).write(to: folder.appendingPathComponent("chat_template.jinja"))
        return folder
    }

    /// Sends one raw HTTP request over a Unix socket and returns the complete response text.
    private static func sendHTTP(socketPath: String, request: String) async throws -> String {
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
        return received.withLockedValue { $0 }
    }

    /// Waits until `socketPath` accepts connections. A busy Mac can block every task for more than 6 seconds while MLX starts, so the limit is generous. A test that passes never waits for it.
    private static func waitForSocket(_ socketPath: String) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(60))
        while ContinuousClock.now < deadline {
            if Server.socketAnswers(socketPath) { return }
            try await Task.sleep(for: .milliseconds(20))
        }
        throw ConfigurationError(message: "socket did not appear at \(socketPath)")
    }

    /// Waits until `condition` returns true, or returns false after a minute, for the same reason as `waitForSocket`.
    private static func eventually(_ condition: @Sendable () async -> Bool) async -> Bool {
        let deadline = ContinuousClock.now.advanced(by: .seconds(60))
        while ContinuousClock.now < deadline {
            if await condition() { return true }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return await condition()
    }

    /// In both single-model and directory mode, metadata and refused requests never load the model,
    /// while several valid generation requests load a cold model once.
    @Test(arguments: [false, true])
    func metadataAndRefusedRequestsNeverLoadModelInEitherMode(directoryMode: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-lazy-\(directoryMode)-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let modelsRoot = root.appendingPathComponent("models")
        let checkpoint = try Self.makeCheckpoint(in: modelsRoot, name: "Alpha")

        let keyFile = root.appendingPathComponent("api.key")
        try Data("secret-key\n".utf8).write(to: keyFile)

        var configuration = Configuration()
        if directoryMode {
            configuration.modelsDirectory = modelsRoot.path
        } else {
            configuration.model = checkpoint.path
        }
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.socket = "/tmp/oiu-lazy-\(UUID().uuidString.prefix(8)).sock"
        // Also enable a loopback plain HTTP port so bad-key refusal is exercised before loading weights.
        configuration.http = Configuration.HTTP(
            address: NetworkAddressResolver.loopback, port: 0, apiKeyFile: keyFile.path)

        let loadCount = NIOLockedValueBox(0)
        let engine = FakeHostedEngine(script: [.content("ok")])
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {},
            engineLoader: { _, _, _ in
                loadCount.withLockedValue { $0 += 1 }
                return engine
            })
        let server = try Server(
            configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)

        // Bad API key check on the HTTP listener refuses without touching the model.
        var badKeyHead = HTTPRequestHead(version: .http1_1, method: .GET, uri: "/health")
        badKeyHead.headers.add(name: "Host", value: "127.0.0.1")
        badKeyHead.headers.add(name: "Authorization", value: "Bearer wrong")
        #expect(
            server.checkAccess(badKeyHead, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat) == .invalidAPIKey)
        #expect(loadCount.withLockedValue { $0 } == 0)

        // Start the server without the HTTP port (socket-only for deterministic ephemeral Unix socket testing).
        configuration.http = nil
        let socketServer = try Server(
            configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)
        let running = Task { try await socketServer.run() }
        try await Self.waitForSocket(configuration.socket)
        defer {
            socketServer.stop()
            Task { _ = try? await running.value }
        }

        // 1. /health reports model_loaded: false and loads nothing.
        let healthBefore = try await Self.sendHTTP(
            socketPath: configuration.socket, request: "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        #expect(healthBefore.contains(#""status":"ok""#))
        #expect(healthBefore.contains(#""model_loaded":false"#))

        // 2. /v1/models lists Alpha without loading weights.
        let modelsResponse = try await Self.sendHTTP(
            socketPath: configuration.socket, request: "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
        #expect(modelsResponse.contains(#""id":"Alpha""#))

        // 3. Unknown model (404), invalid JSON body (400), and count_tokens (200) load nothing.
        let unknownBody = #"{"model":"NoSuchModel","messages":[{"role":"user","content":"hi"}]}"#
        let unknownResponse = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(unknownBody.utf8.count)\r\n\r\n\(unknownBody)"
        )
        #expect(unknownResponse.contains("404"))

        let invalidBody = "{not-json"
        let invalidResponse = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(invalidBody.utf8.count)\r\n\r\n\(invalidBody)"
        )
        #expect(invalidResponse.contains("400"))

        let countBody = #"{"model":"Alpha","messages":[{"role":"user","content":"hi"}]}"#
        let countResponse = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(countBody.utf8.count)\r\n\r\n\(countBody)"
        )
        #expect(countResponse.contains("200 OK"))
        #expect(countResponse.contains(#""input_tokens""#))
        #expect(loadCount.withLockedValue { $0 } == 0)

        // Daemon state reports model_state = "configured" while unloaded.
        let stateBefore = DaemonState.report(cacheDirectory: configuration.cacheDirectory, pid: getpid())
        #expect(stateBefore?["model_state"] as? String == "configured")
        #expect(stateBefore?["model"] == nil)

        // 4. Multiple valid generation requests load the cold model exactly once.
        let chatBody = #"{"model":"Alpha","messages":[{"role":"user","content":"hi"}]}"#
        let chatRequest =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(chatBody.utf8.count)\r\n\r\n\(chatBody)"
        let firstAnswer = try await Self.sendHTTP(socketPath: configuration.socket, request: chatRequest)
        let secondAnswer = try await Self.sendHTTP(socketPath: configuration.socket, request: chatRequest)
        #expect(firstAnswer.contains("200 OK"))
        #expect(secondAnswer.contains("200 OK"))
        #expect(loadCount.withLockedValue { $0 } == 1)

        // /health and daemon state now report the model as loaded.
        let healthAfter = try await Self.sendHTTP(
            socketPath: configuration.socket, request: "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        #expect(healthAfter.contains(#""model_loaded":true"#))
        let stateAfter = DaemonState.report(cacheDirectory: configuration.cacheDirectory, pid: getpid())
        #expect(stateAfter?["model_state"] as? String == "loaded")
        #expect(stateAfter?["model"] as? String == "Alpha")

        socketServer.stop()
        try await running.value
    }

    /// `preload = true` loads the model at startup before any request arrives.
    @Test func preloadLoadsModelAtStartup() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-preload-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoint = try Self.makeCheckpoint(in: root, name: "Alpha")

        var configuration = Configuration()
        configuration.model = checkpoint.path
        configuration.preload = true
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.socket = "/tmp/oiu-preload-\(UUID().uuidString.prefix(8)).sock"

        let loadCount = NIOLockedValueBox(0)
        let engine = FakeHostedEngine(script: [.content("ok")])
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {},
            engineLoader: { _, _, _ in
                loadCount.withLockedValue { $0 += 1 }
                return engine
            })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)
        let running = Task { try await server.run() }
        try await Self.waitForSocket(configuration.socket)

        #expect(await Self.eventually { loadCount.withLockedValue { $0 } == 1 })
        let health = try await Self.sendHTTP(
            socketPath: configuration.socket, request: "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        #expect(health.contains(#""model_loaded":true"#))

        server.stop()
        try await running.value
    }

    /// A failed load returns an error, clears the loaded model, records `last_load_error` in state,
    /// and allows a later request to retry and succeed.
    @Test func failedLoadClearsStateAndAllowsRetry() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-fail-load-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoint = try Self.makeCheckpoint(in: root, name: "Alpha")

        var configuration = Configuration()
        configuration.model = checkpoint.path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.socket = "/tmp/oiu-failload-\(UUID().uuidString.prefix(8)).sock"

        let attempts = NIOLockedValueBox(0)
        let engine = FakeHostedEngine(script: [.content("recovered")])
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {},
            engineLoader: { _, _, _ in
                let attempt = attempts.withLockedValue { count -> Int in
                    count += 1
                    return count
                }
                if attempt == 1 {
                    throw ConfigurationError(message: "simulated weight read error")
                }
                return engine
            })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)
        let running = Task { try await server.run() }
        try await Self.waitForSocket(configuration.socket)

        let body = #"{"model":"Alpha","messages":[{"role":"user","content":"hi"}]}"#
        let request =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(body.utf8.count)\r\n\r\n\(body)"

        let first = try await Self.sendHTTP(socketPath: configuration.socket, request: request)
        #expect(first.contains("500"))
        // The client learns which model failed and where to find the reason.
        #expect(first.contains("Could not load the model \\\"Alpha\\\""))
        #expect(first.contains("oiu status"))
        let failedState = DaemonState.report(cacheDirectory: configuration.cacheDirectory, pid: getpid())
        #expect(failedState?["model"] == nil)
        #expect(failedState?["model_state"] as? String == "configured")
        #expect((failedState?["last_load_error"] as? String)?.contains("simulated weight read error") == true)

        let second = try await Self.sendHTTP(socketPath: configuration.socket, request: request)
        #expect(second.contains("200 OK"))
        #expect(second.contains("recovered"))
        let okState = DaemonState.report(cacheDirectory: configuration.cacheDirectory, pid: getpid())
        #expect(okState?["model"] as? String == "Alpha")
        #expect(okState?["model_state"] as? String == "loaded")
        #expect(okState?["last_load_error"] == nil)

        server.stop()
        try await running.value
    }

    /// The reason of a failed load names what mlx-swift-lm could not read.
    @Test func loadErrorMessageNamesTheReason() {
        let message = ModelHost.safeLoadErrorMessage(ModelFactoryError.unsupportedModelType("unknown_type"))
        #expect(message == "model load failed: Unsupported model type: unknown_type")
    }

    /// Repeated `/health` polling does not keep a loaded model past `model_idle_seconds`: weights
    /// unload, caches persist, wired buffers release, and `/health` reports `model_loaded: false`.
    @Test func healthPollingDoesNotPreventModelIdleUnload() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-model-idle-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoint = try Self.makeCheckpoint(in: root, name: "Alpha")

        var configuration = Configuration()
        configuration.model = checkpoint.path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.socket = "/tmp/oiu-midle-\(UUID().uuidString.prefix(8)).sock"

        let loadCount = NIOLockedValueBox(0)
        let wiredReleased = NIOLockedValueBox(0)
        let engine = FakeHostedEngine(script: [.content("hi")])
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: { wiredReleased.withLockedValue { $0 += 1 } },
            engineLoader: { _, _, _ in
                loadCount.withLockedValue { $0 += 1 }
                return engine
            })
        let server = try Server(
            configuration: configuration, sockets: nil, readTimeout: .seconds(60),
            modelIdleDurationOverride: .milliseconds(250), host: host)
        let running = Task { try await server.run() }
        try await Self.waitForSocket(configuration.socket)

        // Load via one generation request.
        let body = #"{"model":"Alpha","messages":[{"role":"user","content":"hi"}]}"#
        let chatRequest =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(body.utf8.count)\r\n\r\n\(body)"
        let response = try await Self.sendHTTP(socketPath: configuration.socket, request: chatRequest)
        #expect(response.contains("200 OK"))
        #expect(loadCount.withLockedValue { $0 } == 1)

        // Continuously poll /health across the 250 ms model_idle_seconds window. If polling kept the model loaded, it would stay loaded for this whole minute, so the long limit does not weaken the check.
        let pollEnd = ContinuousClock.now.advanced(by: .seconds(60))
        var sawUnloaded = false
        while ContinuousClock.now < pollEnd {
            let health = try await Self.sendHTTP(
                socketPath: configuration.socket, request: "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            if health.contains(#""model_loaded":false"#) {
                sawUnloaded = true
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }
        #expect(sawUnloaded)
        #expect(engine.persistCount.withLockedValue { $0 } >= 1)
        #expect(wiredReleased.withLockedValue { $0 } >= 1)
        // `/health` asks the host, and the state file follows a moment later.
        let cacheDirectory = configuration.cacheDirectory
        #expect(
            await Self.eventually {
                let state = DaemonState.report(cacheDirectory: cacheDirectory, pid: getpid())
                return state?["model_state"] as? String == "configured" && state?["model"] == nil
            })

        // A later generation reloads the model cleanly.
        let second = try await Self.sendHTTP(socketPath: configuration.socket, request: chatRequest)
        #expect(second.contains("200 OK"))
        #expect(loadCount.withLockedValue { $0 } == 2)

        server.stop()
        try await running.value
    }

    /// Background priority activates while idle, clears for each request before the model load,
    /// re-activates after the last response, and works with the real macOS `PRIO_DARWIN_BG` syscall.
    @Test func processPriorityEntersBackgroundWhileIdleAndClearsBeforeLoad() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-prio-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoint = try Self.makeCheckpoint(in: root, name: "Alpha")

        var configuration = Configuration()
        configuration.model = checkpoint.path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.socket = "/tmp/oiu-prio-\(UUID().uuidString.prefix(8)).sock"

        let transitions = NIOLockedValueBox<[Bool]>([])
        let inBackground = NIOLockedValueBox(false)
        let inBackgroundDuringLoad = NIOLockedValueBox<Bool?>(nil)
        let priority = ProcessPriorityController { background in
            inBackground.withLockedValue { $0 = background }
            transitions.withLockedValue { $0.append(background) }
        }
        let engine = FakeHostedEngine(script: [.content("fast")])
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {},
            engineLoader: { _, _, _ in
                inBackgroundDuringLoad.withLockedValue { $0 = inBackground.withLockedValue { $0 } }
                return engine
            })
        let server = try Server(
            configuration: configuration, sockets: nil, readTimeout: .seconds(60),
            priorityController: priority, host: host)
        let running = Task { try await server.run() }
        try await Self.waitForSocket(configuration.socket)

        // Idle server enters background state.
        #expect(await Self.eventually { inBackground.withLockedValue { $0 } == true })

        // Metadata /health does not lift background state.
        _ = try await Self.sendHTTP(
            socketPath: configuration.socket, request: "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        #expect(inBackground.withLockedValue { $0 } == true)

        // Generation lifts background state BEFORE loading weights and re-enters it afterwards.
        let body = #"{"model":"Alpha","messages":[{"role":"user","content":"hi"}]}"#
        let chatRequest =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(body.utf8.count)\r\n\r\n\(body)"
        let answer = try await Self.sendHTTP(socketPath: configuration.socket, request: chatRequest)
        #expect(answer.contains("200 OK"))
        #expect(inBackgroundDuringLoad.withLockedValue { $0 } == false)
        #expect(await Self.eventually { inBackground.withLockedValue { $0 } == true })

        // A request is parsed at normal priority too, also when it is then refused before it gets a place in the queue.
        for path in ["/v1/chat/completions", "/v1/messages/count_tokens", "/v1/embeddings"] {
            let before = transitions.withLockedValue { $0.count }
            let refused = try await Self.sendHTTP(
                socketPath: configuration.socket,
                request: "POST \(path) HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1\r\n\r\n{")
            #expect(refused.contains("400 Bad Request"))
            #expect(
                await Self.eventually { transitions.withLockedValue { Array($0.dropFirst(before)) } == [false, true] })
        }

        server.stop()
        try await running.value
        #expect(inBackground.withLockedValue { $0 } == false)
        #expect(
            transitions.withLockedValue { $0 } == [true, false, true, false, true, false, true, false, true, false])

        // Verify the real Darwin `setpriority(PRIO_DARWIN_PROCESS, 0, PRIO_DARWIN_BG)` round trip.
        defer { ProcessPriorityController.setDarwinBackground(false) }
        ProcessPriorityController.setDarwinBackground(true)
        #expect(ProcessPriorityController.isDarwinBackground())
        ProcessPriorityController.setDarwinBackground(false)
        #expect(!ProcessPriorityController.isDarwinBackground())
    }

    /// Validates `preload`, `model_idle_seconds`, and `keep_warm_on_battery` settings globally and per model.
    @Test func lazyModelSettingsResolveAndValidate() throws {
        // Default model_idle_seconds clamps down to idle_seconds when idle_seconds < 300.
        let shortIdle = try Configuration.resolve(values: ["model": "/m", "idle_seconds": 60], flags: [:])
        #expect(shortIdle.idleSeconds == 60)
        #expect(shortIdle.modelIdleSeconds == 60)
        #expect(shortIdle.preload == false)
        #expect(shortIdle.keepWarmOnBattery == true)

        // Explicit model_idle_seconds > idle_seconds is refused.
        #expect(throws: ConfigurationError.self) {
            _ = try Configuration.resolve(
                values: ["model": "/m", "idle_seconds": 60, "model_idle_seconds": 120], flags: [:])
        }

        // Valid explicit flags and per-model profile overrides.
        let configured = try Configuration.resolve(
            values: [
                "model": "/tmp/Alpha",
                "idle_seconds": 600,
                "model_idle_seconds": 120,
                "preload": true,
                "keep_warm_on_battery": false,
            ], flags: [:])
        #expect(configured.modelIdleSeconds == 120)
        #expect(configured.preload == true)
        #expect(configured.keepWarmOnBattery == false)

        // Per-model profile setting model_idle_seconds > idle_seconds is refused.
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-prof-idle-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoint = try Self.makeCheckpoint(in: root, name: "Alpha")
        let badProfile = try Configuration.resolve(
            values: [
                "model": checkpoint.path,
                "idle_seconds": 60,
                "models": ["Alpha": ["model_idle_seconds": 90]],
            ], flags: [:])
        #expect(throws: ConfigurationError.self) {
            _ = try ModelCatalog(badProfile)
        }
    }

    /// Keep-warm ticks stop cleanly at their deadline instead of polling forever, stop on demand,
    /// and do not start while running on battery when `keep_warm_on_battery = false`.
    @Test func keepWarmStopsAtDeadlineAndRespectsBattery() async throws {
        /// Minimal language model stub for constructing an `Engine` without loading weights.
        final class StubModel: Module, LLMModel, @unchecked Sendable {
            let vocabularySize = 4
            var loraLayers: [Module] { [] }
            func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
                MLXArray.zeros([1, 1, 4])
            }
            func newCache(parameters: GenerateParameters?) -> [any KVCache] { [] }
            func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
        }
        struct StubProcessor: UserInputProcessor {
            func prepare(input: UserInput) async throws -> LMInput { LMInput(tokens: MLXArray([Int32(0)])) }
        }

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-kw-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoint = try Self.makeCheckpoint(in: root, name: "Alpha")
        let tokenizer = CharacterTokenizer()
        let renderer = try PromptRenderer(modelDirectory: checkpoint, tokenizer: tokenizer)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: checkpoint),
            model: StubModel(), processor: StubProcessor(), tokenizer: tokenizer)
        let container = ModelContainer(context: context)

        // 1. Battery power with keepWarmOnBattery = false starts no keep-warm task.
        let onBattery = NIOLockedValueBox(true)
        let batteryEngine = Engine(
            container: container, renderer: renderer, sampling: SamplingDefaults(modelDirectory: checkpoint),
            prefillStepSize: 16, cacheBudget: 0, snapshotInterval: 0,
            keepWarmWindowOverride: .milliseconds(120), keepWarmOnBattery: false,
            isOnBattery: { onBattery.withLockedValue { $0 } })
        batteryEngine.startKeepingWarm(interval: .milliseconds(25))
        #expect(!batteryEngine.isKeepWarmActive)

        // Switching to AC power lets keep-warm start, and the task ends cleanly once the 120 ms window elapses.
        onBattery.withLockedValue { $0 = false }
        batteryEngine.lastActive.withLockedValue { $0 = .now }
        batteryEngine.startKeepingWarm(interval: .milliseconds(25))
        #expect(batteryEngine.isKeepWarmActive)
        #expect(await Self.eventually { !batteryEngine.isKeepWarmActive })

        // 2. Explicit stopKeepingWarm cancels the task immediately.
        batteryEngine.lastActive.withLockedValue { $0 = .now }
        batteryEngine.startKeepingWarm(interval: .milliseconds(50))
        #expect(batteryEngine.isKeepWarmActive)
        batteryEngine.stopKeepingWarm()
        #expect(!batteryEngine.isKeepWarmActive)
    }

    /// Verifies Unix-socket-only `POST /v1/oiu/load` and `POST /v1/oiu/unload` lifecycle,
    /// including already-loaded no-op, unknown model 404, `if_idle: true` 409 while busy,
    /// and 404 refusal on plain HTTP network listeners.
    @Test func explicitLoadAndUnloadEndpointsWorkOnUnixSocketOnly() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-load-ep-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoint = try Self.makeCheckpoint(in: root, name: "Alpha")
        let keyFile = root.appendingPathComponent("api-key")
        try Data("secret-key\n".utf8).write(to: keyFile)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: keyFile.path)

        let httpPort = Int.random(in: 24_000...45_000)
        var configuration = Configuration()
        configuration.model = checkpoint.path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.socket = "/tmp/oiu-load-\(UUID().uuidString.prefix(8)).sock"
        configuration.http = Configuration.HTTP(address: "127.0.0.1", port: httpPort, apiKeyFile: keyFile.path)

        let gate = Gate()
        let loadCount = NIOLockedValueBox(0)
        let releaseCount = NIOLockedValueBox(0)
        let hostedEngine = FakeHostedEngine(script: [.content("ok")], gate: gate)
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 },
            writeMemoryLimit: { _ in },
            clearMLXCache: {},
            releaseWiredBuffers: { releaseCount.withLockedValue { $0 += 1 } },
            engineLoader: { _, _, _ in
                loadCount.withLockedValue { $0 += 1 }
                return hostedEngine
            })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)
        let running = Task { try await server.run() }
        try await Self.waitForSocket(configuration.socket)
        defer {
            server.stop()
            Task { _ = try? await running.value }
        }

        // 1. Unknown model returns 404 without loading.
        let badBody = #"{"model":"DoesNotExist"}"#
        let badResp = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/oiu/load HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(badBody.utf8.count)\r\n\r\n\(badBody)"
        )
        #expect(badResp.contains("404"))
        #expect(loadCount.withLockedValue { $0 } == 0)

        // 2. Empty body loads the single configured model, and a second load is an already_loaded no-op.
        let firstLoad = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request: "POST /v1/oiu/load HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n")
        #expect(firstLoad.contains("200 OK"))
        #expect(firstLoad.contains(#""status":"loaded""#))
        #expect(firstLoad.contains(#""model":"Alpha""#))
        #expect(firstLoad.contains(#""already_loaded":false"#))
        #expect(loadCount.withLockedValue { $0 } == 1)

        let secondLoad = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request: "POST /v1/oiu/load HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n")
        #expect(secondLoad.contains("200 OK"))
        #expect(secondLoad.contains(#""already_loaded":true"#))
        #expect(loadCount.withLockedValue { $0 } == 1)

        // 3. While a generation holds the scheduler, `if_idle: true` returns 409 Conflict immediately.
        let chatBody = #"{"model":"Alpha","messages":[{"role":"user","content":"hi"}]}"#
        let inFlightChat = Task {
            try await Self.sendHTTP(
                socketPath: configuration.socket,
                request:
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(chatBody.utf8.count)\r\n\r\n\(chatBody)"
            )
        }
        #expect(await Self.eventually { hostedEngine.isBusy })
        let ifIdleBody = #"{"if_idle":true}"#
        let busyUnload = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request:
                "POST /v1/oiu/unload HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(ifIdleBody.utf8.count)\r\n\r\n\(ifIdleBody)"
        )
        #expect(busyUnload.contains("409"))

        // Release the generation, then unload cleanly.
        gate.open()
        let chatResponse = try await inFlightChat.value
        #expect(chatResponse.contains("200 OK"))

        let unloadResponse = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request: "POST /v1/oiu/unload HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n")
        #expect(unloadResponse.contains("200 OK"))
        #expect(unloadResponse.contains(#""status":"unloaded""#))
        #expect(unloadResponse.contains(#""model":"Alpha""#))
        #expect(releaseCount.withLockedValue { $0 } >= 1)

        // Unloading again when nothing is loaded returns model: null.
        let unloadAgain = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request: "POST /v1/oiu/unload HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n")
        #expect(unloadAgain.contains("200 OK"))
        #expect(unloadAgain.contains(#""model":null"#))

        // 4. Plain HTTP listener refuses /v1/oiu/load and /v1/oiu/unload with 404 even with a valid API key.
        var loadURLRequest = URLRequest(url: URL(string: "http://127.0.0.1:\(httpPort)/v1/oiu/load")!)
        loadURLRequest.httpMethod = "POST"
        loadURLRequest.setValue("Bearer secret-key", forHTTPHeaderField: "Authorization")
        loadURLRequest.httpBody = Data("{}".utf8)
        let (_, loadHTTPResponse) = try await URLSession.shared.data(for: loadURLRequest)
        #expect((loadHTTPResponse as? HTTPURLResponse)?.statusCode == 404)

        var unloadURLRequest = URLRequest(url: URL(string: "http://127.0.0.1:\(httpPort)/v1/oiu/unload")!)
        unloadURLRequest.httpMethod = "POST"
        unloadURLRequest.setValue("Bearer secret-key", forHTTPHeaderField: "Authorization")
        unloadURLRequest.httpBody = Data("{}".utf8)
        let (_, unloadHTTPResponse) = try await URLSession.shared.data(for: unloadURLRequest)
        #expect((unloadHTTPResponse as? HTTPURLResponse)?.statusCode == 404)

        // 5. CLI wrappers `Commands.loadModel` and `Commands.unloadWeights` talk to the Unix socket end to end.
        let cliLoaded = try await runBlockingCommand { [configuration] in
            try Commands.loadModel(configuration: configuration, model: "Alpha")
        }
        #expect(cliLoaded["status"] as? String == "loaded")
        #expect(cliLoaded["model"] as? String == "Alpha")
        let cliUnloaded = try await runBlockingCommand { [configuration] in
            try Commands.unloadWeights(configuration: configuration, ifIdle: true, hasExplicitConfig: true)
        }
        #expect(cliUnloaded["status"] as? String == "unloaded")
        #expect(cliUnloaded["model"] as? String == "Alpha")

        // 6. GET /v1/oiu/metrics serves OpenMetrics and JSON on Unix socket without loading weights, and returns 404 on HTTP.
        let loadsBeforeMetrics = loadCount.withLockedValue { $0 }
        let promResponse = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request: "GET /v1/oiu/metrics HTTP/1.1\r\nHost: localhost\r\n\r\n")
        #expect(promResponse.contains("200 OK"))
        #expect(promResponse.contains("text/plain; version=0.0.4"))
        #expect(promResponse.contains("oiu_up 1"))
        #expect(promResponse.contains("oiu_model_loaded 0"))
        #expect(promResponse.contains("oiu_requests_total{endpoint=\"/v1/oiu/load\",status=\"200\"}"))

        let jsonMetricsResponse = try await Self.sendHTTP(
            socketPath: configuration.socket,
            request: "GET /v1/oiu/metrics HTTP/1.1\r\nHost: localhost\r\nAccept: application/json\r\n\r\n")
        #expect(jsonMetricsResponse.contains("200 OK"))
        #expect(jsonMetricsResponse.contains("application/json"))
        #expect(jsonMetricsResponse.contains(#""model_state":"configured""#))
        #expect(loadCount.withLockedValue { $0 } == loadsBeforeMetrics)

        var metricsURLRequest = URLRequest(url: URL(string: "http://127.0.0.1:\(httpPort)/v1/oiu/metrics")!)
        metricsURLRequest.setValue("Bearer secret-key", forHTTPHeaderField: "Authorization")
        let (_, metricsHTTPResponse) = try await URLSession.shared.data(for: metricsURLRequest)
        #expect((metricsHTTPResponse as? HTTPURLResponse)?.statusCode == 404)

        // 7. `oiu status --watch` option parsing validates interval bounds and `--interval` dependency.
        #expect(
            try Commands.parseStatusOptions(["--watch", "--interval", "0.5"])
                == Commands.StatusOptions(watch: true, intervalSeconds: 0.5, explicitConfig: nil))
        #expect(throws: ConfigurationError.self) { _ = try Commands.parseStatusOptions(["--interval", "1"]) }
        #expect(throws: ConfigurationError.self) {
            _ = try Commands.parseStatusOptions(["--watch", "--interval", "0.1"])
        }

        server.stop()
        try await running.value
    }

    /// `oiu bench` validates CLI options, preloads via `/v1/oiu/load`, and streams cold + cached
    /// turns over the Unix socket via SwiftNIO without linking MLX.
    @Test func benchCommandStreamsOverUnixSocket() async throws {
        // Option parsing defaults, explicit flags, and validation errors.
        #expect(
            try Commands.parseBenchOptions([])
                == Commands.BenchOptions(model: nil, promptTokens: 512, outputTokens: 64, runs: 1))
        #expect(
            try Commands.parseBenchOptions(["Alpha", "--prompt-tokens", "128", "--output-tokens=16", "--runs", "2"])
                == Commands.BenchOptions(model: "Alpha", promptTokens: 128, outputTokens: 16, runs: 2))
        #expect(throws: ConfigurationError.self) {
            _ = try Commands.parseBenchOptions(["--prompt-tokens", "4"])
        }
        #expect(throws: ConfigurationError.self) {
            _ = try Commands.parseBenchOptions(["--output-tokens", "0"])
        }
        #expect(throws: ConfigurationError.self) {
            _ = try Commands.parseBenchOptions(["--runs", "0"])
        }
        #expect(throws: ConfigurationError.self) {
            _ = try Commands.parseBenchOptions(["Alpha", "Beta"])
        }

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-bench-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoint = try Self.makeCheckpoint(in: root, name: "Alpha")

        var configuration = Configuration()
        configuration.model = checkpoint.path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.socket = "/tmp/oiu-bench-\(UUID().uuidString.prefix(8)).sock"

        let engine = FakeHostedEngine(
            script: [.content("One "), .content("two "), .content("three.")],
            simulatedReusedTokens: 80)
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {},
            engineLoader: { _, _, _ in engine })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)
        let running = Task { try await server.run() }
        try await Self.waitForSocket(configuration.socket)
        defer {
            server.stop()
            Task { _ = try? await running.value }
        }

        let report = try await runBlockingCommand { [configuration] in
            try Commands.bench(
                configuration: configuration,
                options: Commands.BenchOptions(model: "Alpha", promptTokens: 128, outputTokens: 16, runs: 2),
                nonce: "test0001")
        }
        #expect(report["model"] as? String == "Alpha")
        #expect(report["runs"] as? Int == 2)
        #expect((report["prompt_tokens"] as? Int ?? 0) > 0)
        #expect(report["output_tokens"] as? Int == 3)
        #expect((report["cached_prompt_tokens"] as? Int ?? 0) > (report["prompt_tokens"] as? Int ?? 0))
        #expect(report["cached_tokens"] as? Int == 80)
        #expect((report["cold_ttft_seconds"] as? Double ?? -1) >= 0)
        #expect((report["cached_ttft_seconds"] as? Double ?? -1) >= 0)
        #expect((report["decode_tok_s"] as? Double ?? -1) > 0)

        server.stop()
        try await running.value
    }
}
