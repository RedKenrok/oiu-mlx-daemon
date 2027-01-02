import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import NIOConcurrencyHelpers
import NIOCore
import NIOHTTP1
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// Minimal LLMModel that runs chunked prefill through `LLMModel.prepareInChunks` and records each
/// chunk after a short sleep so tests can cancel or stop prefill mid-segment.
final class ChunkCountingLanguageModel: Module, LLMModel, @unchecked Sendable {
    let vocabularySize = 32
    let chunkDelayMilliseconds: UInt64
    let chunksProcessed = NIOLockedValueBox(0)
    let onChunk: (@Sendable (Int) -> Void)?

    /// Creates a fake model that sleeps `chunkDelayMilliseconds` on every forward pass and calls `onChunk`.
    init(chunkDelayMilliseconds: UInt64 = 30, onChunk: (@Sendable (Int) -> Void)? = nil) {
        self.chunkDelayMilliseconds = chunkDelayMilliseconds
        self.onChunk = onChunk
        super.init()
    }

    /// Appends dummy keys and values to the KV cache and returns zero logits for the last token.
    func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        let count = chunksProcessed.withLockedValue { value -> Int in
            value += 1
            return value
        }
        let batch = inputs.ndim == 2 ? inputs.dim(0) : 1
        let length = inputs.ndim == 2 ? inputs.dim(1) : inputs.dim(0)
        if let cache {
            let dummy = MLXArray.zeros([batch, 1, length, 4])
            for layer in cache {
                _ = layer.update(keys: dummy, values: dummy)
            }
        }
        onChunk?(count)
        if chunkDelayMilliseconds > 0 {
            usleep(UInt32(chunkDelayMilliseconds * 1000))
        }
        return MLXArray.zeros([batch, length, vocabularySize])
    }

    /// Creates one trimmable KV cache layer.
    func newCache(parameters: GenerateParameters?) -> [any KVCache] {
        [KVCacheSimple()]
    }

    /// Returns no LoRA layers.
    var loraLayers: [Module] { [] }

    /// Returns no trainable weights.
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights
    }
}

/// Minimal `UserInputProcessor` for constructing a `ModelContext` around `ChunkCountingLanguageModel`.
private struct DummyProcessor: UserInputProcessor {
    /// Returns a one-token dummy input; tests pass rendered prompts directly to `Engine.generate`.
    func prepare(input: UserInput) async throws -> LMInput {
        LMInput(tokens: MLXArray([Int32(0)]))
    }
}

/// Fake transport that accepts the first `acceptLimit` writes and hangs on the next write until `close()` is called.
private final class HangingResponseTransport: ResponseTransport, @unchecked Sendable {
    private struct State {
        var writes = 0
        var closed = false
        var waiting: CheckedContinuation<Void, Error>?
    }

    private let acceptLimit: Int
    private let state = NIOLockedValueBox(State())

    /// Creates a transport that succeeds on `acceptLimit` writes and stalls on write `acceptLimit + 1`.
    init(acceptLimit: Int) {
        self.acceptLimit = acceptLimit
    }

    /// Whether `close()` has been called on this transport.
    var isClosed: Bool { state.withLockedValue { $0.closed } }
    /// How many writes succeeded before hanging or closing.
    var completedWrites: Int { state.withLockedValue { $0.writes } }

    /// Writes `part`, suspending indefinitely once `acceptLimit` writes have succeeded until `close()` fails it.
    func write(_ part: HTTPServerResponsePart) async throws {
        let shouldHang: Bool = try state.withLockedValue { current in
            if current.closed { throw CancellationError() }
            if current.writes < acceptLimit {
                current.writes += 1
                return false
            }
            return true
        }
        guard shouldHang else { return }
        try await withCheckedThrowingContinuation { continuation in
            let alreadyClosed = state.withLockedValue { current -> Bool in
                if current.closed { return true }
                current.waiting = continuation
                return false
            }
            if alreadyClosed {
                continuation.resume(throwing: CancellationError())
            }
        }
    }

    /// Closes the transport and fails any stalled write continuation immediately.
    func close() {
        let waiting = state.withLockedValue { current -> CheckedContinuation<Void, Error>? in
            current.closed = true
            let pending = current.waiting
            current.waiting = nil
            return pending
        }
        waiting?.resume(throwing: CancellationError())
    }
}

/// Recording transport that captures all written HTTP body chunks.
private final class RecordingResponseTransport: ResponseTransport, @unchecked Sendable {
    private let chunks = NIOLockedValueBox<[String]>([])

    /// All UTF-8 body text written so far.
    var bodyText: String { chunks.withLockedValue { $0.joined() } }

    /// Records body chunks and ignores heads/ends.
    func write(_ part: HTTPServerResponsePart) async throws {
        if case .body(.byteBuffer(let buffer)) = part {
            chunks.withLockedValue { $0.append(String(buffer: buffer)) }
        }
    }

    /// No-op for the in-memory recording transport.
    func close() {}
}

/// Tests for per-chunk prefill cancellation, write timeouts, unified deadline-bounded stops,
/// `unload --timeout`, `ExitTimeOut = 120`, and forced exit status codes.
@Suite(.serialized) struct StoppingTests {
    /// Builds a real `Engine` around `ChunkCountingLanguageModel` with a small prefill chunk size.
    static func makeChunkedEngine(
        prefillStepSize: Int = 4, snapshotInterval: Int = 1000, disk: sending DiskCache? = nil,
        diskCacheFingerprint: String? = "chunked-engine", onChunk: (@Sendable (Int) -> Void)? = nil
    ) throws -> (Engine, ChunkCountingLanguageModel, URL) {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-chunk-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let template = "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}"
        try Data(template.utf8).write(to: directory.appendingPathComponent("chat_template.jinja"))
        let tokenizer = CharacterTokenizer()
        let model = ChunkCountingLanguageModel(chunkDelayMilliseconds: 35, onChunk: onChunk)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: DummyProcessor(),
            tokenizer: tokenizer)
        let container = ModelContainer(context: context)
        let renderer = try PromptRenderer(modelDirectory: directory, tokenizer: tokenizer)
        let engine = Engine(
            container: container, renderer: renderer, sampling: SamplingDefaults(modelDirectory: directory),
            prefillStepSize: prefillStepSize, cacheBudget: 16 * 1024 * 1024, snapshotInterval: snapshotInterval,
            disk: disk, diskCacheFingerprint: diskCacheFingerprint, keepWarm: .zero)
        return (engine, model, directory)
    }

    /// Builds a temporary model directory and server configuration for fake-engine tests.
    private static func makeServerConfig(root: URL) throws -> Configuration {
        let folder = root.appendingPathComponent("models/Alpha")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "model.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent(file))
        }
        var configuration = Configuration()
        configuration.modelsDirectory = root.appendingPathComponent("models").path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.socket = "/tmp/oiu-stop-\(UUID().uuidString.prefix(8)).sock"
        configuration.queueSize = 4
        return configuration
    }

    /// Builds a `DiskCache` whose array writes sleep `delayMilliseconds` to simulate a slow SSD.
    private static func makeSlowDiskCache(directory: URL, delayMilliseconds: UInt64) throws -> DiskCache {
        try DiskCache(
            cacheDirectory: directory.path, fingerprint: "slowssd", limit: 1 << 30,
            saveArrays: { arrays, metadata, url in
                usleep(UInt32(delayMilliseconds * 1000))
                try DiskCache.save(arrays: arrays, metadata: metadata, to: url)
            })
    }

    /// Builds an entry with one attention layer and one non-trimmable recurrent layer so snapshots write point files.
    private static func makeRecurrentEntry(tokens: [Int], snapshots: [Int], lastUse: Int) -> PromptCache.Entry {
        let attention = KVCacheSimple()
        let recurrent = ArraysCache(size: 1)
        let entry = PromptCache.Entry(layers: [attention, recurrent])
        entry.lastUse = lastUse
        var filled = 0
        for length in snapshots {
            let step = length - filled
            let kv = MLXArray.zeros([1, 2, step, 8])
            _ = attention.update(keys: kv, values: kv)
            recurrent[0] = MLXArray.full([1, 4], values: MLXArray(Float(length)))
            entry.tokens = Array(tokens[..<length])
            entry.takeSnapshot()
            filled = length
        }
        if filled < tokens.count {
            let kv = MLXArray.zeros([1, 2, tokens.count - filled, 8])
            _ = attention.update(keys: kv, values: kv)
            entry.tokens = tokens
        }
        return entry
    }

    /// Cancelling the task during a long prefill segment stops within about one prefill chunk.
    @Test func prefillCancelsWithinOneChunk() async throws {
        let firstChunkRan = Gate()
        let (engine, model, directory) = try Self.makeChunkedEngine(prefillStepSize: 4, snapshotInterval: 1000) {
            chunk in
            if chunk == 1 { firstChunkRan.open() }
        }
        defer { try? FileManager.default.removeItem(at: directory) }

        let prompt = RenderedPrompt(tokens: Array(0..<40), primedReasoning: false, snapshotPoints: [36])
        let request = try ChatRequest.parse(
            Data(#"{"model":"test","messages":[{"role":"user","content":"hi"}],"temperature":0}"#.utf8))
        let task = Task {
            try await engine.generate(prompt: prompt, request: request, maxTokens: 4) { _ in }
        }
        try await firstChunkRan.wait()
        task.cancel()
        do {
            _ = try await task.value
            Issue.record("expected CancellationError from cancelled prefill")
        } catch is CancellationError {
            // Expected.
        }
        let processed = model.chunksProcessed.withLockedValue { $0 }
        // 36 tokens at stepSize 4 is 9 chunks; cancelling after chunk 1 must stop far short of the segment end.
        #expect(processed <= 3)
    }

    /// `Engine.requestStop` interrupts a long prefill segment at the next chunk and returns the stop error.
    @Test func prefillStopsPerChunkOnRequestStop() async throws {
        let firstChunkRan = Gate()
        let (engine, model, directory) = try Self.makeChunkedEngine(prefillStepSize: 4, snapshotInterval: 1000) {
            chunk in
            if chunk == 1 { firstChunkRan.open() }
        }
        defer { try? FileManager.default.removeItem(at: directory) }

        let prompt = RenderedPrompt(tokens: Array(0..<40), primedReasoning: false, snapshotPoints: [36])
        let request = try ChatRequest.parse(
            Data(#"{"model":"test","messages":[{"role":"user","content":"hi"}],"temperature":0}"#.utf8))
        let task = Task {
            try await engine.generate(prompt: prompt, request: request, maxTokens: 4) { _ in }
        }
        try await firstChunkRan.wait()
        engine.requestStop(reason: .shuttingDown)
        do {
            _ = try await task.value
            Issue.record("expected APIError.shuttingDown from stopped prefill")
        } catch let error as APIError {
            #expect(error == .shuttingDown)
        }
        let processed = model.chunksProcessed.withLockedValue { $0 }
        #expect(processed <= 3)
    }

    /// A stalled client writer closes after the write timeout, cancels generation, and lets the next request run.
    @Test func stalledClientClosesAndLetsNextRequestRun() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-stall-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let configuration = try Self.makeServerConfig(root: root)
        let engine = FakeHostedEngine(
            script: [.content("one"), .content("two"), .content("three"), .content("four")])
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            engineLoader: { _, _, _ in engine })
        let server = try Server(
            configuration: configuration, sockets: nil, readTimeout: .seconds(5),
            writeTimeout: .milliseconds(100), host: host)
        _ = try await host.loadHosted(for: server.catalog.models[0])

        let body = Data(#"{"model":"Alpha","stream":true,"messages":[{"role":"user","content":"hi"}]}"#.utf8)
        // Accept head + role delta + first content chunk (3 writes), then hang on the fourth write.
        let hangingTransport = HangingResponseTransport(acceptLimit: 3)
        let hangingWriter = ResponseWriter(transport: hangingTransport, writeTimeout: .milliseconds(100))
        let secondTransport = RecordingResponseTransport()
        let secondWriter = ResponseWriter(transport: secondTransport, writeTimeout: .seconds(5))

        let started: ContinuousClock.Instant = .now
        async let firstRequest: Void = server.generate(body: body, writer: hangingWriter, format: .openAIChat)
        // Let the first request claim the model before queuing the second.
        try await Task.sleep(for: .milliseconds(30))
        async let secondRequest: Void = server.generate(body: body, writer: secondWriter, format: .openAIChat)
        _ = await (firstRequest, secondRequest)

        let elapsed = started.duration(to: .now).secondsDouble
        #expect(hangingTransport.isClosed)
        #expect(hangingTransport.completedWrites == 3)
        // Without the write timeout, the first request would hang forever. The limit only has to be finite, and a busy Mac needs room.
        #expect(elapsed < 30)
        #expect(secondTransport.bodyText.contains("four"))
        #expect(secondTransport.bodyText.contains("[DONE]"))
        #expect(engine.started.withLockedValue { $0 } == 2)
    }

    /// Under a tight deadline on a slow SSD, `DiskCache` writes the newest point first and skips older points.
    @Test func diskCacheWritesNewestPointFirstUnderDeadline() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-slow-point-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        // Each file write takes 60 ms: 1 fixed block (60 ms) + newest point (60 ms) = 120 ms; older points are skipped.
        let disk = try Self.makeSlowDiskCache(directory: directory, delayMilliseconds: 60)
        let entry = Self.makeRecurrentEntry(tokens: Array(1...12), snapshots: [4, 8, 12], lastUse: 1)

        try disk.write(entry, deadline: ContinuousClock.now.advanced(by: .milliseconds(110)))
        let record = try #require(disk.records.values.first)
        // The newest point (12) is resumable on disk, while earlier intermediate points were skipped.
        #expect(record.resumableLengths.contains(12))
        #expect(!record.resumableLengths.contains(4))

        let name = try #require(disk.records.keys.first)
        let restored = try disk.load(
            name, length: 12, fresh: [KVCacheSimple(), ArraysCache(size: 1)], snapshotLayers: [1])
        #expect(restored.tokens == Array(1...12))
    }

    /// With a slow SSD, every stop path ends around its deadline and writes the newest entry first.
    @Test func stopPathsEndAtDeadlineAndKeepNewestEntry() async throws {
        for path in ["stop", "stopRunning", "pressure", "switch"] {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent(
                "oiu-stop-path-\(path)-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: root) }
            let configuration = try Self.makeServerConfig(root: root)
            let disk = try Self.makeSlowDiskCache(directory: root.appendingPathComponent("ssd"), delayMilliseconds: 90)
            let cache = PromptCache(budget: Int.max, disk: disk)
            // Three entries: oldest (1), middle (2), newest (3). Each single-snapshot recurrent entry takes ~180 ms.
            let oldest = Self.makeRecurrentEntry(tokens: [1, 2, 3, 4], snapshots: [4], lastUse: 1)
            let middle = Self.makeRecurrentEntry(tokens: [5, 6, 7, 8], snapshots: [4], lastUse: 2)
            let newest = Self.makeRecurrentEntry(tokens: [9, 10, 11, 12], snapshots: [4], lastUse: 3)
            for entry in [oldest, middle, newest] { cache.store(entry) }

            let engine = FakeHostedEngine(hasDiskCache: true, cache: cache)
            let host = ModelHost(
                readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
                switchWriteBudget: .milliseconds(150),
                engineLoader: { _, _, _ in engine })
            let server = try Server(
                configuration: configuration, sockets: nil, readTimeout: .seconds(5),
                stopWriteBudget: .milliseconds(150), pressureWriteBudget: .milliseconds(150), host: host)
            _ = try await host.loadHosted(for: server.catalog.models[0])

            let started: ContinuousClock.Instant = .now
            switch path {
            case "stop":
                let running = Task { try await server.run() }
                try await Task.sleep(for: .milliseconds(50))
                server.stop(by: ContinuousClock.now.advanced(by: .milliseconds(150)), stopRunning: false)
                try await running.value
            case "stopRunning":
                let running = Task { try await server.run() }
                try await Task.sleep(for: .milliseconds(50))
                server.stop(by: ContinuousClock.now.advanced(by: .milliseconds(150)), stopRunning: true)
                try await running.value
                #expect(engine.stopped.withLockedValue { $0 })
            case "pressure":
                // Simulate the critical-pressure stop path through `persist(until:)` with the pressure budget.
                await host.requestStop(reason: .memoryPressure)
                await host.persist(until: ContinuousClock.now.advanced(by: .milliseconds(150)))
            default:
                // Model switch persists the current model within `switchWriteBudget` before loading the next.
                var secondModel = server.catalog.models[0]
                secondModel.modelID = "Beta"
                secondModel.model = root.appendingPathComponent("Beta").path
                _ = try await host.loadHosted(for: secondModel)
            }
            let elapsed = started.duration(to: .now).secondsDouble
            // The number of written entries below proves that the deadline worked: all three would take ~540 ms, and the newest takes ~180 ms. The time only guards against a hang, because a busy Mac can pause any test.
            #expect(elapsed < 30, "path \(path) took \(elapsed)s")
            #expect(
                disk.records.values.contains { $0.tokens == newest.tokens },
                "path \(path) missed newest entry")
            #expect(disk.records.count < 3, "path \(path) did not stop at deadline")
        }
    }

    /// `LaunchAgent.propertyList` sets `ExitTimeOut` to 120 seconds.
    @Test func launchAgentSetsExitTimeout120() throws {
        var configuration = Configuration()
        configuration.model = "/tmp/model"
        configuration.socket = "/tmp/oiu.sock"
        let plist = try LaunchAgent.propertyList(
            configuration: configuration, program: "/tmp/oiu", arguments: [])
        #expect(plist["ExitTimeOut"] as? Int == 120)
    }

    /// `oiu unload --timeout` parses valid values, waits for SIGTERM, and escalates to SIGUSR1 on timeout.
    @Test func unloadTimeoutAndSignalEscalation() throws {
        #expect(try Commands.parseUnloadTimeout([]) == Commands.defaultUnloadTimeout)
        #expect(try Commands.parseUnloadTimeout(["--timeout", "0"]) == 0)
        #expect(try Commands.parseUnloadTimeout(["--timeout", "15"]) == 15)
        #expect(throws: ConfigurationError.self) { _ = try Commands.parseUnloadTimeout(["--timeout", "-1"]) }
        #expect(throws: ConfigurationError.self) { _ = try Commands.parseUnloadTimeout(["--timeout"]) }
        #expect(throws: ConfigurationError.self) { _ = try Commands.parseUnloadTimeout(["--unknown"]) }

        #expect(
            try Commands.parseUnloadOptions(["--weights-only"])
                == Commands.UnloadOptions(
                    timeoutSeconds: Commands.defaultUnloadTimeout, weightsOnly: true, ifIdle: false))
        #expect(
            try Commands.parseUnloadOptions(["--weights-only", "--if-idle"])
                == Commands.UnloadOptions(
                    timeoutSeconds: Commands.defaultUnloadTimeout, weightsOnly: true, ifIdle: true))
        #expect(throws: ConfigurationError.self) { _ = try Commands.parseUnloadOptions(["--if-idle"]) }
        #expect(throws: ConfigurationError.self) {
            _ = try Commands.parseUnloadOptions(["--weights-only", "--timeout", "5"])
        }

        // `--weights-only` skips the Unix socket when the LaunchAgent is asleep so it never wakes launchd.
        var socketCalled = false
        var asleepConfig = Configuration()
        asleepConfig.cacheDirectory =
            FileManager.default.temporaryDirectory.appendingPathComponent("oiu-asleep-\(UUID().uuidString)").path
        let asleepResult = try Commands.unloadWeights(
            configuration: asleepConfig,
            ifIdle: false,
            hasExplicitConfig: false,
            propertyListExists: { true },
            servicePID: { nil },
            postUnixSocket: { _, _, _, _ in
                socketCalled = true
                return (200, Data("{}".utf8))
            })
        #expect(!socketCalled)
        #expect(asleepResult["status"] as? String == "not loaded")

        // Clean exit before timeout sends only SIGTERM.
        var signals: [String] = []
        var aliveChecks = 0
        let clean = try Commands.unload(
            timeoutSeconds: 5, cutShortGraceSeconds: 2,
            propertyListExists: { true },
            servicePID: { 4242 },
            runLaunchctl: { args in
                if args.count == 3, args[0] == "kill" { signals.append(args[1]) }
                return ""
            },
            isProcessAlive: { _ in
                aliveChecks += 1
                return aliveChecks < 2
            },
            sleepMilliseconds: { _ in })
        #expect(signals == ["SIGTERM"])
        #expect(clean["unloaded"] as? Bool == true)
        #expect(clean["timed_out"] == nil)

        // Timeout 0 immediately sends SIGUSR1 so the daemon cuts the request short and writes caches.
        var immediateSignals: [String] = []
        var immediateAlive = true
        let immediate = try Commands.unload(
            timeoutSeconds: 0, cutShortGraceSeconds: 2,
            propertyListExists: { true },
            servicePID: { 4242 },
            runLaunchctl: { args in
                if args.count == 3, args[0] == "kill" {
                    immediateSignals.append(args[1])
                    if args[1] == "SIGUSR1" { immediateAlive = false }
                }
                return ""
            },
            isProcessAlive: { _ in immediateAlive },
            sleepMilliseconds: { _ in })
        #expect(immediateSignals == ["SIGUSR1"])
        #expect(immediate["unloaded"] as? Bool == true)
        #expect(immediate["timed_out"] as? Bool == true)
    }

    /// `LaunchAgent.install` unloads a running daemon before `bootout` so answers and caches are not cut off.
    @Test func installUnloadsRunningDaemonBeforeBootout() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-install-unload-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let modelDir = directory.appending(path: "model")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDir.appending(path: "config.json"))
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDir.appending(path: "tokenizer.json"))
        try Data().write(to: modelDir.appending(path: "weights.safetensors"))

        let source = directory.appending(path: "oiu-bin")
        try Data("binary".utf8).write(to: source)
        let programDir = directory.appending(path: "bin")
        let plistURL = directory.appending(path: "local.oiu.plist")
        let logURL = directory.appending(path: "oiu.log")

        var calls: [[String]] = []
        var alive = true
        var printCount = 0
        let environment = LaunchAgent.Environment(
            propertyListFile: plistURL,
            programDirectory: programDir,
            logFile: logURL,
            sourceExecutable: source,
            domain: "gui/501",
            runLaunchctl: { args in
                calls.append(args)
                if args.first == "print" {
                    printCount += 1
                    if printCount == 1 { return "state = running\npid = 9876\n" }
                    throw ConfigurationError(message: "unloaded")
                }
                if args == ["kill", "SIGTERM", "gui/501/\(LaunchAgent.label)"] {
                    alive = false
                }
                return ""
            },
            waitForSocket: { _ in true },
            isProcessAlive: { _ in alive },
            sleepMilliseconds: { _ in })

        try LaunchAgent.install(
            arguments: [
                "--config", directory.appendingPathComponent("config.toml").path,
                "--model", modelDir.path,
                "--socket", directory.appending(path: "oiu.sock").path,
                "--cache-directory", directory.appending(path: "cache").path,
            ],
            environment: environment)

        let killIndex = try #require(calls.firstIndex(of: ["kill", "SIGTERM", "gui/501/\(LaunchAgent.label)"]))
        let bootoutIndex = try #require(calls.firstIndex(of: ["bootout", "gui/501/\(LaunchAgent.label)"]))
        #expect(killIndex < bootoutIndex)
    }

    /// Forced exit codes follow the Unix `128 + signal` convention: 130 for SIGINT and 143 for SIGTERM.
    @Test func forcedExitCodesFollowSignalConvention() {
        #expect(Commands.forcedExitCode(for: SIGINT) == 130)
        #expect(Commands.forcedExitCode(for: SIGTERM) == 143)
    }

    /// A critical memory-pressure stop during streaming ends with a `memory_pressure` error event
    /// across all three APIs (instead of `length` / `max_tokens` / `incomplete`), while `SIGUSR1`
    /// still ends the partial answer with `finish_reason` `length`.
    @Test func criticalMemoryPressureEndsStreamWithErrorEventAcrossAllThreeAPIs() async throws {
        // Anthropic error envelope carries `code: "memory_pressure"` alongside `type: "overloaded_error"`.
        let anthropicError = APIError.memoryPressure.json(for: .anthropicMessages)
        #expect(anthropicError["error"]?["type"]?.string == "overloaded_error")
        #expect(anthropicError["error"]?["code"]?.string == "memory_pressure")

        let cases: [(format: APIFormat, body: String, expectedFragment: String, forbiddenFragment: String)] = [
            (
                .openAIChat,
                #"{"model":"Alpha","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
                #""code":"memory_pressure""#,
                #""finish_reason":"length""#
            ),
            (
                .openAIResponses,
                #"{"model":"Alpha","stream":true,"input":"hi"}"#,
                #"event: response.failed"#,
                #"event: response.incomplete"#
            ),
            (
                .anthropicMessages,
                #"{"model":"Alpha","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
                #"event: error"#,
                #""stop_reason":"max_tokens""#
            ),
        ]

        for testCase in cases {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent(
                "oiu-mp-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: root) }
            let configuration = try Self.makeServerConfig(root: root)
            let postFirstGate = Gate()
            let engine = FakeHostedEngine(
                script: [.content("partial "), .content("tail")],
                postFirstEventGate: postFirstGate)
            let host = ModelHost(
                readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
                engineLoader: { _, _, _ in engine })
            let server = try Server(
                configuration: configuration, sockets: nil, readTimeout: .seconds(5), host: host)
            _ = try await host.loadHosted(for: server.catalog.models[0])

            let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
            let writer = ResponseWriter(outbound: outbound)
            let generateTask = Task {
                await server.generate(body: Data(testCase.body.utf8), writer: writer, format: testCase.format)
            }
            // Wait until the first token has been emitted, then trigger critical memory pressure.
            while engine.emittedEvents.withLockedValue({ $0 }) == 0 {
                try await Task.sleep(for: .milliseconds(5))
            }
            await host.requestStop(reason: .memoryPressure)
            postFirstGate.open()
            await generateTask.value

            var chunks: [String] = []
            for await part in sink {
                if case .end = part { break }
                if case .body(.byteBuffer(let buffer)) = part { chunks.append(String(buffer: buffer)) }
            }
            let output = chunks.joined()
            #expect(output.contains("partial "), "missing partial text for \(testCase.format)")
            #expect(output.contains(testCase.expectedFragment), "missing error event for \(testCase.format): \(output)")
            #expect(
                output.contains("memory_pressure"), "missing memory_pressure code for \(testCase.format): \(output)")
            #expect(!output.contains(testCase.forbiddenFragment), "unexpected length finish for \(testCase.format)")
        }

        // A timed-out `oiu unload` (`EngineStopReason.shuttingDown`) still ends with `finish_reason: "length"`.
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-shut-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let configuration = try Self.makeServerConfig(root: root)
        let postFirstGate = Gate()
        let engine = FakeHostedEngine(
            script: [.content("partial "), .content("tail")],
            postFirstEventGate: postFirstGate)
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            engineLoader: { _, _, _ in engine })
        let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(5), host: host)
        _ = try await host.loadHosted(for: server.catalog.models[0])

        let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let writer = ResponseWriter(outbound: outbound)
        let generateTask = Task {
            await server.generate(
                body: Data(#"{"model":"Alpha","stream":true,"messages":[{"role":"user","content":"hi"}]}"#.utf8),
                writer: writer, format: .openAIChat)
        }
        while engine.emittedEvents.withLockedValue({ $0 }) == 0 {
            try await Task.sleep(for: .milliseconds(5))
        }
        await host.requestStop(reason: .shuttingDown)
        postFirstGate.open()
        await generateTask.value

        var chunks: [String] = []
        for await part in sink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part { chunks.append(String(buffer: buffer)) }
        }
        let output = chunks.joined()
        #expect(output.contains(#""finish_reason":"length""#))
    }
}
