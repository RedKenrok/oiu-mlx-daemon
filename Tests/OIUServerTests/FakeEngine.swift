import Foundation
import MLXLMCommon
import NIOConcurrencyHelpers

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// A gate a fake generation waits at until the test opens it. The wait ends early when the task
/// is cancelled, as a real generation stops at the next token when its client leaves.
final class Gate: Sendable {
    private let opened = NIOLockedValueBox(false)

    /// Lets every waiting and later generation through.
    func open() {
        opened.withLockedValue { $0 = true }
    }

    /// Whether the gate is open.
    var isOpen: Bool { opened.withLockedValue { $0 } }

    /// Waits until the gate opens or the task is cancelled.
    func wait() async throws {
        while !opened.withLockedValue({ $0 }) {
            try await Task.sleep(for: .milliseconds(10))
        }
    }
}

/// Encodes each character as its own token, so prompts of different text get different tokens.
final class CharacterTokenizer: MLXLMCommon.Tokenizer, PromptTokenizer, @unchecked Sendable {
    /// One token per Unicode scalar, below 1,000.
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.unicodeScalars.map { Int($0.value % 1000) }
    }

    /// Decodes tokens back into the scalars they stand for.
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(String.UnicodeScalarView(tokenIds.compactMap { Unicode.Scalar(UInt32($0)) }))
    }

    /// No special tokens.
    func convertTokenToId(_ token: String) -> Int? { nil }

    /// No special tokens.
    func convertIdToToken(_ id: Int) -> String? { nil }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    /// Unused: the renderer applies the template itself.
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// A hosted engine without a model. It records what ModelHost asks of it, answers each request
/// with scripted events, and can hold a generation at a gate.
final class FakeHostedEngine: HostedEngine, @unchecked Sendable {
    let backedTableBytes: Int
    let hasDiskCache: Bool
    let renderer: PromptRenderer
    let stopped = NIOLockedValueBox(false)
    let stopReason = NIOLockedValueBox<EngineStopReason?>(nil)
    let pendingWritesStopped = NIOLockedValueBox(false)
    let persistCount = NIOLockedValueBox(0)
    let lastPersistDeadline = NIOLockedValueBox<ContinuousClock.Instant?>(nil)
    let pendingWriteFinished = NIOLockedValueBox(false)
    let pendingWriteDelayNanoseconds: UInt64
    /// Optional PromptCache to persist on `persist(until:)`, used to test deadline-bounded SSD writes.
    let cache: PromptCache?
    /// The facts the memory check before admission reads.
    let facts = NIOLockedValueBox(MemoryFacts())
    /// The events of every answer.
    let script: [EngineEvent]
    /// Where each generation waits before it answers, when set.
    let gate: Gate?
    /// Optional gate waited on right after emitting the first scripted event, used to inject mid-generation stops.
    let postFirstEventGate: Gate?
    /// Where each shed waits, when set.
    let shedGate: Gate?
    /// Where each persist waits, when set.
    let persistGate: Gate?
    /// Where each change of the cache sizes waits, when set.
    let sizeChangeGate: Gate?
    /// Opens when a change of the cache sizes starts.
    let sizeChangeStarted = Gate()
    /// The bytes that each persist writes, and that `takeDiskIOStats` then reports once.
    let persistedBytes: Int
    /// The bytes that `takeDiskIOStats` has not reported yet.
    private let uncountedDiskIO = NIOLockedValueBox(DiskIOStats())
    /// Simulated reused prompt tokens returned by `memoryPlan` and `generate`.
    let simulatedReusedTokens: Int
    /// Simulated terminal finish reason returned by `generate` when no stop sequence or stop flag triggers.
    let simulatedFinish: GenerationSummary.Finish
    /// Last `ChatRequest` and `maxTokens` passed into `generate`, for asserting API field propagation.
    let lastRequest = NIOLockedValueBox<ChatRequest?>(nil)
    let lastMaxTokens = NIOLockedValueBox<Int?>(nil)
    /// How many generations have started.
    let started = NIOLockedValueBox(0)
    /// How many events have been emitted across all generations.
    let emittedEvents = NIOLockedValueBox(0)
    /// Whether a generation holds the model, as a real engine holds its model lock.
    private let busy = NIOLockedValueBox(false)
    /// Whether a fake generation is currently executing inside `generate`.
    var isBusy: Bool { busy.withLockedValue { $0 } }

    /// Creates a fake engine with configurable backed table size, disk write latency and answers.
    init(
        backedTableBytes: Int = 0, hasDiskCache: Bool = false, pendingWriteDelayNanoseconds: UInt64 = 0,
        cache: PromptCache? = nil, script: [EngineEvent] = [.content("Hello.")], gate: Gate? = nil,
        postFirstEventGate: Gate? = nil, shedGate: Gate? = nil, persistGate: Gate? = nil,
        sizeChangeGate: Gate? = nil, persistedBytes: Int = 0, simulatedReusedTokens: Int = 0,
        simulatedFinish: GenerationSummary.Finish = .stop
    ) {
        self.backedTableBytes = backedTableBytes
        self.hasDiskCache = hasDiskCache
        self.pendingWriteDelayNanoseconds = pendingWriteDelayNanoseconds
        self.cache = cache
        self.script = script
        self.gate = gate
        self.postFirstEventGate = postFirstEventGate
        self.shedGate = shedGate
        self.persistGate = persistGate
        self.sizeChangeGate = sizeChangeGate
        self.persistedBytes = persistedBytes
        self.simulatedReusedTokens = simulatedReusedTokens
        self.simulatedFinish = simulatedFinish
        renderer = FakeHostedEngine.renderer
    }

    /// One renderer for every fake engine, from a folder with a minimal chat template.
    private static let renderer: PromptRenderer = {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-fake-model-\(UUID().uuidString)")
        try! FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let template = "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}"
        try! Data(template.utf8).write(to: folder.appendingPathComponent("chat_template.jinja"))
        return try! PromptRenderer(modelDirectory: folder, tokenizer: CharacterTokenizer())
    }()

    var currentMemoryFacts: MemoryFacts { facts.withLockedValue { $0 } }

    /// A plan that reuses nothing and needs the facts' bytes for every token. Like the real
    /// engine's, it waits until no generation holds the model.
    func memoryPlan(for prompt: RenderedPrompt, key: String?) async -> PromptCache.Plan {
        while busy.withLockedValue({ $0 }) {
            try? await Task.sleep(for: .milliseconds(10))
        }
        let reused = min(simulatedReusedTokens, max(0, prompt.tokens.count - 1))
        return PromptCache.Plan(
            decision: reused > 0 ? .hit : .miss, reusedTokens: reused, newTokens: prompt.tokens.count - reused,
            extraBytes: 0, bytesPerToken: currentMemoryFacts.bytesPerToken)
    }

    /// Waits at the gate, then sends the scripted events, applying `request.stopSequences`.
    func generate(
        prompt: RenderedPrompt, request: ChatRequest, maxTokens: Int,
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async throws -> GenerationSummary {
        started.withLockedValue { $0 += 1 }
        lastRequest.withLockedValue { $0 = request }
        lastMaxTokens.withLockedValue { $0 = maxTokens }
        busy.withLockedValue { $0 = true }
        defer { busy.withLockedValue { $0 = false } }
        try await gate?.wait()
        let reused = min(simulatedReusedTokens, max(0, prompt.tokens.count - 1))
        let decision: CacheDecision = reused > 0 ? .hit : .miss
        var stopFilter = StopSequenceFilter(sequences: request.stopSequences)
        var generated = 0
        for (index, event) in script.enumerated() {
            try Task.checkCancellation()
            if stopped.withLockedValue({ $0 }) {
                if stopReason.withLockedValue({ $0 }) == .memoryPressure {
                    throw APIError.memoryPressure
                }
                return GenerationSummary(
                    promptTokens: prompt.tokens.count, generatedTokens: generated, finish: .length,
                    reusedTokens: reused, cacheDecision: decision)
            }
            if stopFilter.isActive {
                switch event {
                case .content(let piece), .contentWithLogprobs(let piece, _):
                    let (safe, matched) = stopFilter.append(piece)
                    if !safe.isEmpty {
                        await onEvent(.content(safe))
                        emittedEvents.withLockedValue { $0 += 1 }
                    }
                    generated += 1
                    if let matched {
                        return GenerationSummary(
                            promptTokens: prompt.tokens.count, generatedTokens: generated, finish: .stop,
                            matchedStopSequence: matched, reusedTokens: reused, cacheDecision: decision)
                    }
                case .toolCall, .toolCallStart, .toolCallArgumentsDelta, .toolCallFinish:
                    let trailing = stopFilter.flush()
                    if !trailing.isEmpty {
                        await onEvent(.content(trailing))
                        emittedEvents.withLockedValue { $0 += 1 }
                    }
                    await onEvent(event)
                    generated += 1
                    emittedEvents.withLockedValue { $0 += 1 }
                case .reasoning:
                    await onEvent(event)
                    generated += 1
                    emittedEvents.withLockedValue { $0 += 1 }
                }
            } else {
                await onEvent(event)
                generated += 1
                emittedEvents.withLockedValue { $0 += 1 }
            }
            if index == 0, let postFirstEventGate {
                try await postFirstEventGate.wait()
            }
        }
        let trailing = stopFilter.flush()
        if !trailing.isEmpty {
            await onEvent(.content(trailing))
            emittedEvents.withLockedValue { $0 += 1 }
        }
        if stopped.withLockedValue({ $0 }) {
            if stopReason.withLockedValue({ $0 }) == .memoryPressure {
                throw APIError.memoryPressure
            }
            return GenerationSummary(
                promptTokens: prompt.tokens.count, generatedTokens: generated, finish: .length,
                reusedTokens: reused, cacheDecision: decision)
        }
        return GenerationSummary(
            promptTokens: prompt.tokens.count, generatedTokens: generated, finish: simulatedFinish,
            reusedTokens: reused, cacheDecision: decision)
    }

    /// Marks this fake engine as stopped.
    func requestStop(reason: EngineStopReason = .memoryPressure) {
        stopped.withLockedValue { $0 = true }
        stopReason.withLockedValue { $0 = $0 ?? reason }
        pendingWritesStopped.withLockedValue { $0 = true }
    }

    /// Marks background cold writes as stopped.
    func stopPendingWrites() {
        pendingWritesStopped.withLockedValue { $0 = true }
    }

    /// Does nothing, because the fake engine has no ticks.
    func beginUnload() {}

    /// Waits at the gate and changes nothing, as a real engine that is being unloaded does.
    func applyCacheSizes(of configuration: Configuration) async -> AppliedCacheSizes? {
        sizeChangeStarted.open()
        try? await sizeChangeGate?.wait()
        return nil
    }

    /// Reports the bytes of `persist` once.
    func takeDiskIOStats() async -> DiskIOStats {
        uncountedDiskIO.withLockedValue { stats in
            defer { stats = DiskIOStats() }
            return stats
        }
    }

    /// Records a persist call and writes `cache` until `deadline` when configured.
    func persist(until deadline: ContinuousClock.Instant? = nil) async {
        persistCount.withLockedValue { $0 += 1 }
        lastPersistDeadline.withLockedValue { $0 = deadline }
        try? await persistGate?.wait()
        uncountedDiskIO.withLockedValue { $0.segmentBytesWritten += persistedBytes }
        if let cache {
            _ = cache.writeAll(until: deadline)
        }
    }

    /// How many sheds have been asked for, counted before each waits for the model.
    let shedCalls = NIOLockedValueBox(0)

    /// Frees nothing. Like the real engine's, it waits until no generation holds the model.
    func shed(includingLatest: Bool, reason: String?) async -> Int {
        shedCalls.withLockedValue { $0 += 1 }
        while busy.withLockedValue({ $0 }), !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(10))
        }
        try? await shedGate?.wait()
        return 0
    }

    /// How often memory of the experts had to come free.
    let expertShrinks = NIOLockedValueBox(0)

    /// How often the running request was asked to free memory.
    let reliefRequests = NIOLockedValueBox(0)

    /// Only counts the call.
    func requestRelief() {
        reliefRequests.withLockedValue { $0 += 1 }
    }

    /// Only counts the call.
    func shrinkExperts() async {
        expertShrinks.withLockedValue { $0 += 1 }
    }

    /// Simulates a slow SSD write of evicted cache entries.
    func writePendingToDisk() async {
        if pendingWriteDelayNanoseconds > 0 {
            try? await Task.sleep(nanoseconds: pendingWriteDelayNanoseconds)
        }
        pendingWriteFinished.withLockedValue { $0 = true }
    }
}
