import Foundation
import MLX
import MLXLMCommon
import OIUConfig
import OIUPrompt
import OIUProtocol

/// Single process-wide serial dispatch queue used as the custom Swift concurrency executor for
/// `EngineActor` and `MLXProcessSettings` so all MLX operations and process-wide MLX limits
/// share one serialized isolation domain.
enum MLXSerialExecutor {
    /// Serial queue backing the engine actor's custom executor.
    static let queue = DispatchSerialQueue(label: "oiu.engine.mlx")
}

/// Sole owner of process-wide MLX memory settings (`Memory.memoryLimit`, `Memory.cacheLimit`,
/// and `WiredMemoryTicket`). Running on `MLXSerialExecutor.queue` ensures model loads, switches,
/// and unloads set and restore every process-wide MLX setting in one place without races.
public actor MLXProcessSettings {
    /// Shared process-wide settings owner used by the live daemon and `Engine.load`.
    public static let shared = MLXProcessSettings()

    public nonisolated var unownedExecutor: UnownedSerialExecutor {
        MLXSerialExecutor.queue.asUnownedSerialExecutor()
    }

    /// MLX's initial memory limit read once at startup so model switches never compound raises.
    let baselineMemoryLimit: Int
    /// MLX's initial buffer pool limit read once at startup so model switches start clean.
    let defaultBufferCacheLimit: Int
    private var wiredTicket: WiredMemoryTicket?
    private let writeMemoryLimit: @Sendable (Int) -> Void
    private let writeBufferCacheLimit: @Sendable (Int) -> Void
    private let clearCacheAction: @Sendable () -> Void
    private let startWiredAction: (@Sendable (Int) async -> Int)?
    private let releaseWiredAction: (@Sendable () async -> Void)?

    /// Creates a process-wide MLX settings controller, allowing tests to inject fake hooks.
    init(
        readMemoryLimit: @Sendable () -> Int = { Memory.memoryLimit },
        readBufferCacheLimit: @Sendable () -> Int = { Memory.cacheLimit },
        writeMemoryLimit: @escaping @Sendable (Int) -> Void = { Memory.memoryLimit = $0 },
        writeBufferCacheLimit: @escaping @Sendable (Int) -> Void = { Memory.cacheLimit = $0 },
        clearCache: @escaping @Sendable () -> Void = { Memory.clearCache() },
        startWired: (@Sendable (Int) async -> Int)? = nil,
        releaseWired: (@Sendable () async -> Void)? = nil
    ) {
        self.baselineMemoryLimit = readMemoryLimit()
        self.defaultBufferCacheLimit = readBufferCacheLimit()
        self.writeMemoryLimit = writeMemoryLimit
        self.writeBufferCacheLimit = writeBufferCacheLimit
        self.clearCacheAction = clearCache
        self.startWiredAction = startWired
        self.releaseWiredAction = releaseWired
    }

    /// Starts or releases the process's wired memory ticket according to `enabled`.
    func applyWiring(enabled: Bool, workingSetBytes: Int? = GPU.maxRecommendedWorkingSetBytes()) async {
        if enabled {
            guard let workingSetBytes else { return }
            if let startWiredAction {
                let limit = await startWiredAction(workingSetBytes)
                log(String(format: "wired memory limit %.1f GB", Double(limit) / 1e9))
                return
            }
            let ticket: WiredMemoryTicket
            if let existing = wiredTicket {
                ticket = existing
            } else {
                ticket = WiredMemoryTicket(size: 0, policy: WiredFixedPolicy(limit: workingSetBytes))
                wiredTicket = ticket
            }
            let limit = await ticket.start()
            log(String(format: "wired memory limit %.1f GB", Double(limit) / 1e9))
        } else {
            await releaseWiredBuffers()
        }
    }

    /// Releases any active wired memory ticket so macOS can reclaim or unwire memory.
    func releaseWiredBuffers() async {
        if let releaseWiredAction {
            await releaseWiredAction()
        } else if let ticket = wiredTicket {
            wiredTicket = nil
            _ = await ticket.end()
        }
        log("wired memory limit off")
    }

    /// Raises `Memory.memoryLimit` above `baselineMemoryLimit` by `backedTableBytes` when file-backed
    /// lookup tables are in use.
    func applyBackedTablesLimit(backedTableBytes: Int) {
        let target = baselineMemoryLimit + max(0, backedTableBytes)
        writeMemoryLimit(target)
        if backedTableBytes > 0 {
            log(
                String(
                    format: "MLX memory limit %.1f GB, including %.1f GB of tables in the checkpoint file",
                    Double(target) / 1e9, Double(backedTableBytes) / 1e9))
        }
    }

    /// Sets `Memory.cacheLimit` to the governor's computed buffer-pool cap.
    func applyBufferCacheLimit(_ limit: Int) {
        writeBufferCacheLimit(limit)
    }

    /// Restores `Memory.memoryLimit` and `Memory.cacheLimit` to their startup defaults and frees
    /// MLX's pooled buffers before a model switch or after a failed load.
    func resetForModelSwitch() {
        writeMemoryLimit(baselineMemoryLimit)
        writeBufferCacheLimit(defaultBufferCacheLimit)
        clearCacheAction()
    }

    /// Restores startup limits, frees MLX's buffer pool, and releases the wired ticket on unload.
    func releaseAllForUnload() async {
        resetForModelSwitch()
        await releaseWiredBuffers()
    }

    /// Frees MLX's pooled buffers immediately.
    func clearBufferCache() {
        clearCacheAction()
    }
}

/// Lock-free snapshot of the memory governor's measurements and prompt cache state.
/// Copied out of `EngineActor` after each request and shed so pre-admission refusal never waits
/// for the running request.
public struct MemoryFacts: Sendable {
    /// Combined bytes per growing token (target plus drafter), or nil before the first request.
    public var bytesPerToken: Int?
    /// Bytes per growing token in the target model's attention layers, or nil before the first request.
    public var targetBytesPerToken: Int?
    /// Bytes per growing token in the MTP drafter's layers, or nil when no drafter has run.
    public var drafterBytesPerToken: Int?
    /// Size of one snapshot of the non-trimmable layers, retained after entries leave memory.
    public var snapshotBytes: Int
    /// The tokens of the most recent entry, which a new prompt most likely continues.
    public var latestTokens: [Int]
    /// The bytes all entries in memory hold, which moving them to the SSD or dropping them frees.
    public var cachedBytes: Int

    /// Creates a `MemoryFacts` snapshot, defaulting split measurements for tests.
    public init(
        bytesPerToken: Int? = nil, targetBytesPerToken: Int? = nil, drafterBytesPerToken: Int? = nil,
        snapshotBytes: Int = 0, latestTokens: [Int] = [], cachedBytes: Int = 0
    ) {
        self.bytesPerToken = bytesPerToken
        self.targetBytesPerToken = targetBytesPerToken ?? bytesPerToken
        self.drafterBytesPerToken = drafterBytesPerToken
        self.snapshotBytes = snapshotBytes
        self.latestTokens = latestTokens
        self.cachedBytes = cachedBytes
    }

    /// Snapshots `cache` directly (used by unit tests).
    init(_ cache: PromptCache) {
        self.bytesPerToken = cache.bytesPerToken
        self.targetBytesPerToken = cache.targetBytesPerToken
        self.drafterBytesPerToken = cache.drafterBytesPerToken
        self.snapshotBytes = cache.recurrentSnapshotBytes
        self.latestTokens = cache.latestTokens
        self.cachedBytes = cache.entries.reduce(0) { $0 + $1.bytes }
    }
}

/// Single owner of all memory modelling and eviction decisions inside `EngineActor`.
///
/// Tracks weights, file-backed lookup tables, cache entries, step reserve, buffer pool cap,
/// system headroom (`MemoryGuard`), and optional embedding model memory in one model, and answers
/// two questions: "may this request start?" and "what must leave memory first?". Keeps the last
/// valid measurements (target growth, drafter growth, snapshot size, temporary step peak) even
/// when every cache entry has left memory.
public final class EngineMemoryGovernor {
    /// Share of the GPU working set that the model, prompt cache, and MLX's buffer pool may fill.
    static let bufferCacheShare = 0.85
    /// Smallest pool of freed buffers kept so each step still reuses most allocations.
    static let minimumBufferCache = 1 << 30
    /// Share of the GPU working set that the model, cached prompts, and one request may fill.
    /// Matches the point where MLX starts to empty its pool of freed buffers.
    static let workingSetShareForRequests = 0.95

    /// Resident model weights in GPU memory (excluding file-backed lookup tables).
    private(set) var residentModelBytes: Int = 0
    /// File-backed lookup tables (such as Qwen4's n-gram table) kept in the checkpoint file.
    let backedTableBytes: Int
    /// Memory held by an optional embedding model (0 when unused).
    private(set) var embeddingModelBytes: Int
    /// Configured in-memory prompt cache budget (`cache_memory_mb`).
    let cacheBudgetBytes: Int
    /// Calibrated resident token ceiling from `oiu calibrate`, or nil without a calibration.
    let residentTokenLimit: Int?
    /// System memory headroom policy and pressure reaction tier.
    let memoryGuard: MemoryGuard
    /// GPU recommended working set reported by Metal, or nil when unavailable.
    let workingSetBytes: Int?
    /// Temporary peak memory a model step needs above what it leaves behind, measured at warm-up.
    private(set) var stepReserveBytes: Int = 0
    /// Current MLX buffer-pool limit computed after warm-up.
    private(set) var bufferPoolLimitBytes: Int = 0
    /// Last valid measurement of target-model KV growth per token, retained after eviction.
    private(set) var targetBytesPerToken: Int?
    /// Last valid measurement of MTP drafter KV growth per token, retained after eviction.
    private(set) var drafterBytesPerToken: Int?
    /// Last valid measurement of one non-trimmable snapshot copy, retained after eviction.
    private(set) var snapshotBytes: Int = 0

    /// Creates a memory governor for one loaded model inside `EngineActor`.
    init(
        backedTableBytes: Int,
        embeddingModelBytes: Int = 0,
        cacheBudgetBytes: Int,
        residentTokenLimit: Int?,
        memoryGuard: MemoryGuard,
        workingSetBytes: Int? = GPU.maxRecommendedWorkingSetBytes()
    ) {
        self.backedTableBytes = max(0, backedTableBytes)
        self.embeddingModelBytes = max(0, embeddingModelBytes)
        self.cacheBudgetBytes = max(0, cacheBudgetBytes)
        self.residentTokenLimit = residentTokenLimit
        self.memoryGuard = memoryGuard
        self.workingSetBytes = workingSetBytes
    }

    /// Combined growing bytes per token (target plus drafter when measured).
    var combinedBytesPerToken: Int? {
        guard let target = targetBytesPerToken else { return nil }
        return target + (drafterBytesPerToken ?? 0)
    }

    /// Records the temporary peak memory and resident model footprint measured during warm-up.
    @discardableResult
    func recordWarmUpPeak(peakMemory: Int, activeMemory: Int) -> Int {
        stepReserveBytes = max(0, peakMemory - activeMemory)
        residentModelBytes = max(0, activeMemory - backedTableBytes)
        return stepReserveBytes
    }

    /// Computes MLX's buffer-pool limit (`Memory.cacheLimit`), keeping 15% of the working set free.
    func computeBufferCacheLimit(activeMemory: Int, defaultLimit: Int) -> Int? {
        guard let workingSetBytes else { return nil }
        let resident = max(0, activeMemory - backedTableBytes)
        residentModelBytes = resident
        let room =
            Int(Double(workingSetBytes) * Self.bufferCacheShare) - resident - embeddingModelBytes - cacheBudgetBytes
        let limit = min(max(Self.minimumBufferCache, room), defaultLimit)
        bufferPoolLimitBytes = limit
        return limit
    }

    /// Refreshes retained measurements (target growth, drafter growth, snapshot size) from `cache`.
    /// Never overwrites a valid measurement with `nil` or `0` when entries have been evicted.
    func recordMeasurements(from cache: PromptCache) {
        if let target = cache.targetBytesPerToken { targetBytesPerToken = target }
        if let drafter = cache.drafterBytesPerToken { drafterBytesPerToken = drafter }
        let snapshot = cache.recurrentSnapshotBytes
        if snapshot > 0 { snapshotBytes = snapshot }
    }

    /// Builds a lock-free `MemoryFacts` snapshot for pre-admission refusal outside `EngineActor`.
    func facts(from cache: PromptCache) -> MemoryFacts {
        recordMeasurements(from: cache)
        return MemoryFacts(
            bytesPerToken: combinedBytesPerToken,
            targetBytesPerToken: targetBytesPerToken,
            drafterBytesPerToken: drafterBytesPerToken,
            snapshotBytes: snapshotBytes,
            latestTokens: cache.latestTokens,
            cachedBytes: cache.entries.reduce(0) { $0 + $1.bytes })
    }

    /// Decides what the daemon must do when macOS delivers a memory pressure event.
    public static func pressureReaction(
        memoryGuard: MemoryGuard, level: MemoryPressureLevel, underLaunchd: Bool
    ) -> MemoryPressureReaction {
        memoryGuard.reaction(to: level, underLaunchd: underLaunchd)
    }

    /// Question 1 (pre-admission, lock-free): refuses before queueing only a prompt that cannot
    /// fit even after every cached prompt leaves memory.
    public static func canEverFit(
        prompt: RenderedPrompt, facts: MemoryFacts, memoryGuard: MemoryGuard,
        availableBytes: Int? = nil
    ) -> APIError? {
        guard let bytesPerToken = facts.bytesPerToken else { return nil }
        guard let available = availableBytes ?? MemoryBudget.availableBytes(memoryGuard: memoryGuard) else {
            return nil
        }
        let reused = zip(facts.latestTokens, prompt.cacheKeys).prefix { $0 == $1 }.count
        let neededBytes = (prompt.tokens.count - reused) * bytesPerToken
        let mostAvailable = available + facts.cachedBytes
        guard !MemoryBudget.fits(neededBytes: neededBytes, available: mostAvailable) else { return nil }
        return .insufficientMemory(
            neededMB: (neededBytes + MemoryBudget.margin) >> 20, availableMB: mostAvailable >> 20)
    }

    /// Question 1 (exact, inside `EngineActor`): checks whether `prompt` fits in available system
    /// headroom, moving cold caches and then the latest cache (unless continued) out of memory
    /// before refusing with HTTP 503 `insufficient_memory`.
    func checkSystemHeadroomAndShed(
        prompt: RenderedPrompt,
        key: String?,
        cache: PromptCache,
        hasDrafter: Bool,
        snapshotInterval: Int,
        availableBytes: () -> Int? = { nil },
        stopPendingWrites: () -> Bool = { false }
    ) -> APIError? {
        recordMeasurements(from: cache)
        for attempt in 0..<3 {
            let plan = cache.plan(
                for: prompt, key: key, snapshotInterval: snapshotInterval,
                maxOptionalSnapshotBytes: cache.budget / 2, preferringDrafter: hasDrafter)
            guard let bytesPerToken = plan.bytesPerToken ?? combinedBytesPerToken else { return nil }
            guard let available = availableBytes() ?? MemoryBudget.availableBytes(memoryGuard: memoryGuard) else {
                return nil
            }
            let neededBytes = plan.newTokens * bytesPerToken + plan.extraBytes
            if MemoryBudget.fits(neededBytes: neededBytes, available: available) { return nil }
            let reusesTheLatest = plan.decision == .hit || plan.decision == .branch
            if attempt == 0 || (attempt == 1 && !reusesTheLatest) {
                let started: ContinuousClock.Instant = .now
                let count = attempt == 1 ? cache.evictAll() : cache.shed(stoppingWhen: stopPendingWrites)
                if count > 0 {
                    log(
                        String(
                            format:
                                "moved %d prompt caches out of memory in %.1f s to fit a request (needed %.1f GB, available %.1f GB)",
                            count, started.duration(to: .now).secondsDouble,
                            Double(neededBytes + MemoryBudget.margin) / 1e9, Double(available) / 1e9))
                }
                continue
            }
            return .insufficientMemory(
                neededMB: (neededBytes + MemoryBudget.margin) >> 20, availableMB: available >> 20)
        }
        return nil
    }

    /// Question 2 (inside `EngineActor` right before leasing): decides what must leave memory first
    /// so the request stays within both the calibrated resident token limit and 95% of the GPU
    /// working set, accounting separately for target growth, drafter growth, snapshots, and step peak.
    @discardableResult
    func makeRoomForRequest(
        prompt: RenderedPrompt,
        key: String?,
        answerTokens: Int,
        cache: PromptCache,
        hasDrafter: Bool,
        snapshotInterval: Int,
        activeMemory: Int
    ) -> Int {
        recordMeasurements(from: cache)
        var moved = 0
        if let limit = residentTokenLimit {
            moved += cache.makeRoom(for: prompt.cacheKeys, answerTokens: answerTokens, limit: limit)
        }
        if let workingSetBytes {
            let plan = cache.plan(
                for: prompt, key: key, snapshotInterval: snapshotInterval,
                maxOptionalSnapshotBytes: cache.budget / 2, preferringDrafter: hasDrafter)
            let targetPerToken = plan.targetBytesPerToken ?? targetBytesPerToken ?? 0
            let drafterPerToken = hasDrafter ? (plan.drafterBytesPerToken ?? drafterBytesPerToken ?? 0) : 0
            let growingTokens = plan.newTokens + answerTokens
            let targetGrowth = growingTokens * targetPerToken
            let drafterGrowth = growingTokens * drafterPerToken
            let growth = targetGrowth + drafterGrowth + plan.extraBytes
            let needed = stepReserveBytes + embeddingModelBytes + growth
            // MLX counts the tables that stay in the checkpoint file as active memory. Their pages are
            // file cache that macOS can drop, so they take no room from the prompt caches.
            let resident = max(0, activeMemory - backedTableBytes)
            let ceiling = Int(Double(workingSetBytes) * Self.workingSetShareForRequests)
            let workingSetMoved = cache.makeRoom(for: prompt.cacheKeys, bytes: resident + needed - ceiling)
            if workingSetMoved > 0 {
                log(
                    String(
                        format: "moved %d cached prompts out of memory to leave %.1f GB for the request",
                        workingSetMoved, Double(needed) / 1e9))
            }
            moved += workingSetMoved
        }
        return moved
    }
}

/// Holds the first MLX error of one request.
///
/// Without a handler, MLX ends the process on any error, also when the GPU runs out of memory
/// for one long prompt. The request installs a handler that records the error here instead.
/// MLX's work then goes on with broken arrays, so the prompt loop and the token loop check
/// `message` and stop, and the request fails with an error answer.
final class MLXFailure: @unchecked Sendable {
    private let lock = NSLock()
    private var first: String?
    private var onFailure: (@Sendable () -> Void)?

    /// The first error message, or nil while MLX has reported none.
    var message: String? { lock.withLock { first } }

    /// Registers a callback invoked immediately if an MLX error has already happened or as soon as one does.
    func setOnFailure(_ handler: (@Sendable () -> Void)?) {
        let alreadyFailed = lock.withLock { () -> Bool in
            onFailure = handler
            return first != nil
        }
        if alreadyFailed { handler?() }
    }

    /// Keeps the first message only, because the errors after it follow from it.
    ///
    /// The first message is logged at once. A step that reads a failed array can crash the
    /// process before the request ends, and the log is then the only place that names the error.
    func record(_ message: String) {
        let handler: (@Sendable () -> Void)? = lock.withLock {
            guard first == nil else { return nil }
            first = message
            return onFailure ?? {}
        }
        if let handler {
            log("MLX error: \(message)")
            handler()
        }
    }

    /// Throws the error for the client once MLX has reported one.
    func check(promptTokens: Int?) throws {
        guard let message else { return }
        throw MLXFailure.apiError(message, promptTokens: promptTokens)
    }

    /// The error answer for an MLX error message. Metal reports a lack of GPU memory with
    /// "Insufficient Memory" or "OutOfMemory"; every other error is a server error.
    static func apiError(_ message: String, promptTokens: Int?) -> APIError {
        if message.contains("Insufficient Memory") || message.contains("OutOfMemory") {
            if let promptTokens {
                return .gpuOutOfMemory(promptTokens: promptTokens)
            }
            return .modelLoadOutOfMemory()
        }
        return .server("MLX failed: \(message)")
    }
}
