import Foundation
import MLX
import MLXLMCommon
import OIUConfig
import OIUPrompt
import OIUProtocol
import os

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

    /// MLX's own limits, before oiu changes one of them.
    private struct InitialLimits {
        let memory: Int
        let bufferCache: Int
    }

    /// Filled by the first use, which comes before the first change. Reading a limit starts Metal and loads MLX's kernels, about 50 MB that a daemon without a model does not need.
    private let initialLimits = OSAllocatedUnfairLock<InitialLimits?>(initialState: nil)
    private let readInitialLimits: @Sendable () -> InitialLimits
    /// MLX's initial memory limit, so that model switches never compound raises.
    nonisolated var baselineMemoryLimit: Int { loadInitialLimits().memory }
    /// MLX's initial buffer pool limit, so that model switches start clean.
    nonisolated var defaultBufferCacheLimit: Int { loadInitialLimits().bufferCache }
    private var wiredTicket: WiredMemoryTicket?
    private let writeMemoryLimit: @Sendable (Int) -> Void
    private let writeBufferCacheLimit: @Sendable (Int) -> Void
    private let clearCacheAction: @Sendable () -> Void
    private let startWiredAction: (@Sendable (Int) async -> Int)?
    private let releaseWiredAction: (@Sendable () async -> Void)?

    /// Creates a process-wide MLX settings controller, allowing tests to inject fake hooks.
    init(
        readMemoryLimit: @escaping @Sendable () -> Int = { Memory.memoryLimit },
        readBufferCacheLimit: @escaping @Sendable () -> Int = { Memory.cacheLimit },
        writeMemoryLimit: @escaping @Sendable (Int) -> Void = { Memory.memoryLimit = $0 },
        writeBufferCacheLimit: @escaping @Sendable (Int) -> Void = { Memory.cacheLimit = $0 },
        clearCache: @escaping @Sendable () -> Void = { Memory.clearCache() },
        startWired: (@Sendable (Int) async -> Int)? = nil,
        releaseWired: (@Sendable () async -> Void)? = nil
    ) {
        self.readInitialLimits = { InitialLimits(memory: readMemoryLimit(), bufferCache: readBufferCacheLimit()) }
        self.writeMemoryLimit = writeMemoryLimit
        self.writeBufferCacheLimit = writeBufferCacheLimit
        self.clearCacheAction = clearCache
        self.startWiredAction = startWired
        self.releaseWiredAction = releaseWired
    }

    /// Reads both limits together on the first call, and returns the same values afterwards.
    private nonisolated func loadInitialLimits() -> InitialLimits {
        initialLimits.withLock { limits in
            if let limits { return limits }
            let read = readInitialLimits()
            limits = read
            return read
        }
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

    /// Sets `Memory.cacheLimit` to the governor's computed buffer-pool cap. A running request calls it on its own thread, where it cannot wait for this actor. Its exclusive turn keeps other changes away.
    nonisolated func applyBufferCacheLimit(_ limit: Int) {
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
    /// The memory of the experts, or nil for a model whose experts never leave memory.
    public var expertMemory: ExpertMemoryStatus?
    /// The bytes that shrinking the experts can still free.
    public var releasableExpertBytes = 0
    /// Whether more experts may come into memory when there is room.
    var expertsCanGrow = false
    /// Whether experts left memory only for the long steps of the last prompt, so that they can come back at once.
    var expertsLeftForLongSteps = false
    /// Whether the image encoder may be in memory, which a request without a new image can free.
    var holdsImageEncoder = false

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
    /// How many answers `reservedAnswerTokens` looks back.
    static let recentAnswerCount = 8

    /// Resident model weights in GPU memory (excluding file-backed lookup tables).
    private(set) var residentModelBytes: Int = 0
    /// File-backed lookup tables (such as Qwen4's n-gram table) kept in the checkpoint file.
    let backedTableBytes: Int
    /// Memory held by an optional embedding model (0 when unused).
    private(set) var embeddingModelBytes: Int
    /// Configured in-memory prompt cache budget (`cache_memory_mb`).
    private(set) var cacheBudgetBytes: Int
    /// Calibrated resident token ceiling from `oiu calibrate`, or nil without a calibration.
    let residentTokenLimit: Int?
    /// System memory headroom policy and pressure reaction tier.
    let memoryGuard: MemoryGuard
    /// GPU recommended working set reported by Metal, or nil when unavailable.
    let workingSetBytes: Int?
    /// Temporary peak memory a model step needs above what it leaves behind, measured at warm-up.
    private(set) var stepReserveBytes: Int = 0
    /// The largest peak of a finished prompt above what it left behind, with the tokens per step. The warm-up reads only a few tokens, so it does not show this.
    private var promptPeak: (bytes: Int, stepTokens: Int) = (0, 1)
    /// The same for prompts with a new image, which also run the image encoder.
    private var imagePromptPeak: (bytes: Int, stepTokens: Int) = (0, 1)
    /// How many experts are in memory, or nil when experts never leave memory.
    private(set) var experts: ExpertPlan?
    /// Whether a request loaded the image encoder since it last left memory.
    var holdsImageEncoder = false
    /// Whether some experts of the model stay on the SSD now.
    var streamsExperts: Bool { experts?.isStreaming ?? false }
    /// Current MLX buffer-pool limit computed after warm-up.
    private(set) var bufferPoolLimitBytes: Int = 0
    /// Last valid measurement of target-model KV growth per token, retained after eviction.
    private(set) var targetBytesPerToken: Int?
    /// Last valid measurement of MTP drafter KV growth per token, retained after eviction.
    private(set) var drafterBytesPerToken: Int?
    /// Last valid measurement of one non-trimmable snapshot copy, retained after eviction.
    private(set) var snapshotBytes: Int = 0
    /// What the current request adds to memory, from `makeRoomForRequest`: the tokens that are not in memory yet with the room for the answer, and the bytes of new snapshots and copies.
    private(set) var requestGrowth: (tokens: Int, promptTokens: Int, extraBytes: Int)?
    /// Lengths of the latest answers, oldest first, which tell how much room the next answer probably needs.
    private var recentAnswerTokens: [Int] = []
    /// Whether experts left memory for the long steps of a prompt, and have not come back since.
    var expertsLeftForLongSteps = false

    /// Creates a memory governor for one loaded model inside `EngineActor`.
    init(
        backedTableBytes: Int,
        embeddingModelBytes: Int = 0,
        cacheBudgetBytes: Int,
        residentTokenLimit: Int?,
        memoryGuard: MemoryGuard,
        experts: ExpertPlan? = nil,
        workingSetBytes: Int? = GPU.maxRecommendedWorkingSetBytes()
    ) {
        self.backedTableBytes = max(0, backedTableBytes)
        self.embeddingModelBytes = max(0, embeddingModelBytes)
        self.cacheBudgetBytes = max(0, cacheBudgetBytes)
        self.residentTokenLimit = residentTokenLimit
        self.memoryGuard = memoryGuard
        self.experts = experts
        self.workingSetBytes = workingSetBytes
    }

    /// Changes the memory that prompt caches may take, which also changes the room for MLX's pool of freed buffers.
    func changeCacheBudget(to bytes: Int) {
        cacheBudgetBytes = max(0, bytes)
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

    /// Keeps the largest temporary peak of a prompt, so that `makeRoomForRequest` leaves room for it.
    /// - Parameters:
    ///   - newTokens: The tokens of the prompt that were not in the cache.
    ///   - stepTokens: The tokens per prompt step. A prompt without one full step says too little.
    ///   - readsNewImage: Whether the image encoder ran. Its peak must not take room from prompts of text.
    func recordPromptPeak(
        peakMemory: Int, activeMemory: Int, newTokens: Int, stepTokens: Int, readsNewImage: Bool = false
    ) {
        let bytes = peakMemory - activeMemory
        guard newTokens >= stepTokens, bytes > (readsNewImage ? imagePromptPeak : promptPeak).bytes else { return }
        if readsNewImage {
            imagePromptPeak = (bytes, stepTokens)
        } else {
            promptPeak = (bytes, stepTokens)
        }
        log(
            String(
                format: "a prompt %@ needs up to %.1f GB above what it leaves behind",
                readsNewImage ? "with a new image" : "of text", Double(bytes) / 1e9))
    }

    /// The room for the temporary peak of a prompt with `newTokens` tokens to read. The next turn of a conversation often reads much less than one step, and then needs less.
    private func promptReserve(newTokens: Int, readsNewImage: Bool) -> Int {
        let peak = readsNewImage && imagePromptPeak.bytes > promptPeak.bytes ? imagePromptPeak : promptPeak
        let share = min(1, Double(newTokens) / Double(max(1, peak.stepTokens)))
        return max(stepReserveBytes, Int(Double(peak.bytes) * share))
    }

    /// Computes MLX's buffer-pool limit (`Memory.cacheLimit`), keeping 15% of the working set free. With streamed experts, the pool stays at its smallest size, because it would otherwise fill the memory that streaming frees.
    func computeBufferCacheLimit(activeMemory: Int, defaultLimit: Int) -> Int? {
        guard workingSetBytes != nil else { return nil }
        residentModelBytes = max(0, activeMemory - backedTableBytes)
        return bufferCacheLimit(defaultLimit: defaultLimit)
    }

    /// The buffer-pool limit for the current size of the model.
    func bufferCacheLimit(defaultLimit: Int) -> Int? {
        guard let workingSetBytes else { return nil }
        let resident = residentModelBytes
        let room =
            Int(Double(workingSetBytes) * Self.bufferCacheShare) - resident - embeddingModelBytes - cacheBudgetBytes
        let limit = min(streamsExperts ? Self.minimumBufferCache : max(Self.minimumBufferCache, room), defaultLimit)
        bufferPoolLimitBytes = limit
        return limit
    }

    /// Caps MLX's pool of freed buffers for the current size of the model.
    func applyBufferCacheLimit(to settings: MLXProcessSettings) {
        guard let limit = bufferCacheLimit(defaultLimit: settings.defaultBufferCacheLimit) else { return }
        settings.applyBufferCacheLimit(limit)
        log(
            String(
                format: "MLX buffer cache limit %.1f GB (model %.1f GB, prompt cache %.1f GB, working set %.1f GB)",
                Double(limit) / 1e9, Double(residentModelBytes) / 1e9, Double(cacheBudgetBytes) / 1e9,
                Double(workingSetBytes ?? 0) / 1e9))
    }

    /// Records that each layer now has `count` experts in memory.
    func recordExperts(_ count: Int) {
        guard let before = experts else { return }
        experts?.current = count
        residentModelBytes = max(0, residentModelBytes + (count - before.current) * before.bytesPerSlot)
    }

    /// The bytes that are free for a request, in the GPU working set and in the system. The memory guard `memoryGuard` decides what counts as free in the system, and `off` leaves the system out.
    private func freeBytes(activeMemory: Int, memoryGuard: MemoryGuard, availableBytes: Int?) -> Int? {
        guard let workingSetBytes else { return nil }
        let resident = max(0, activeMemory - backedTableBytes)
        let ceiling = Int(Double(workingSetBytes) * Self.workingSetShareForRequests)
        let inWorkingSet = ceiling - resident - embeddingModelBytes
        guard memoryGuard != .off else { return inWorkingSet }
        guard let available = availableBytes ?? MemoryBudget.availableBytes(memoryGuard: memoryGuard) else {
            return nil
        }
        return min(inWorkingSet, available - MemoryBudget.margin)
    }

    /// The bytes that the current request adds to its caches. Before the first request, nothing has measured the cache yet, and `cacheBytesPerToken` stands in.
    private func requestBytes(cacheBytesPerToken: Int) -> Int? {
        requestGrowth.map { $0.tokens * (combinedBytesPerToken ?? cacheBytesPerToken) + $0.extraBytes }
    }

    /// The bytes that the experts must free for the request that `makeRoomForRequest` made room for, or 0 when it fits. `longStep` is the length of the prompt steps that this includes, or nil without longer steps.
    func missingBytesForRequest(
        cacheBytesPerToken: Int, activeMemory: Int, availableBytes: Int? = nil
    ) -> (bytes: Int, longStep: Int?) {
        guard let experts, let requestGrowth, let growth = requestBytes(cacheBytesPerToken: cacheBytesPerToken),
            let free = freeBytes(activeMemory: activeMemory, memoryGuard: memoryGuard, availableBytes: availableBytes)
        else { return (0, nil) }
        let reserve = max(stepReserveBytes, experts.stepBytes)
        let missing = growth + reserve - free
        // With all experts in memory, a longer step gains nothing. So a long prompt gets one only when experts are on the SSD anyway.
        guard missing > 0 || experts.isStreaming,
            // `promptStep` counts the free memory of the system also without the memory guard.
            let freeForSteps = memoryGuard == .off
                ? freeBytes(activeMemory: activeMemory, memoryGuard: .aggressive, availableBytes: availableBytes) : free
        else { return (max(0, missing), nil) }
        var length = experts.longestStepTokens
        while length > experts.stepTokens {
            let needed = growth + reserve - experts.stepBytes + length * experts.bytesPerStepToken - freeForSteps
            if needed <= 0 { break }
            // Experts that cannot make enough room would leave for nothing.
            if needed <= experts.releasableBytes,
                experts.gains(
                    fromStepsOf: length, promptTokens: requestGrowth.promptTokens,
                    answerTokens: averageRecentAnswerTokens)
            {
                return (max(missing, needed), length)
            }
            length /= 2
        }
        return (max(0, missing), nil)
    }

    /// The experts per layer to grow to, or nil when there is no clear gain. Leaves more room than `missingBytesForRequest` asks for, so the next request does not shrink them again.
    func expertsToGrowTo(activeMemory: Int, cachedBytes: Int = 0, availableBytes: Int? = nil) -> Int? {
        // Without the memory guard, the free memory still decides here, because growing is only a choice.
        let counted = memoryGuard == .off ? MemoryGuard.aggressive : memoryGuard
        guard let experts, experts.current < experts.largest,
            let free = freeBytes(activeMemory: activeMemory, memoryGuard: counted, availableBytes: availableBytes)
        else { return nil }
        let slots = experts.fitting(room: free + experts.currentBytes, cachedBytes: cachedBytes)
        let isWorthIt =
            slots == experts.largest || experts.current < experts.smallest
            || slots - experts.current >= experts.expertsPerLayer / ExpertPlan.growthShare
        return slots > experts.current && isWorthIt ? slots : nil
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
        var facts = MemoryFacts(
            bytesPerToken: combinedBytesPerToken,
            targetBytesPerToken: targetBytesPerToken,
            drafterBytesPerToken: drafterBytesPerToken,
            snapshotBytes: snapshotBytes,
            latestTokens: cache.latestTokens,
            cachedBytes: cache.entries.reduce(0) { $0 + $1.bytes })
        facts.holdsImageEncoder = holdsImageEncoder
        if let experts {
            facts.expertMemory = ExpertMemoryStatus(
                expertsInMemory: experts.current, expertsPerLayer: experts.expertsPerLayer,
                expertBytes: experts.currentBytes,
                otherModelBytes: max(0, residentModelBytes - experts.currentBytes))
            facts.releasableExpertBytes = experts.releasableBytes
            facts.expertsCanGrow = experts.current < experts.largest
            facts.expertsLeftForLongSteps = expertsLeftForLongSteps
        }
        return facts
    }

    /// Decides what the daemon must do when macOS delivers a memory pressure event.
    public static func pressureReaction(
        memoryGuard: MemoryGuard, level: MemoryPressureLevel, underLaunchd: Bool
    ) -> MemoryPressureReaction {
        memoryGuard.reaction(to: level, underLaunchd: underLaunchd)
    }

    /// Question 1 (pre-admission, lock-free): refuses before queueing only a prompt that cannot
    /// fit even after every cached prompt leaves memory and the experts shrink.
    public static func canEverFit(
        prompt: RenderedPrompt, facts: MemoryFacts, memoryGuard: MemoryGuard,
        availableBytes: Int? = nil
    ) -> APIError? {
        // The size of the image encoder is not known here, so the exact check decides.
        guard let bytesPerToken = facts.bytesPerToken, !facts.holdsImageEncoder else { return nil }
        guard let available = availableBytes ?? MemoryBudget.availableBytes(memoryGuard: memoryGuard) else {
            return nil
        }
        let reused = zip(facts.latestTokens, prompt.cacheKeys).prefix { $0 == $1 }.count
        let neededBytes = (prompt.tokens.count - reused) * bytesPerToken
        let mostAvailable = available + facts.cachedBytes + facts.releasableExpertBytes
        guard !MemoryBudget.fits(neededBytes: neededBytes, available: mostAvailable) else { return nil }
        return .insufficientMemory(
            neededMB: (neededBytes + MemoryBudget.margin) >> 20, availableMB: mostAvailable >> 20)
    }

    /// The memory that a request needs from the system.
    struct SystemNeed {
        /// The bytes to add when the request reuses what the cache holds now.
        var bytes: Int
        /// The bytes to add when it reads the whole prompt.
        var bytesWithoutReuse: Int
        /// What the request found in the cache.
        var decision: PromptCache.Decision
    }

    /// Question 1 (exact, inside `EngineActor`): what `prompt` needs from the system, or nil before the first request has measured the model. `EngineActor.checkSystemHeadroom` frees memory until it fits or refuses with HTTP 503 `insufficient_memory`.
    func systemNeed(
        of prompt: RenderedPrompt, key: String?, cache: PromptCache, hasDrafter: Bool, snapshotInterval: Int
    ) -> SystemNeed? {
        recordMeasurements(from: cache)
        let plan = cache.plan(
            for: prompt, key: key, snapshotInterval: snapshotInterval,
            maxOptionalSnapshotBytes: cache.budget / 2, preferringDrafter: hasDrafter)
        guard let bytesPerToken = plan.bytesPerToken ?? combinedBytesPerToken else { return nil }
        let bytesBesideTokens = cache.bytesBesideTokens(
            for: prompt, snapshotInterval: snapshotInterval, maxOptionalSnapshotBytes: cache.budget / 2)
        return SystemNeed(
            bytes: plan.newTokens * bytesPerToken + plan.extraBytes,
            bytesWithoutReuse: prompt.tokens.count * bytesPerToken + bytesBesideTokens,
            decision: plan.decision)
    }

    /// Whether the last conversation should leave memory for a request that does not fit in `available`.
    ///
    /// Two conversations often share only the start of the chat template. Then the request reads that start again when it only fits that way. The next turn of the conversation itself keeps it.
    func shouldEvictLatest(for need: SystemNeed, available: Int, cache: PromptCache) -> Bool {
        switch need.decision {
        case .hit: return false
        case .miss, .disk: return true
        case .branch:
            let cached = cache.entries.reduce(0) { $0 + $1.bytes }
            return MemoryBudget.fits(
                neededBytes: need.bytesWithoutReuse, available: available + cached + (experts?.releasableBytes ?? 0))
        }
    }

    /// Keeps the length of a finished answer for the reservations of later requests.
    func recordAnswer(tokens: Int) {
        recentAnswerTokens = (recentAnswerTokens + [tokens]).suffix(Self.recentAnswerCount)
    }

    /// The average length of the recent answers, or 0 before the first one.
    private var averageRecentAnswerTokens: Int {
        recentAnswerTokens.reduce(0, +) / max(1, recentAnswerTokens.count)
    }

    /// The answer tokens to make room for before a request that may write `maxTokens` tokens.
    ///
    /// Clients often send the whole context window as `max_tokens`. Room for all of it would push every other conversation out of memory, although most answers are short. So this is the longest recent answer, and `AnswerReservation` makes more room while a longer answer is written.
    func reservedAnswerTokens(maxTokens: Int) -> Int {
        min(maxTokens, max(AnswerReservation.stepTokens, recentAnswerTokens.max() ?? 0))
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
        activeMemory: @autoclosure () -> Int
    ) -> Int {
        recordMeasurements(from: cache)
        requestGrowth = nil
        var moved = 0
        if let limit = residentTokenLimit {
            moved += makeRoomInTokenLimit(
                limit, for: prompt.cacheKeys, answerTokens: answerTokens, cache: cache)
        }
        while workingSetBytes != nil {
            let need = workingSetNeed(
                of: prompt, key: key, answerTokens: answerTokens, cache: cache, hasDrafter: hasDrafter,
                snapshotInterval: snapshotInterval)
            // A conversation that shared its start with the prompt can leave too, and then the request needs more. So this plans again after each move.
            let count = makeRoomInWorkingSet(
                need: need, continuing: prompt.cacheKeys, cache: cache, activeMemory: activeMemory())
            if count == 0 { break }
            moved += count
        }
        return moved
    }

    /// Whether a request needs more of the GPU working set than is free, before anything leaves memory for it.
    func exceedsWorkingSet(
        prompt: RenderedPrompt, key: String?, answerTokens: Int, cache: PromptCache, hasDrafter: Bool,
        snapshotInterval: Int, activeMemory: Int
    ) -> Bool {
        guard let free = freeBytes(activeMemory: activeMemory, memoryGuard: .off, availableBytes: nil) else {
            return false
        }
        recordMeasurements(from: cache)
        return workingSetNeed(
            of: prompt, key: key, answerTokens: answerTokens, cache: cache, hasDrafter: hasDrafter,
            snapshotInterval: snapshotInterval) > free
    }

    /// The bytes that a request adds to the GPU working set at most, which also sets `requestGrowth`.
    private func workingSetNeed(
        of prompt: RenderedPrompt, key: String?, answerTokens: Int, cache: PromptCache, hasDrafter: Bool,
        snapshotInterval: Int
    ) -> Int {
        let plan = cache.plan(
            for: prompt, key: key, snapshotInterval: snapshotInterval,
            maxOptionalSnapshotBytes: cache.budget / 2, preferringDrafter: hasDrafter)
        let targetPerToken = plan.targetBytesPerToken ?? targetBytesPerToken ?? 0
        let drafterPerToken = hasDrafter ? (plan.drafterBytesPerToken ?? drafterBytesPerToken ?? 0) : 0
        let bytesPerToken = targetPerToken + drafterPerToken
        requestGrowth = (plan.newTokens + answerTokens, plan.newTokens, plan.extraBytes)
        let readsNewImage = prompt.imageRanges.last.map { $0.upperBound > plan.reusedTokens } ?? false
        // The peak of the prompt is over before the answer grows.
        let afterThePrompt = max(
            promptReserve(newTokens: plan.newTokens, readsNewImage: readsNewImage),
            answerTokens * bytesPerToken + stepReserveBytes)
        return plan.newTokens * bytesPerToken + plan.extraBytes + afterThePrompt
    }

    /// The prompt tokens per step for the request that `makeRoomForRequest` made room for. A longer step reads the streamed experts fewer times, but needs more memory while it runs.
    ///
    /// Doubles `base` up to `largest` as long as the step fits next to the model, the cached prompts and the request, in the GPU working set and in the free memory of the system. This function moves nothing out of memory. `missingBytesForRequest` decides before it whether experts leave for longer steps.
    /// - Parameters:
    ///   - memory: What a prompt of this model family needs, per token.
    func promptStep(
        base: Int, largest: Int, memory: PromptStepMemory, activeMemory: Int, availableBytes: Int? = nil
    ) -> Int {
        // Without the memory guard, the free memory still decides here, because a longer step is only a choice.
        let counted = memoryGuard == .off ? MemoryGuard.aggressive : memoryGuard
        // With all experts in memory, a longer step gains nothing.
        guard streamsExperts, largest > base, let growth = requestBytes(cacheBytesPerToken: memory.cacheBytesPerToken),
            let free = freeBytes(activeMemory: activeMemory, memoryGuard: counted, availableBytes: availableBytes)
        else { return base }
        var step = base
        while step * 2 <= largest, step * 2 * memory.bytesPerStepToken <= free - growth { step *= 2 }
        return step
    }

    /// Makes room for the next part of an answer that outgrows its reservation, and returns how many cached prompts left memory.
    ///
    /// Call this only on the thread that generates the answer, between two tokens. The request holds the exclusive turn of `EngineActor`, so nothing else uses `cache` then. The entry of the request is on lease and not in `cache`, so it cannot leave.
    /// - Parameters:
    ///   - heldTokens: The tokens of the prompt and of the answer so far.
    ///   - growingTokens: The tokens that the answer may still add with the new reservation.
    ///   - activeMemory: Reads the bytes that MLX uses now.
    @discardableResult
    func makeRoomForAnswer(
        heldTokens: Int, growingTokens: Int, cache: PromptCache, hasDrafter: Bool,
        activeMemory: () -> Int
    ) -> Int {
        var moved = 0
        if let limit = residentTokenLimit {
            moved += makeRoomInTokenLimit(limit, for: [], answerTokens: heldTokens + growingTokens, cache: cache)
        }
        let growth = answerBytes(growingTokens: growingTokens, hasDrafter: hasDrafter)
        // A branch shares snapshots with the entry it came from, so that entry can free less than it holds. Memory is therefore measured again after each move.
        while true {
            let count = makeRoomInWorkingSet(
                need: growth + stepReserveBytes, continuing: [], cache: cache, activeMemory: activeMemory())
            if count == 0 { return moved }
            moved += count
        }
    }

    /// The bytes that the experts must free for `growingTokens` more tokens of an answer, after `makeRoomForAnswer` moved the cached prompts that could go. Like that function, it only counts the GPU working set. When the system runs out of memory, macOS sends a warning.
    func missingBytesForAnswer(growingTokens: Int, hasDrafter: Bool, activeMemory: Int) -> Int {
        guard experts != nil,
            let free = freeBytes(activeMemory: activeMemory, memoryGuard: .off, availableBytes: nil)
        else { return 0 }
        return max(0, answerBytes(growingTokens: growingTokens, hasDrafter: hasDrafter) + stepReserveBytes - free)
    }

    /// The bytes that `growingTokens` more tokens of an answer take in the caches.
    private func answerBytes(growingTokens: Int, hasDrafter: Bool) -> Int {
        growingTokens * ((targetBytesPerToken ?? 0) + (hasDrafter ? drafterBytesPerToken ?? 0 : 0))
    }

    /// Moves cached prompts out until the new tokens of `prompt` and `answerTokens` fit in the calibrated token limit.
    private func makeRoomInTokenLimit(
        _ limit: Int, for prompt: [Int], answerTokens: Int, cache: PromptCache
    ) -> Int {
        let moved = cache.makeRoom(for: prompt, answerTokens: answerTokens, limit: limit)
        if moved > 0 {
            log("moved \(moved) cached prompts out of memory to stay within the calibrated \(limit) tokens")
        }
        return moved
    }

    /// Moves cached prompts out until `need` more bytes fit in the share of the GPU working set for requests. The entry that `prompt` continues stays.
    private func makeRoomInWorkingSet(
        need: Int, continuing prompt: [Int], cache: PromptCache, activeMemory: Int
    ) -> Int {
        guard let workingSetBytes else { return 0 }
        let needed = need + embeddingModelBytes
        // MLX counts the tables that stay in the checkpoint file as active memory. Their pages are
        // file cache that macOS can drop, so they take no room from the prompt caches.
        let resident = max(0, activeMemory - backedTableBytes)
        let ceiling = Int(Double(workingSetBytes) * Self.workingSetShareForRequests)
        let moved = cache.makeRoom(for: prompt, bytes: resident + needed - ceiling)
        if moved > 0 {
            log(
                String(
                    format: "moved %d cached prompts out of memory to leave %.1f GB for the request",
                    moved, Double(needed) / 1e9))
        }
        return moved
    }
}

/// The room that one answer has in memory, which grows in steps while the answer is written.
struct AnswerReservation {
    /// The smallest reservation, and the size of each later step.
    static let stepTokens = 4096
    /// How many tokens before the end of the reservation the next step follows. MTP adds several tokens at once, and a prompt cache allocates 256 tokens at a time.
    static let marginTokens = 512

    /// The most tokens that the answer can have.
    let maxTokens: Int
    /// The answer tokens that have room now.
    private(set) var reservedTokens: Int
    /// The answer tokens so far.
    private(set) var generatedTokens = 0

    /// Starts with the room that was made before the request.
    init(reservedTokens: Int, maxTokens: Int) {
        self.reservedTokens = reservedTokens
        self.maxTokens = maxTokens
    }

    /// Counts one token. Returns how many more tokens need room when the reservation runs out, and otherwise nil.
    mutating func addToken() -> Int? {
        generatedTokens += 1
        guard reservedTokens < maxTokens, generatedTokens + Self.marginTokens >= reservedTokens else { return nil }
        reservedTokens = min(maxTokens, reservedTokens + Self.stepTokens)
        return reservedTokens - generatedTokens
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
