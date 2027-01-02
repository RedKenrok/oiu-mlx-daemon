import Foundation
import MLX
import MLXLMCommon
import NIOConcurrencyHelpers
import OIUConfig
import OIUPrompt
import OIUProtocol

/// Why the engine was asked to stop its current work.
public enum EngineStopReason: Sendable, Equatable {
    case memoryPressure
    case shuttingDown
}

/// Callbacks bridging lock-free stop state on `Engine` into `EngineActor` without waiting on the actor.
struct EngineStopHooks: Sendable {
    let isStopRequested: @Sendable () -> Bool
    let stopAPIError: @Sendable () -> APIError?
    let registerPrefillCancel: @Sendable (@escaping @Sendable () -> Void) -> Bool
    let clearPrefillCancel: @Sendable () -> Void
    /// Returns whether macOS asked for memory, once for each time it asked.
    let takeReliefRequest: @Sendable () -> Bool
}

/// Transfers an isolated closure capturing non-Sendable actor-owned MLX values across `ModelContainer.perform`,
/// which runs strictly sequentially inside one exclusive `EngineActor` turn.
final class NonSendableClosureBox<Input, Output>: @unchecked Sendable {
    private let syncBody: ((Input) throws -> Output)?
    private let asyncBody: ((Input) async throws -> Output)?

    /// Wraps a synchronous body executing inside one exclusive `EngineActor` turn.
    init(_ body: @escaping (Input) throws -> Output) {
        self.syncBody = body
        self.asyncBody = nil
    }

    /// Wraps an asynchronous body executing inside one exclusive `EngineActor` turn.
    init(_ body: @escaping (Input) async throws -> Output) {
        self.syncBody = nil
        self.asyncBody = body
    }

    /// Runs the wrapped synchronous closure.
    func run(_ input: Input) throws -> Output {
        try syncBody!(input)
    }

    /// Runs the wrapped asynchronous closure.
    func runAsync(_ input: Input) async throws -> Output {
        try await asyncBody!(input)
    }
}

/// Sole actor owning the loaded model (`ModelContainer`), MTP drafter, `PromptCache`, `DiskCache`,
/// and `EngineMemoryGovernor` on `MLXSerialExecutor.queue` so the Swift 6 compiler enforces that
/// non-Sendable MLX state never leaves this actor.
actor EngineActor {
    nonisolated var unownedExecutor: UnownedSerialExecutor {
        MLXSerialExecutor.queue.asUnownedSerialExecutor()
    }

    let container: ModelContainer
    let drafter: (any ResumableMTPDrafterModel)?
    let cache: PromptCache
    let memoryGovernor: EngineMemoryGovernor
    let prefillStepSize: Int
    /// The longest prompt step that a request may take when there is memory for it.
    let largestPrefillStepSize: Int
    let snapshotInterval: Int
    let mtpDrafts: Int
    let copyDrafts: Bool
    let kvBits: Int?
    /// Names the folder of the disk cache after the files that the model was loaded from, or nil when they could not be read. A reload can turn the disk cache on after those files have changed.
    let diskCacheFingerprint: String?
    let family: any ModelFamily
    let settings: MLXProcessSettings

    /// Prevents reentrancy across `await container.perform` while a generation lease or flush is active.
    private(set) var isTurnActive = false
    /// Whether deferred wide copy-verify widths have already been warmed after the first answer.
    var wideVerifyWarmed = false
    /// The token table for output constraints, made on the first request that needs it.
    var vocabularyTable: VocabularyTokenTable?
    private(set) var turnWaiters: [CheckedContinuation<Void, Never>] = []
    /// The bytes read and written by disk caches that a reload turned off, until `takeDiskIOStats` reports them.
    private var closedDiskIOStats = DiskIOStats()

    /// Creates an engine actor taking exclusive ownership of `drafter`, `cache`, and `memoryGovernor`.
    init(
        container: ModelContainer,
        drafter: sending (any ResumableMTPDrafterModel)? = nil,
        cache: sending PromptCache,
        memoryGovernor: sending EngineMemoryGovernor,
        prefillStepSize: Int,
        largestPrefillStepSize: Int? = nil,
        snapshotInterval: Int,
        mtpDrafts: Int = 1,
        copyDrafts: Bool = true,
        kvBits: Int? = nil,
        diskCacheFingerprint: String? = nil,
        family: any ModelFamily = GenericFamily(),
        settings: MLXProcessSettings = .shared
    ) {
        self.container = container
        self.drafter = drafter
        self.cache = cache
        self.memoryGovernor = memoryGovernor
        self.prefillStepSize = prefillStepSize
        self.largestPrefillStepSize = largestPrefillStepSize ?? prefillStepSize
        self.snapshotInterval = snapshotInterval
        self.mtpDrafts = mtpDrafts
        self.copyDrafts = copyDrafts
        self.kvBits = kvBits
        self.diskCacheFingerprint = diskCacheFingerprint
        self.family = family
        self.settings = settings
    }

    /// Builds `EngineActor` on the MLX serial executor so `DiskCache`, `PromptCache`, `drafter`,
    /// and `EngineMemoryGovernor` are constructed directly inside the actor without crossing threads.
    static func build(
        container: ModelContainer,
        drafterContainer: MTPDrafterContainer?,
        configuration: Configuration,
        modelDirectory: URL,
        cacheBudget: Int,
        backedTableBytes: Int,
        residentTokenLimit: Int?,
        hasDrafter: Bool,
        effectiveKVBits: Int? = nil,
        int8Prefill: Set<Int8PrefillPath> = [],
        experts: ExpertPlan? = nil,
        family: any ModelFamily = GenericFamily(),
        settings: MLXProcessSettings
    ) async throws -> EngineActor {
        // Also without a disk cache, because a reload can turn it on. It takes milliseconds: it reads only samples of the weights.
        let fingerprint: String?
        do {
            fingerprint = try Engine.diskCacheFingerprint(
                for: configuration, modelDirectory: modelDirectory, hasLoadedDrafter: hasDrafter,
                effectiveKVBits: effectiveKVBits, int8Prefill: int8Prefill)
        } catch {
            guard configuration.diskCache == .zero else { throw error }
            log(
                "could not read the model files for the disk cache, the model must load again before a reload can turn it on: \(error)",
                category: .cache)
            fingerprint = nil
        }
        let disk: DiskCache?
        do {
            disk = try await Engine.openDiskCache(
                configuration, fingerprint: fingerprint, container: container, effectiveKVBits: effectiveKVBits)
        } catch let error as DiskCacheKeyError {
            // Plain files are no replacement for encrypted ones, and the model works without the cache.
            log("the disk cache is off until the model loads again: \(error)", category: .cache)
            disk = nil
        }
        let drafterBox = NonSendableClosureBox<Void, (any ResumableMTPDrafterModel)?> { _ in nil }
        let extractedDrafter: (any ResumableMTPDrafterModel)?
        if let drafterContainer {
            // Extract the drafter model reference on the MLX serial executor; `MTPDrafterContainer`
            // holds no independent mutable state once its model is owned exclusively by `EngineActor`.
            let holder = DrafterExtractionBox()
            await drafterContainer.perform { context in
                holder.model = context.model as? any ResumableMTPDrafterModel
            }
            extractedDrafter = holder.model
        } else {
            extractedDrafter = try drafterBox.run(())
        }
        let cache = PromptCache(budget: cacheBudget, disk: disk)
        let governor = EngineMemoryGovernor(
            backedTableBytes: backedTableBytes,
            cacheBudgetBytes: cacheBudget,
            residentTokenLimit: residentTokenLimit,
            memoryGuard: configuration.memoryGuard,
            experts: experts)
        return EngineActor(
            container: container,
            drafter: extractedDrafter,
            cache: cache,
            memoryGovernor: governor,
            prefillStepSize: configuration.prefillStepSize,
            largestPrefillStepSize: experts == nil ? nil : Engine.largestPrefillStepSize(for: configuration),
            snapshotInterval: configuration.snapshotInterval,
            mtpDrafts: configuration.mtpDrafts,
            copyDrafts: configuration.copyDrafts,
            kvBits: effectiveKVBits,
            diskCacheFingerprint: fingerprint,
            family: family,
            settings: settings)
    }

    /// Whether this engine has an active disk cache.
    var hasDiskCache: Bool { cache.disk != nil }

    /// Serializes multi-await operations (generation, warm-up, shed, persist, pending writes) so
    /// actor reentrancy can never mutate `cache` while another operation holds a lease.
    func withExclusiveTurn<T>(_ body: () async throws -> T) async rethrows -> T {
        if isTurnActive {
            await withCheckedContinuation { continuation in
                turnWaiters.append(continuation)
            }
        }
        isTurnActive = true
        defer {
            if turnWaiters.isEmpty {
                isTurnActive = false
            } else {
                let next = turnWaiters.removeFirst()
                next.resume()
            }
        }
        return try await body()
    }

    /// Runs model warm-up, records the measured temporary step reserve in `memoryGovernor`, and
    /// applies the governor's buffer-pool cap to `MLXProcessSettings`.
    func warmUpAndConfigureMemory() async throws {
        Memory.peakMemory = 0
        try await warmUp()
        let reserve = memoryGovernor.recordWarmUpPeak(
            peakMemory: Memory.peakMemory, activeMemory: Memory.activeMemory)
        log(String(format: "a model step needs up to %.1f GB above the cached prompts", Double(reserve) / 1e9))
        memoryGovernor.applyBufferCacheLimit(to: settings)
    }

    /// Writes prompt cache entries to the SSD, newest first, until `deadline` expires.
    func persist(until deadline: ContinuousClock.Instant?) async {
        guard cache.disk != nil else { return }
        await withExclusiveTurn {
            let started: ContinuousClock.Instant = .now
            let written = cache.writeAll(until: deadline)
            log(
                String(
                    format: "wrote %d prompt caches to disk in %.1f s", written,
                    started.duration(to: .now).secondsDouble))
        }
    }

    /// Moves cold prompt caches (or all caches when `includingLatest` is true) out of memory and
    /// returns the updated `MemoryFacts` snapshot and evicted entry count.
    func shed(
        includingLatest: Bool, reason: String?, stopPendingWrites: @escaping @Sendable () -> Bool
    ) async -> (count: Int, facts: MemoryFacts) {
        await withExclusiveTurn {
            let started: ContinuousClock.Instant = .now
            let count = includingLatest ? cache.evictAll() : cache.shed(stoppingWhen: stopPendingWrites)
            let facts = memoryGovernor.facts(from: cache)
            if count > 0 {
                log(
                    String(
                        format: "moved %d prompt caches out of memory in %.1f s", count,
                        started.duration(to: .now).secondsDouble)
                        + (reason.map { " " + $0 } ?? ""))
            }
            return (count, facts)
        }
    }

    /// How long a check waits for macOS to count memory that it just freed. The counters followed within 0.4 to 1.0 s on a Mac mini (M6, 32 GB).
    static let freedMemoryDelay: Duration = .seconds(2)

    /// Checks that `prompt` fits in the free memory of the system. When it does not, memory leaves in steps, the cheapest to get back first, until it fits. Returns the refusal when it never fits, and the updated `MemoryFacts`. `isStopped` ends the steps early.
    func checkSystemHeadroom(
        for prompt: RenderedPrompt, key: String?, availableBytes: @escaping @Sendable () -> Int? = { nil },
        stopPendingWrites: @escaping @Sendable () -> Bool, isStopped: @escaping @Sendable () -> Bool = { false }
    ) async -> (error: APIError?, facts: MemoryFacts) {
        await withExclusiveTurn {
            let memoryGuard = memoryGovernor.memoryGuard
            let readAvailable = { @Sendable in availableBytes() ?? MemoryBudget.availableBytes(memoryGuard: memoryGuard)
            }
            guard let need = systemNeed(of: prompt, key: key), let available = readAvailable() else {
                return (nil, memoryGovernor.facts(from: cache))
            }
            var room = SystemRoom(need: need, available: available)
            let mayGoOn = { @Sendable in !Task.isCancelled && !isStopped() }
            /// Checks again after `what` left memory for this request.
            func recheck(after what: String, _ room: SystemRoom) async -> SystemRoom {
                log(
                    String(
                        format: "moved %@ out of memory to fit a request (needed %.1f GB, available %.1f GB)", what,
                        Double(room.need.bytes + MemoryBudget.margin) / 1e9, Double(room.available) / 1e9))
                return await roomAfterFreeing(
                    room, for: prompt, key: key, readAvailable: readAvailable, mayGoOn: mayGoOn)
            }

            // The encoder loads again within a second, which is less than reading a conversation again.
            if !room.fits, mayGoOn(), await evictImageEncoder(unlessNeededFor: prompt, key: key) {
                room = await recheck(after: "the image encoder", room)
            }
            if !room.fits, mayGoOn() {
                let count = cache.shed(for: prompt.cacheKeys, stoppingWhen: stopPendingWrites)
                if count > 0 { room = await recheck(after: "\(count) prompt caches", room) }
            }
            if !room.fits, mayGoOn(),
                memoryGovernor.shouldEvictLatest(for: room.need, available: room.available, cache: cache),
                cache.evictAll() > 0
            {
                room = await recheck(after: "the last prompt cache", room)
            }
            // Fewer experts slow every step, so they leave last.
            while !room.fits, mayGoOn(), let plan = memoryGovernor.experts,
                await resizeExperts(to: plan.shrunk(by: room.missing), because: "to fit a request")
            {
                room = await roomAfterFreeing(
                    room, for: prompt, key: key, readAvailable: readAvailable, mayGoOn: mayGoOn)
            }
            // A stopped request ends with its own error later.
            let error: APIError? =
                room.fits || !mayGoOn()
                ? nil
                : .insufficientMemory(
                    neededMB: (room.need.bytes + MemoryBudget.margin) >> 20, availableMB: room.available >> 20)
            return (error, memoryGovernor.facts(from: cache))
        }
    }

    /// What a request needs from the system, next to the memory that is available.
    private struct SystemRoom {
        var need: EngineMemoryGovernor.SystemNeed
        var available: Int
        /// Whether the request fits.
        var fits: Bool { missing <= 0 }
        /// The bytes that the request is short of.
        var missing: Int { need.bytes + MemoryBudget.margin - available }
    }

    /// Reads the counters after memory was freed, until the prompt fits or `freedMemoryDelay` is over. macOS counts freed GPU memory a moment late.
    private func roomAfterFreeing(
        _ room: SystemRoom, for prompt: RenderedPrompt, key: String?, readAvailable: @Sendable () -> Int?,
        mayGoOn: @Sendable () -> Bool
    ) async -> SystemRoom {
        var room = room
        room.need = systemNeed(of: prompt, key: key) ?? room.need
        let started: ContinuousClock.Instant = .now
        room.available = readAvailable() ?? room.available
        while !room.fits, mayGoOn(), started.duration(to: .now) < Self.freedMemoryDelay {
            try? await Task.sleep(for: .milliseconds(20))
            room.available = readAvailable() ?? room.available
        }
        return room
    }

    /// What `prompt` needs from the system with the prompt caches that are in memory now.
    private func systemNeed(of prompt: RenderedPrompt, key: String?) -> EngineMemoryGovernor.SystemNeed? {
        memoryGovernor.systemNeed(
            of: prompt, key: key, cache: cache, hasDrafter: drafter != nil, snapshotInterval: snapshotInterval)
    }

    /// Moves the image encoder out of memory, unless `prompt` holds an image that is not in the prompt cache. The next new image loads it again. Returns whether it left. Call it only inside an exclusive turn.
    func evictImageEncoder(unlessNeededFor prompt: RenderedPrompt, key: String?) async -> Bool {
        guard memoryGovernor.holdsImageEncoder else { return false }
        let reused = cache.plan(
            for: prompt, key: key, snapshotInterval: snapshotInterval,
            maxOptionalSnapshotBytes: cache.budget / 2, preferringDrafter: drafter != nil
        ).reusedTokens
        if let last = prompt.imageRanges.last, last.upperBound > reused { return false }
        let hasLeft = await container.perform { context in
            guard let model = context.model as? any ModelComponentsProviding else { return false }
            return !model.evict([.vision]).isEmpty
        }
        memoryGovernor.holdsImageEncoder = false
        guard hasLeft else { return false }
        Memory.clearCache()
        return true
    }

    /// Computes the cache reuse and memory plan for `prompt` without mutating cache state.
    func memoryPlan(for prompt: RenderedPrompt, key: String?) async -> PromptCache.Plan {
        await withExclusiveTurn {
            cache.plan(
                for: prompt, key: key, snapshotInterval: snapshotInterval,
                maxOptionalSnapshotBytes: cache.budget / 2, preferringDrafter: drafter != nil)
        }
    }

    /// Writes evicted prompt cache entries to the SSD one entry per exclusive turn, freeing each
    /// entry's memory right after its write and yielding between entries so waiting requests can
    /// acquire the model lock without waiting behind multiple SSD writes.
    ///
    /// `stopPendingWrites` ends the writes and leaves the other entries to `persist`. `dropPendingWrites` also drops those entries.
    func writePendingToDisk(
        stopPendingWrites: @escaping @Sendable () -> Bool, dropPendingWrites: @escaping @Sendable () -> Bool
    ) async {
        guard cache.disk != nil else { return }
        let started: ContinuousClock.Instant = .now
        var written = 0
        while true {
            let wroteOne = await withExclusiveTurn {
                cache.writeNextPending(stoppingWhen: dropPendingWrites, pausingWhen: stopPendingWrites)
            }
            guard wroteOne else { break }
            written += 1
            await Task.yield()
        }
        if written > 0 {
            log(
                String(
                    format: "wrote %d prompt caches to disk in %.1f s", written,
                    started.duration(to: .now).secondsDouble),
                category: .cache)
        }
    }

    /// Gives the loaded model the cache sizes of `configuration`, after the running request. Returns the updated `MemoryFacts`, whether the disk cache is on, and which sizes are now in use. Returns nil and changes nothing once `isUnloading` is true.
    ///
    /// The disk cache changes first, so that entries that no longer fit in memory can move to it. When it cannot open, the memory does not get smaller, because those entries would be lost.
    func applyCacheSizes(
        of configuration: Configuration, isUnloading: @escaping @Sendable () -> Bool
    ) async -> (facts: MemoryFacts, hasDiskCache: Bool, applied: AppliedCacheSizes)? {
        await withExclusiveTurn {
            // The unload can have started while this waited, and the limits of MLX then belong to the next model.
            guard !isUnloading() else { return nil }
            var applied = AppliedCacheSizes(memory: true, disk: true)
            let budget = configuration.memoryCache.bytes
            let limit = configuration.diskCache.bytes
            if limit == 0 {
                if let disk = cache.disk { closedDiskIOStats.add(disk.takeIOStats()) }
                cache.changeDisk(to: nil)
            } else if let disk = cache.disk {
                if disk.limit != limit { disk.changeLimit(to: limit) }
            } else {
                do {
                    let disk = try await Engine.openDiskCache(
                        configuration, fingerprint: diskCacheFingerprint, container: container,
                        effectiveKVBits: kvBits)
                    cache.changeDisk(to: disk)
                } catch {
                    applied.disk = false
                    applied.memory = budget >= cache.budget
                    // Without the fingerprint of the loaded files, no reload can open the disk cache of this model.
                    let remedy =
                        diskCacheFingerprint == nil ? "the model must load again first" : "the next reload tries again"
                    let kept = applied.memory ? "" : ", and memory_cache does not get smaller until then"
                    log("could not turn the disk cache on, \(remedy)\(kept): \(error)", category: .cache)
                }
            }
            if applied.memory, cache.budget != budget {
                cache.changeBudget(to: budget)
                memoryGovernor.changeCacheBudget(to: budget)
                // Before the warm-up has measured the model, the size of the pool would be a guess.
                if memoryGovernor.residentModelBytes > 0 { memoryGovernor.applyBufferCacheLimit(to: settings) }
            }
            return (memoryGovernor.facts(from: cache), cache.disk != nil, applied)
        }
    }

    /// Drains accumulated disk cache read and write byte counts split by kind from the underlying `DiskCache`.
    func takeDiskIOStats() -> DiskIOStats {
        var stats = closedDiskIOStats
        closedDiskIOStats = DiskIOStats()
        if let disk = cache.disk { stats.add(disk.takeIOStats()) }
        return stats
    }

    /// Moves every cached prompt out of memory (used by calibration and tests).
    func releaseCaches() async -> MemoryFacts {
        await withExclusiveTurn {
            _ = cache.evictAll()
            return memoryGovernor.facts(from: cache)
        }
    }

    /// Runs a test closure inside the MLX serial executor with access to the model context,
    /// prompt cache, and optional MTP drafter so tests respect single-owner isolation too.
    func performForTesting<T: Sendable>(
        _ body: @escaping @Sendable (ModelContext, PromptCache, (any ResumableMTPDrafterModel)?) throws -> T
    ) async throws -> T {
        try await withExclusiveTurn {
            let cache = self.cache
            let drafter = self.drafter
            let box = NonSendableClosureBox<ModelContext, T> { context in
                try body(context, cache, drafter)
            }
            return try await container.perform { context in
                try box.run(context)
            }
        }
    }
}

/// Transfers a newly loaded drafter reference out of `MTPDrafterContainer.perform` during
/// `EngineActor.build` before `EngineActor` assumes exclusive ownership.
private final class DrafterExtractionBox: @unchecked Sendable {
    var model: (any ResumableMTPDrafterModel)?
}

/// Public facade over `EngineActor`, managing lock-free stop flags, keep-warm scheduling, and
/// pre-admission `MemoryFacts` snapshots while keeping all MLX state strictly inside `EngineActor`.
public final class Engine: Sendable {
    /// Coordinates stopping the running request and cancelling an active chunked prefill without locks on the model.
    private struct StopState {
        var requested = false
        var reason: EngineStopReason? = nil
        var stopPendingWrites = false
        var isUnloading = false
        var cancelPrefill: (@Sendable () -> Void)? = nil
    }

    let runtime: EngineActor
    public let renderer: PromptRenderer
    let sampling: SamplingDefaults
    let prefillStepSize: Int
    /// Bytes of lookup tables that stay in the checkpoint file rather than GPU memory.
    public let backedTableBytes: Int
    /// Whether this engine has an active disk cache. A reload can turn it on and off.
    public var hasDiskCache: Bool { diskCacheIsOn.withLockedValue { $0 } }
    private let diskCacheIsOn: NIOLockedValueBox<Bool>
    /// Whether this engine loaded a compatible MTP drafter.
    public let hasDrafter: Bool
    /// Effective KV cache quantization bit width (`8` when enabled and supported by the loaded model, else `nil`).
    public let kvBits: Int?
    /// Tracks stop requests (from critical memory pressure or a timed-out unload) and cancels any running prefill.
    private let stopState = NIOLockedValueBox(StopState())
    /// Lock-free snapshot of the memory governor's facts, copied out after each request and shed.
    let memoryFacts = NIOLockedValueBox(MemoryFacts())
    /// When the model last did work: the end of the load, or the start or end of a request.
    let lastActive = NIOLockedValueBox<ContinuousClock.Instant>(.now)
    /// The task that keeps the GPU awake between requests, cancelled with the engine.
    let keepWarmTask = NIOLockedValueBox<Task<Void, Never>?>(nil)
    /// One-shot background task compiling wide copy-verify widths after the first generation.
    let deferredWarmUpTask = NIOLockedValueBox<Task<Void, Never>?>(nil)
    /// The planned growth of the experts, cancelled by the next request and with the engine.
    let expertGrowthTask = NIOLockedValueBox<Task<Void, Never>?>(nil)
    /// When the experts may grow again after a memory pressure warning.
    let expertGrowthPause = NIOLockedValueBox<ContinuousClock.Instant?>(nil)
    /// Whether macOS asked for memory, and nothing has been freed for it yet.
    let reliefRequested = NIOLockedValueBox(false)
    /// Tells the server about the memory of the experts.
    let expertMemoryHandler = NIOLockedValueBox<(@Sendable (ExpertMemoryStatus?) -> Void)?>(nil)
    /// Whether the deferred wide verify warm-up has already been scheduled.
    let deferredWarmUpScheduled = NIOLockedValueBox(false)
    /// How long the engine must be idle before the deferred warm-up compiles one more verify width.
    /// An agent often sends its next request within a second of an answer, so that request goes first.
    static let wideVerifyIdleDelay: Duration = .seconds(1)
    /// How often the deferred warm-up checks whether the engine has become idle.
    static let wideVerifyIdleCheckInterval: Duration = .milliseconds(250)
    /// How often the GPU gets a tiny kernel while it is kept awake.
    static let keepWarmInterval: Duration = .milliseconds(500)
    /// How long after the last work the GPU is kept awake. Zero disables keep-warm ticks.
    let keepWarmWindow: Duration
    /// Whether keep-warm ticks may run while the Mac is powered by battery.
    let keepWarmOnBattery: Bool
    /// Power-source probe, injectable so tests can verify battery behavior deterministically.
    let isOnBattery: @Sendable () -> Bool

    /// Initializes an engine facade wrapping a constructed `EngineActor`.
    init(
        runtime: EngineActor,
        renderer: PromptRenderer,
        sampling: SamplingDefaults,
        prefillStepSize: Int,
        backedTableBytes: Int = 0,
        hasDiskCache: Bool = false,
        hasDrafter: Bool = false,
        kvBits: Int? = nil,
        keepWarm: Duration = .seconds(300),
        keepWarmOnBattery: Bool = true,
        isOnBattery: @escaping @Sendable () -> Bool = Engine.isRunningOnBattery
    ) {
        self.runtime = runtime
        self.renderer = renderer
        self.sampling = sampling
        self.prefillStepSize = prefillStepSize
        self.backedTableBytes = backedTableBytes
        self.diskCacheIsOn = NIOLockedValueBox(hasDiskCache)
        self.hasDrafter = hasDrafter
        self.kvBits = kvBits
        self.keepWarmWindow = keepWarm
        self.keepWarmOnBattery = keepWarmOnBattery
        self.isOnBattery = isOnBattery
    }

    /// Convenience initializer for unit tests constructing an `Engine` from a `ModelContainer`.
    convenience init(
        container: ModelContainer,
        renderer: PromptRenderer,
        sampling: SamplingDefaults,
        prefillStepSize: Int,
        cacheBudget: Int,
        snapshotInterval: Int,
        residentTokenLimit: Int? = nil,
        disk: sending DiskCache? = nil,
        diskCacheFingerprint: String? = nil,
        mtpDrafts: Int = 1,
        copyDrafts: Bool = true,
        kvBits: Int? = nil,
        backedTableBytes: Int = 0,
        memoryGuard: MemoryGuard = .balanced,
        keepWarm: Duration = .seconds(300),
        keepWarmOnBattery: Bool = true,
        isOnBattery: @escaping @Sendable () -> Bool = Engine.isRunningOnBattery
    ) {
        let hasDiskCache = disk != nil
        let cache = PromptCache(budget: cacheBudget, disk: disk)
        let governor = EngineMemoryGovernor(
            backedTableBytes: backedTableBytes,
            cacheBudgetBytes: cacheBudget,
            residentTokenLimit: residentTokenLimit,
            memoryGuard: memoryGuard)
        let runtime = EngineActor(
            container: container,
            drafter: nil,
            cache: cache,
            memoryGovernor: governor,
            prefillStepSize: prefillStepSize,
            snapshotInterval: snapshotInterval,
            mtpDrafts: mtpDrafts,
            copyDrafts: copyDrafts,
            kvBits: kvBits,
            diskCacheFingerprint: diskCacheFingerprint)
        self.init(
            runtime: runtime,
            renderer: renderer,
            sampling: sampling,
            prefillStepSize: prefillStepSize,
            backedTableBytes: backedTableBytes,
            hasDiskCache: hasDiskCache,
            hasDrafter: false,
            kvBits: kvBits,
            keepWarm: keepWarm,
            keepWarmOnBattery: keepWarmOnBattery,
            isOnBattery: isOnBattery)
    }

    /// Stops the keep-warm and deferred warm-up tasks, so they do not outlive the model.
    deinit {
        stopKeepingWarm()
        cancelDeferredWarmUp()
        cancelExpertGrowth()
    }

    /// Writes prompt cache entries to the SSD, newest first, until `deadline` expires (or all
    /// entries when `deadline` is nil), after draining any in-flight background GPU warm-up tasks.
    public func persist(until deadline: ContinuousClock.Instant? = nil) async {
        await drainBackgroundTasks()
        await runtime.persist(until: deadline)
    }

    /// Moves the cold prompt caches out of memory, after the running request. With
    /// `includingLatest`, the most recent one leaves too. `reason` ends the log line.
    public func shed(includingLatest: Bool = false, reason: String? = nil) async -> Int {
        // Memory pressure stops keep-warm ticks so macOS can reclaim or unwire buffers freely.
        stopKeepingWarm()
        cancelExpertGrowth()
        defer { scheduleExpertGrowth() }
        let (count, facts) = await runtime.shed(
            includingLatest: includingLatest, reason: reason, stopPendingWrites: { self.shouldStopPendingWrites() })
        publish(facts)
        return count
    }

    /// Checks system memory headroom for `prompt` through `EngineMemoryGovernor`, shedding caches
    /// if needed and throwing `APIError.insufficientMemory` when the prompt still does not fit.
    public func checkMemory(for prompt: RenderedPrompt, key: String?) async throws {
        // A running growth would keep the request waiting. When no answer follows this check, the experts must still come back.
        cancelExpertGrowth()
        defer { scheduleExpertGrowth() }
        let (error, facts) = await runtime.checkSystemHeadroom(
            for: prompt, key: key, stopPendingWrites: { self.shouldStopPendingWrites() },
            isStopped: { self.isStopRequested })
        publish(facts)
        if let error { throw error }
    }

    /// Computes the cache reuse and memory plan for `prompt` without mutating cache state.
    public func memoryPlan(for prompt: RenderedPrompt, key: String?) async -> PromptCache.Plan {
        await runtime.memoryPlan(for: prompt, key: key)
    }

    /// Gives the loaded model the cache sizes of `configuration`, after the running request. Returns which sizes are now in use. Once the model is being unloaded, it returns nil and changes nothing.
    public func applyCacheSizes(of configuration: Configuration) async -> AppliedCacheSizes? {
        guard let change = await runtime.applyCacheSizes(of: configuration, isUnloading: { self.isUnloading })
        else { return nil }
        diskCacheIsOn.withLockedValue { $0 = change.hasDiskCache }
        publish(change.facts)
        return change.applied
    }

    /// Ends the changes that only make sense for a model that stays: keep-warm ticks and new cache sizes.
    public func beginUnload() {
        stopState.withLockedValue { $0.isUnloading = true }
        stopKeepingWarm()
    }

    /// Whether the model is leaving memory.
    var isUnloading: Bool { stopState.withLockedValue { $0.isUnloading } }

    /// Writes any evicted prompt cache entries that are queued for the SSD.
    public func writePendingToDisk() async {
        await runtime.writePendingToDisk(
            stopPendingWrites: { self.shouldStopPendingWrites() }, dropPendingWrites: { self.isStoppingForPressure })
    }

    /// Drains accumulated disk cache read and write byte counts split by kind since the previous call.
    public func takeDiskIOStats() async -> DiskIOStats {
        await runtime.takeDiskIOStats()
    }

    /// Moves every cached prompt out of memory, so the next request starts with the memory of
    /// a fresh daemon. Calibration needs this between tries, because each try fills the memory.
    public func releaseCaches() async {
        publish(await runtime.releaseCaches())
    }

    /// Flags the engine to stop the running request at the next prefill chunk or generated token.
    public func requestStop(reason: EngineStopReason = .memoryPressure) {
        stopKeepingWarm()
        cancelDeferredWarmUp()
        cancelExpertGrowth()
        let cancel = stopState.withLockedValue { state -> (@Sendable () -> Void)? in
            state.requested = true
            state.stopPendingWrites = true
            if state.reason == nil { state.reason = reason }
            return state.cancelPrefill
        }
        cancel?()
    }

    /// Asks background writes of cold prompt caches to end after their current entry so the
    /// daemon's stop path can write the newest entry first before its deadline.
    public func stopPendingWrites() {
        stopState.withLockedValue { $0.stopPendingWrites = true }
    }

    /// Whether a stop was requested for the running request.
    var isStopRequested: Bool {
        stopState.withLockedValue { $0.requested }
    }

    /// Whether the daemon stops under critical memory pressure. Only the latest prompt cache is then worth the time of a write.
    private var isStoppingForPressure: Bool {
        stopState.withLockedValue { $0.requested && $0.reason == .memoryPressure }
    }

    /// Whether background writes of cold prompt caches should stop before the next entry.
    private func shouldStopPendingWrites() -> Bool {
        stopState.withLockedValue { $0.requested || $0.stopPendingWrites }
    }

    /// The API error matching an active stop request, or nil when the engine is not stopping.
    private func stopAPIError() -> APIError? {
        stopState.withLockedValue { state in
            guard state.requested else { return nil }
            return state.reason == .shuttingDown ? .shuttingDown : .memoryPressure
        }
    }

    /// Reads the prompt and generates until a stop token or maxTokens.
    ///
    /// The prompt cache supplies the start of the prompt that an earlier request
    /// has read. The rest is read in parts that end at a snapshot point, where the cache
    /// copies the layers that cannot be cut back. Some models also keep their state at the
    /// points inside a part. Then the token iterator reads the last part and generates. Cancelling the calling task stops the work between
    /// prefill chunks or between tokens. The events arrive in order through onEvent.
    public func generate(
        prompt: RenderedPrompt, request: ChatRequest, maxTokens: Int,
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async throws -> GenerationSummary {
        let parameters = sampling.parameters(
            for: request, maxTokens: maxTokens, prefillStepSize: prefillStepSize, kvBits: kvBits)
        let parserTools =
            renderer.family.toolParserRejectsMissingNullableArguments
            ? request.tools.map(Self.toolsAllowingMissingNullableArguments) : request.tools
        let tools = parserTools?.compactMap { $0.plainValue as? [String: any Sendable] }
        stopKeepingWarm()
        cancelExpertGrowth()
        lastActive.withLockedValue { $0 = .now }
        // A long request counts as work until its end, not only from its start. Restart keep-warm
        // once the request finishes, re-checking battery state unless the engine is stopping.
        defer {
            lastActive.withLockedValue { $0 = .now }
            if !isStopRequested {
                startKeepingWarm()
                scheduleExpertGrowth(hasAnswered: true)
            }
        }

        let stopHooks = EngineStopHooks(
            isStopRequested: { self.isStopRequested },
            stopAPIError: { self.stopAPIError() },
            registerPrefillCancel: { cancel in
                self.stopState.withLockedValue { state in
                    if state.requested { return true }
                    state.cancelPrefill = cancel
                    return false
                }
            },
            clearPrefillCancel: {
                self.stopState.withLockedValue { $0.cancelPrefill = nil }
            },
            takeReliefRequest: { self.takeReliefRequest() })

        // The handler is task-local, so it covers the prompt and the token loop. Other MLX work
        // keeps the default, which ends the process, because an error there means the daemon is broken.
        let failure = MLXFailure()
        let summary: GenerationSummary
        do {
            let record: @Sendable (String) -> Void = { failure.record($0) }
            summary = try await withErrorHandler(record) {
                try await self.runtime.generate(
                    prompt: prompt, request: request, maxTokens: maxTokens, parameters: parameters, tools: tools,
                    failure: failure, stopChecks: stopHooks,
                    onFactsUpdated: { facts in self.publish(facts) },
                    onExpertsChanged: { facts in self.publishExperts(of: facts) },
                    onEvent: onEvent)
            }
            // The cache entry is evaluated after the last token, so an error can first show there.
            try failure.check(promptTokens: prompt.tokens.count)
        } catch {
            // The loops stop with a cancellation or with the failure itself, and the client gets the MLX error.
            guard let message = failure.message else { throw error }
            log("request failed in MLX: \(message)")
            throw MLXFailure.apiError(message, promptTokens: prompt.tokens.count)
        }
        if hasDrafter && !isStopRequested {
            scheduleDeferredWideVerifyWarmUp()
        }
        return summary
    }

    /// Runs a test closure inside `EngineActor` with access to the model context, cache, and drafter.
    func performForTesting<T: Sendable>(
        _ body: @escaping @Sendable (ModelContext, PromptCache, (any ResumableMTPDrafterModel)?) throws -> T
    ) async throws -> T {
        try await runtime.performForTesting(body)
    }
}
