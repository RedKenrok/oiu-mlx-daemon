import Foundation
import MLX
import MLXLMCommon
import OIUConfig
import OIUPrompt
import OIUProtocol

/// Which of the two new cache sizes an engine uses after a reload.
public struct AppliedCacheSizes: Equatable, Sendable {
    /// Whether the cache in memory has its new size.
    public var memory: Bool
    /// Whether the disk cache has its new size.
    public var disk: Bool
}

/// Minimal interface an engine provides to ModelHost so lifecycle, memory limits, stop flags,
/// and tracked disk writes can be tested with a fake engine loader.
public protocol HostedEngine: AnyObject, Sendable {
    var backedTableBytes: Int { get }
    var hasDiskCache: Bool { get }
    var renderer: PromptRenderer { get }
    /// The facts the memory check before admission reads. It must not wait for the model lock.
    var currentMemoryFacts: MemoryFacts { get }
    func memoryPlan(for prompt: RenderedPrompt, key: String?) async -> PromptCache.Plan
    func checkMemory(for prompt: RenderedPrompt, key: String?, memoryGuard: MemoryGuard) async throws
    func generate(
        prompt: RenderedPrompt, request: ChatRequest, maxTokens: Int,
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async throws -> GenerationSummary
    func requestStop(reason: EngineStopReason)
    func stopPendingWrites()
    /// Tells the engine that the model is leaving memory, before its caches are written. It stops keep-warm ticks, and new cache sizes no longer apply.
    func beginUnload()
    func persist(until deadline: ContinuousClock.Instant?) async
    func shed(includingLatest: Bool, reason: String?) async -> Int
    /// Asks for memory without waiting. The running request frees it between two of its steps.
    func requestRelief()
    /// Frees memory of the experts after `requestRelief`, unless a running request did so already.
    func shrinkExperts() async
    func observeExpertMemory(_ handler: @escaping @Sendable (ExpertMemoryStatus?) -> Void)
    func writePendingToDisk() async
    /// Changes the sizes of the prompt caches in memory and on disk to those of `configuration`, after the running request. Returns which sizes are now in use. After `beginUnload`, it returns nil and changes nothing.
    func applyCacheSizes(of configuration: Configuration) async -> AppliedCacheSizes?
    func takeDiskIOStats() async -> DiskIOStats
}

extension HostedEngine {
    /// Default for engines that free no memory during a request.
    public func requestRelief() {}
    /// Default for engines whose experts never leave memory.
    public func shrinkExperts() async {}
    /// Default for engines whose experts never leave memory.
    public func observeExpertMemory(_ handler: @escaping @Sendable (ExpertMemoryStatus?) -> Void) { handler(nil) }
    /// Default for engines without prompt caches.
    public func applyCacheSizes(of configuration: Configuration) async -> AppliedCacheSizes? {
        AppliedCacheSizes(memory: true, disk: true)
    }
    /// Default disk byte counter drain for engines without a disk cache.
    public func takeDiskIOStats() async -> DiskIOStats { DiskIOStats() }
    /// Default exact memory check for test doubles using `memoryPlan` and `shed`.
    public func checkMemory(for prompt: RenderedPrompt, key: String?, memoryGuard: MemoryGuard) async throws {
        for attempt in 0..<3 {
            let plan = await memoryPlan(for: prompt, key: key)
            guard let bytesPerToken = plan.bytesPerToken else { return }
            guard let available = MemoryBudget.availableBytes(memoryGuard: memoryGuard) else { return }
            let neededBytes = plan.newTokens * bytesPerToken + plan.extraBytes
            if MemoryBudget.fits(neededBytes: neededBytes, available: available) { return }
            let reusesTheLatest = plan.decision == .hit || plan.decision == .branch
            if attempt == 0 || (attempt == 1 && !reusesTheLatest) {
                let reason = String(
                    format: "to fit a request (needed %.1f GB, available %.1f GB)",
                    Double(neededBytes + MemoryBudget.margin) / 1e9, Double(available) / 1e9)
                _ = await shed(includingLatest: attempt == 1, reason: reason)
                continue
            }
            throw APIError.insufficientMemory(
                neededMB: (neededBytes + MemoryBudget.margin) >> 20, availableMB: available >> 20)
        }
    }
}

/// Conforms Engine to HostedEngine for ModelHost lifecycle management.
extension Engine: HostedEngine {
    /// A copy of the facts, taken without the model lock.
    public var currentMemoryFacts: MemoryFacts { memoryFacts.withLockedValue { $0 } }

    /// Runs the exact memory check inside `EngineActor` through `EngineMemoryGovernor`.
    public func checkMemory(for prompt: RenderedPrompt, key: String?, memoryGuard: MemoryGuard) async throws {
        try await checkMemory(for: prompt, key: key)
    }
}

/// Keep only one set of weights. The scheduler grants exclusive access before generation or a switch.
public actor ModelHost {
    public typealias EngineLoader = @Sendable (Configuration, PromptRenderer?, Int) async throws -> any HostedEngine
    public typealias EmbeddingLoader = @Sendable (Configuration) async throws -> any HostedEmbeddingEngine
    /// Default time allowed for disk cache writes when switching away from a loaded model.
    public static let defaultSwitchWriteBudget: Duration = .seconds(15)

    private var current: (any HostedEngine)?
    private var expertMemoryHandler: (@Sendable (ExpertMemoryStatus?) -> Void)?
    /// Gets the bytes that `persist` wrote.
    private var diskIOHandler: (@Sendable (DiskIOStats) -> Void)?
    /// The name of the loaded chat model for people. A name can move to another checkpoint while the daemon runs, so every comparison uses the path of the checkpoint instead.
    private var identifier: String?
    private var loadedConfiguration: Configuration?
    /// The models as the last reload left them. A request can bring older settings, when it started before that reload.
    private var reloadedCatalog: ModelCatalog?
    /// One embedding model may stay co-resident alongside the chat model when memory allows.
    private var currentEmbedding: (any HostedEmbeddingEngine)?
    private var embeddingIdentifier: String?
    private var embeddingConfiguration: Configuration?
    private var embeddingLastActive: ContinuousClock.Instant?
    /// The renderer of a model that waits for its turn, with the path of its checkpoint.
    private var prepared: (path: String, renderer: PromptRenderer)?
    /// The renderers that are still loading, by the path of the checkpoint.
    private var loading: [String: Task<PromptRenderer, Error>] = [:]
    /// Sole owner of process-wide MLX limits (`Memory.memoryLimit`, `Memory.cacheLimit`, wired ticket).
    private let mlxSettings: MLXProcessSettings
    private let engineLoader: EngineLoader
    private let embeddingLoader: EmbeddingLoader
    private let availableMemoryBytes: @Sendable (MemoryGuard) -> Int?
    private let switchWriteBudget: Duration
    /// Set under critical memory pressure or a cut-short stop so a load in progress stops before serving a request.
    private var stopReason: EngineStopReason?
    /// Tracks the background SSD write of evicted caches so unloads and exits wait for it.
    private var pendingDiskWriteTask: Task<Void, Never>?
    /// The last change of the cache sizes. Changes run one after another, and an unload waits for them.
    private var cacheSizeChange: Task<Void, Never>?

    /// Creates a ModelHost backed by `MLXProcessSettings.shared`, `Engine.load`, and `EmbeddingEngine.load`.
    public init(
        mlxSettings: MLXProcessSettings = .shared,
        switchWriteBudget: Duration = ModelHost.defaultSwitchWriteBudget,
        engineLoader: EngineLoader? = nil,
        embeddingLoader: EmbeddingLoader? = nil,
        availableMemoryBytes: (@Sendable (MemoryGuard) -> Int?)? = nil
    ) {
        self.mlxSettings = mlxSettings
        self.switchWriteBudget = switchWriteBudget
        self.engineLoader =
            engineLoader ?? { configuration, renderer, _ in
                try await Engine.load(configuration, renderer: renderer, settings: mlxSettings)
            }
        self.embeddingLoader =
            embeddingLoader ?? { configuration in
                try await EmbeddingEngine.load(configuration)
            }
        self.availableMemoryBytes = availableMemoryBytes ?? { MemoryBudget.availableBytes(memoryGuard: $0) }
    }

    /// Creates a ModelHost with injectable process-limit hooks for unit tests.
    public init(
        readMemoryLimit: @escaping @Sendable () -> Int = { Memory.memoryLimit },
        writeMemoryLimit: @escaping @Sendable (Int) -> Void = { Memory.memoryLimit = $0 },
        clearMLXCache: @escaping @Sendable () -> Void = { Memory.clearCache() },
        resetBufferCacheLimit: (@Sendable () -> Void)? = nil,
        releaseWiredBuffers: (@Sendable () async -> Void)? = nil,
        switchWriteBudget: Duration = ModelHost.defaultSwitchWriteBudget,
        engineLoader: @escaping EngineLoader,
        embeddingLoader: EmbeddingLoader? = nil,
        availableMemoryBytes: (@Sendable (MemoryGuard) -> Int?)? = nil
    ) {
        let settings = MLXProcessSettings(
            readMemoryLimit: readMemoryLimit,
            readBufferCacheLimit: { 0 },
            writeMemoryLimit: writeMemoryLimit,
            writeBufferCacheLimit: { _ in resetBufferCacheLimit?() },
            clearCache: clearMLXCache,
            releaseWired: releaseWiredBuffers)
        self.mlxSettings = settings
        self.switchWriteBudget = switchWriteBudget
        self.engineLoader = engineLoader
        self.embeddingLoader =
            embeddingLoader ?? { configuration in
                try await EmbeddingEngine.load(configuration)
            }
        self.availableMemoryBytes = availableMemoryBytes ?? { MemoryBudget.availableBytes(memoryGuard: $0) }
    }

    /// The chat model that is loaded now, for `oiu status` and `/health`.
    public var loadedModel: String? { identifier }

    /// The embedding model that is loaded now, if any.
    public var loadedEmbeddingModel: String? { embeddingIdentifier }

    /// Whether the checkpoint of `model` is the loaded chat model, also when it was loaded under another name.
    public func hasLoaded(_ model: Configuration) -> Bool { engine(for: model) != nil }

    /// Whether the checkpoint of `model` is the loaded embedding model, also when it was loaded under another name.
    public func hasLoadedEmbedding(_ model: Configuration) -> Bool {
        currentEmbedding != nil && embeddingConfiguration?.model == model.model
    }

    /// The loaded engine when it runs the checkpoint of `model`, or nil otherwise.
    private func engine(for model: Configuration) -> (any HostedEngine)? {
        loadedConfiguration?.model == model.model ? current : nil
    }

    /// True when either a chat model or an embedding model currently holds weights in memory.
    public var hasAnyLoadedModel: Bool { current != nil || currentEmbedding != nil }

    /// The idle duration before the currently loaded model(s) should unload, or nil when none is loaded
    /// or `unload_after` is 0.
    public func loadedModelIdleDuration(override: Duration? = nil) -> Duration? {
        guard current != nil || currentEmbedding != nil else { return nil }
        if let override { return override > .zero ? override : nil }
        let chatTime = current != nil ? loadedConfiguration?.unloadAfter : nil
        let embeddingTime = currentEmbedding != nil ? embeddingConfiguration?.unloadAfter : nil
        return [chatTime, embeddingTime].compactMap { $0 }.filter { $0 > .zero }.min()?.duration
    }

    /// Produces a safe, non-sensitive summary of a model load error for `daemon.json` and `oiu status`.
    public static func safeLoadErrorMessage(_ error: Error) -> String {
        if let configError = error as? ConfigurationError { return configError.message }
        if let apiError = error as? APIError { return apiError.message }
        if let factoryError = error as? ModelFactoryError, let reason = factoryError.errorDescription {
            return "model load failed: \(reason)"
        }
        return "model load failed (\(type(of: error)))"
    }

    /// Puts MLX's limits back to where the daemon started, before a load and after a failed one.
    private func restoreLimits() async {
        await mlxSettings.resetForModelSwitch()
    }

    /// Preparing a waiting request must never evict a running model.
    public func renderer(for model: Configuration) async throws -> PromptRenderer {
        if let engine = engine(for: model) { return engine.renderer }
        if let prepared, prepared.path == model.model { return prepared.renderer }
        // Parallel clients often request the same new model before its tokenizer has finished loading.
        if let pending = loading[model.model] { return try await pending.value }
        let pending = Task {
            let directory = URL(fileURLWithPath: model.model)
            let cacheDirectory = URL(fileURLWithPath: model.cacheDirectory)
            let upstream = try await TiktokenTokenizer.load(from: directory, cacheDirectory: cacheDirectory)
            let tokenizer = UpstreamPromptTokenizer(upstream: upstream)
            return try PromptRenderer(
                modelDirectory: directory, tokenizer: tokenizer, chatTemplate: model.chatTemplate,
                modelName: model.resolvedModelID, settingsName: model.settingsName, cacheDirectory: cacheDirectory)
        }
        loading[model.model] = pending
        defer { loading[model.model] = nil }
        let renderer = try await pending.value
        prepared = (model.model, renderer)
        return renderer
    }

    /// Only the request holding the scheduler reservation may replace the engine.
    public func loadHosted(for model: Configuration) async throws -> any HostedEngine {
        try Task.checkCancellation()
        if let reason = stopReason { throw reason == .shuttingDown ? APIError.shuttingDown : APIError.memoryPressure }
        if let engine = engine(for: model) {
            identifier = model.resolvedModelID
            return engine
        }
        if current != nil { await unloadChatModelOnly(until: .now.advanced(by: switchWriteBudget)) }
        try Task.checkCancellation()
        if let reason = stopReason { throw reason == .shuttingDown ? APIError.shuttingDown : APIError.memoryPressure }
        let started: ContinuousClock.Instant = .now
        let renderer = prepared?.path == model.model ? prepared?.renderer : nil
        let baseline = mlxSettings.baselineMemoryLimit
        let loaded: any HostedEngine
        do {
            loaded = try await engineLoader(model, renderer, baseline)
        } catch {
            await restoreLimits()
            throw error
        }
        if let reason = stopReason {
            loaded.requestStop(reason: reason)
            await restoreLimits()
            throw reason == .shuttingDown ? APIError.shuttingDown : APIError.memoryPressure
        }
        await mlxSettings.applyBackedTablesLimit(backedTableBytes: loaded.backedTableBytes)
        if prepared?.path == model.model { prepared = nil }
        identifier = model.resolvedModelID
        loadedConfiguration = model
        current = loaded
        if let expertMemoryHandler { loaded.observeExpertMemory(expertMemoryHandler) }
        log(
            String(format: "model loaded in %.1f s", started.duration(to: .now).secondsDouble)
                + " (\(model.resolvedModelID))")
        await changeCacheSizes()
        return loaded
    }

    /// Gives the loaded model the cache sizes of `catalog`, which a reload just read. It waits for the running request. When the sizes differ, `onStart` runs before the change, and `onFinish` after the conversations that no longer fit in memory are written. `onFinish` gets the bytes that the disk cache read and wrote since they were last counted.
    public func applyCacheSizes(
        of catalog: ModelCatalog,
        onStart: (@Sendable () -> Void)? = nil,
        onFinish: (@Sendable (DiskIOStats) -> Void)? = nil
    ) async {
        reloadedCatalog = catalog
        await changeCacheSizes(onStart: onStart, onFinish: onFinish)
    }

    /// Applies the cache sizes of the last reload after the changes that still run. Otherwise a second reload compares its sizes with those from before the first.
    private func changeCacheSizes(
        onStart: (@Sendable () -> Void)? = nil, onFinish: (@Sendable (DiskIOStats) -> Void)? = nil
    ) async {
        let previous = cacheSizeChange
        let change = Task {
            await previous?.value
            await applyReloadedCacheSizes(onStart: onStart, onFinish: onFinish)
        }
        cacheSizeChange = change
        await change.value
    }

    /// Applies the cache sizes of the last reload when the loaded model has others.
    private func applyReloadedCacheSizes(
        onStart: (@Sendable () -> Void)?, onFinish: (@Sendable (DiskIOStats) -> Void)?
    ) async {
        guard let engine = current, var model = loadedConfiguration,
            let reloaded = reloadedCatalog?.models.first(where: { $0.model == model.model }),
            (reloaded.memoryCache, reloaded.diskCache) != (model.memoryCache, model.diskCache)
        else { return }
        model.memoryCache = reloaded.memoryCache
        model.diskCache = reloaded.diskCache
        // Before the change, because conversations that it moves out of memory wait for their write from that moment.
        onStart?()
        guard let applied = await engine.applyCacheSizes(of: model), engine === current else {
            onFinish?(DiskIOStats())
            return
        }
        // With an old size, the next reload still sees a difference and tries again.
        if applied.memory { loadedConfiguration?.memoryCache = model.memoryCache }
        if applied.disk { loadedConfiguration?.diskCache = model.diskCache }
        // Also without a disk cache, because the one that was just turned off can have bytes that are not counted yet.
        startPendingDiskWrite(for: engine, onFinish: onFinish)
    }

    /// Loads or reuses one embedding model under the scheduler reservation.
    ///
    /// Keeps the loaded chat model co-resident when available memory covers the embedding weights plus
    /// margin; otherwise unloads the chat model first just like a regular model switch.
    public func loadEmbedding(for model: Configuration) async throws -> any HostedEmbeddingEngine {
        try Task.checkCancellation()
        if let reason = stopReason { throw reason == .shuttingDown ? APIError.shuttingDown : APIError.memoryPressure }
        if let currentEmbedding, hasLoadedEmbedding(model) {
            embeddingIdentifier = model.resolvedModelID
            embeddingLastActive = .now
            return currentEmbedding
        }
        // Replace any previously loaded embedding model first.
        if currentEmbedding != nil {
            currentEmbedding = nil
            embeddingIdentifier = nil
            embeddingConfiguration = nil
            embeddingLastActive = nil
            await mlxSettings.clearBufferCache()
        }
        // Check whether the embedding model fits next to a loaded chat model.
        if current != nil {
            let estimatedWeightBytes = EmbeddingEngine.estimateWeightBytes(
                in: URL(fileURLWithPath: model.model))
            if let available = availableMemoryBytes(model.memoryGuard),
                !MemoryBudget.fits(neededBytes: estimatedWeightBytes, available: available)
            {
                await unloadChatModelOnly(until: ContinuousClock.now.advanced(by: switchWriteBudget))
            }
        }
        try Task.checkCancellation()
        if let reason = stopReason { throw reason == .shuttingDown ? APIError.shuttingDown : APIError.memoryPressure }
        let started: ContinuousClock.Instant = .now
        let loaded = try await embeddingLoader(model)
        if let reason = stopReason {
            throw reason == .shuttingDown ? APIError.shuttingDown : APIError.memoryPressure
        }
        embeddingIdentifier = model.resolvedModelID
        embeddingConfiguration = model
        currentEmbedding = loaded
        embeddingLastActive = .now
        log(
            String(format: "embedding model loaded in %.1f s", started.duration(to: .now).secondsDouble)
                + " (\(model.resolvedModelID))")
        return loaded
    }

    /// Unloads only the chat model (leaving any co-resident embedding model intact) when switching away.
    private func unloadChatModelOnly(until deadline: ContinuousClock.Instant) async {
        await releaseChatModel(until: deadline)
        await restoreLimits()
    }

    /// Writes the prompt caches of the chat model until `deadline` and lets go of the model. The caller restores the limits of MLX.
    private func releaseChatModel(until deadline: ContinuousClock.Instant) async {
        guard let engine = current else { return }
        engine.beginUnload()
        // A change that already runs must end first, because it can set a limit of MLX.
        await cacheSizeChange?.value
        await persist(until: deadline)
        current = nil
        identifier = nil
        loadedConfiguration = nil
        // A change that came during the write changes nothing, but holds the engine until it ends. A later one finds no model. No change waits for an unload, so this cannot block for ever.
        await cacheSizeChange?.value
        // A background read of a file-backed table keeps the table mapped until the read
        // ends. Waiting for it means the next model loads without the old table in memory.
        await waitForPagePrefetchesIfAvailable()
    }

    /// Persists prompt caches and drops all loaded models (chat and embedding) so weights and wired
    /// buffers return to macOS. Must only be called while holding the scheduler slot.
    @discardableResult
    public func unload(until deadline: ContinuousClock.Instant? = nil) async -> String? {
        let hadChat = identifier
        let hadEmbedding = embeddingIdentifier
        // A renderer keeps the text of recent conversations, so it goes away as well.
        prepared = nil
        guard hadChat != nil || hadEmbedding != nil else { return nil }
        await releaseChatModel(until: deadline ?? .now.advanced(by: switchWriteBudget))
        if currentEmbedding != nil {
            currentEmbedding = nil
            embeddingIdentifier = nil
            embeddingConfiguration = nil
            embeddingLastActive = nil
        }
        await mlxSettings.releaseAllForUnload()
        return hadChat ?? hadEmbedding
    }

    /// Schedules a tracked SSD write for evicted prompt caches after a request completes. `onFinish` gets the bytes that the disk cache read and wrote since they were last counted.
    public func schedulePendingDiskWrite(
        for hosted: any HostedEngine,
        onStart: (@Sendable () -> Void)? = nil,
        onFinish: (@Sendable (DiskIOStats) -> Void)? = nil
    ) {
        guard hosted.hasDiskCache else { return }
        onStart?()
        startPendingDiskWrite(for: hosted, onFinish: onFinish)
    }

    /// Starts the write of `schedulePendingDiskWrite`, after the writes that still run.
    private func startPendingDiskWrite(
        for hosted: any HostedEngine, onFinish: (@Sendable (DiskIOStats) -> Void)?
    ) {
        let previous = pendingDiskWriteTask
        pendingDiskWriteTask = Task {
            await previous?.value
            await hosted.writePendingToDisk()
            if let onFinish { onFinish(await hosted.takeDiskIOStats()) }
        }
    }

    /// Waits for any in-flight background SSD write to finish and clears its reference.
    public func waitForPendingDiskWrite() async {
        let task = pendingDiskWriteTask
        pendingDiskWriteTask = nil
        await task?.value
    }

    /// Asks any in-flight background write of cold prompt caches to finish its current entry and stop.
    public func stopPendingDiskWrites() {
        current?.stopPendingWrites()
    }

    /// Calls `handler` with the bytes that the disk cache read and wrote, each time the prompt caches are written for an unload, a model switch or a stop.
    public func observeDiskIO(_ handler: @escaping @Sendable (DiskIOStats) -> Void) {
        diskIOHandler = handler
    }

    /// Writes the loaded model's prompt caches to the SSD, newest first, until `deadline` expires.
    public func persist(until deadline: ContinuousClock.Instant? = nil) async {
        current?.stopPendingWrites()
        await waitForPendingDiskWrite()
        guard let engine = current else { return }
        await engine.persist(until: deadline)
        diskIOHandler?(await engine.takeDiskIOStats())
    }

    /// Under a memory warning, keep only the prompt cache the next request most likely needs.
    public func shed(includingLatest: Bool = false, reason: String? = nil) async -> Int {
        await current?.shed(includingLatest: includingLatest, reason: reason) ?? 0
    }

    /// Under a memory pressure warning, asks the running request to free memory. It does not wait, so a second warning during a long answer frees more. Call `relievePressure` after it.
    public func requestRelief() { current?.requestRelief() }

    /// Finishes `requestRelief` once no request runs: moves the cold prompt caches out of memory and then frees memory of the experts.
    public func relievePressure() async {
        let engine = current
        _ = await shed()
        // The model can have been unloaded while this waited for the running request.
        guard let engine, engine === current else { return }
        await engine.shrinkExperts()
    }

    /// Calls `handler` with the memory of the experts after each load and each change, or with nil when they never leave memory.
    public func observeExpertMemory(_ handler: @escaping @Sendable (ExpertMemoryStatus?) -> Void) {
        expertMemoryHandler = handler
        current?.observeExpertMemory(handler)
    }

    /// Under critical memory pressure or a cut-short stop, stop the running request and any load in progress.
    public func requestStop(reason: EngineStopReason = .memoryPressure) {
        if stopReason == nil { stopReason = reason }
        current?.requestStop(reason: reason)
    }

    /// Runs the exact memory check for `prompt` when `model` is currently loaded.
    public func checkMemory(for model: Configuration, prompt: RenderedPrompt, key: String?, memoryGuard: MemoryGuard)
        async throws
    {
        guard let engine = engine(for: model) else { return }
        try await engine.checkMemory(for: prompt, key: key, memoryGuard: memoryGuard)
    }

    /// Computes the cache reuse and memory plan for `prompt` when `model` is currently loaded.
    public func memoryPlan(for model: Configuration, prompt: RenderedPrompt, key: String?) async -> PromptCache.Plan? {
        guard let engine = engine(for: model) else { return nil }
        return await engine.memoryPlan(for: prompt, key: key)
    }

    /// Waits for any background n-gram page prefetch batch to finish before releasing a model,
    /// when built with the optional speed patches that add `waitForPagePrefetches()`.
    private func waitForPagePrefetchesIfAvailable() async {
        #if !OIU_REQUIRED_PATCHES_ONLY
            await Task.detached { waitForPagePrefetches() }.value
        #endif
    }

    /// The memory estimate inputs of the loaded model, or nil when another model is loaded.
    public func memoryFacts(for model: Configuration) -> MemoryFacts? {
        return engine(for: model)?.currentMemoryFacts
    }
}
