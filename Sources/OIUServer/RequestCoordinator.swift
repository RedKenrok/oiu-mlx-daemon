import Foundation
import NIOConcurrencyHelpers
import OIUConfig
import OIUEngine
import OIUPrompt
import OIUProtocol

/// Owns one generation or token-count request's lifecycle across preparation, queue admission,
/// model load, generation turn, and terminal cleanup so every exit path releases resources once
/// and a cancelled request can never start a model load after losing its place.
final class RequestCoordinator: Sendable {
    /// Terminal outcome of one admitted generation turn.
    enum Outcome: Sendable {
        /// The client disconnected or failed an outbound write before completion.
        case disconnected
        /// The generation turn finished with either a summary or an error.
        case finished(Result<GenerationSummary, Error>, queueSeconds: Double)
    }

    /// Validated and rendered request ready to enter the queue.
    struct PreparedGeneration: Sendable {
        let request: ChatRequest
        let model: Configuration
        let prompt: RenderedPrompt
        let maxTokens: Int
        let preparationSeconds: Double
    }

    /// Tracks mutable ownership flags for one admitted request so cleanup runs exactly once.
    private final class ActiveSlot: Sendable {
        private struct State {
            var waitingCounted = false
            var runningActive = false
            var activityClaimed = false
            var reservationReleased = false
            var reservation: Scheduler.Reservation?
        }

        private let state = NIOLockedValueBox(State())
        private let scheduler: Scheduler
        private let daemonState: DaemonState
        private let idleMonitor: IdleMonitor
        private let priorityController: ProcessPriorityController

        /// Creates a slot tracker bound to the server's scheduler, daemon state, and idle controllers.
        init(
            scheduler: Scheduler, daemonState: DaemonState, idleMonitor: IdleMonitor,
            priorityController: ProcessPriorityController
        ) {
            self.scheduler = scheduler
            self.daemonState = daemonState
            self.idleMonitor = idleMonitor
            self.priorityController = priorityController
        }

        /// Records an admitted reservation and claims queue, idle, and process-priority ownership.
        func claim(_ reservation: Scheduler.Reservation) {
            state.withLockedValue { slot in
                slot.reservation = reservation
                slot.waitingCounted = true
                slot.activityClaimed = true
            }
            daemonState.update { $0.waiting += 1 }
            idleMonitor.generationStarted()
            priorityController.workStarted()
        }

        /// Transitions from waiting in the queue to active execution.
        func markDequeued() {
            let shouldDecrement = state.withLockedValue { slot -> Bool in
                guard slot.waitingCounted else { return false }
                slot.waitingCounted = false
                return true
            }
            if shouldDecrement {
                daemonState.update { $0.waiting -= 1 }
            }
        }

        /// Marks the request as currently running on `modelIdentifier`.
        func markRunning(modelIdentifier: String, promptTokens: Int) {
            state.withLockedValue { $0.runningActive = true }
            daemonState.update {
                $0.running = DaemonState.Running(model: modelIdentifier, promptTokens: promptTokens)
            }
        }

        /// Releases every resource still owned by this request (running marker, waiting count,
        /// scheduler reservation, idle token, and priority token). Safe to call multiple times.
        func releaseAll() async {
            let release = state.withLockedValue {
                slot -> (
                    clearRunning: Bool, decrementWaiting: Bool, reservation: Scheduler.Reservation?,
                    finishActivity: Bool
                ) in
                let clearRunning = slot.runningActive
                let decrementWaiting = slot.waitingCounted
                let reservation = slot.reservationReleased ? nil : slot.reservation
                let finishActivity = slot.activityClaimed
                slot.runningActive = false
                slot.waitingCounted = false
                slot.reservationReleased = true
                slot.reservation = nil
                slot.activityClaimed = false
                return (clearRunning, decrementWaiting, reservation, finishActivity)
            }
            if release.clearRunning || release.decrementWaiting {
                daemonState.update { daemon in
                    if release.clearRunning { daemon.running = nil }
                    if release.decrementWaiting { daemon.waiting -= 1 }
                }
            }
            if let reservation = release.reservation {
                await scheduler.release(reservation)
            }
            if release.finishActivity {
                idleMonitor.generationFinished()
                priorityController.workFinished()
            }
        }
    }

    private let configuration: Configuration
    private let host: ModelHost
    private let scheduler: Scheduler
    private let preparationLimiter: PreparationLimiter
    private let preparationQueue: DispatchQueue
    private let state: DaemonState
    private let idleMonitor: IdleMonitor
    private let priorityController: ProcessPriorityController
    private let keepAliveInterval: Duration
    private let keepAlivePollInterval: Duration
    private let stoppingError: @Sendable () -> APIError?
    private let recordBody: @Sendable (Data) -> Void
    /// Gives the current catalog, after a new scan when something in the models directory changed. With `true`, it always scans.
    private let refreshCatalog: @Sendable (_ force: Bool) -> ModelCatalog
    private let refuseNeverFit: @Sendable (RenderedPrompt, Configuration) async throws -> Void
    private let checkExactMemory: @Sendable (RenderedPrompt, String?, Configuration) async throws -> Void

    /// Creates a request coordinator backed by the server's queues, model host, and memory checks.
    init(
        configuration: Configuration,
        host: ModelHost,
        scheduler: Scheduler,
        preparationLimiter: PreparationLimiter,
        preparationQueue: DispatchQueue,
        state: DaemonState,
        idleMonitor: IdleMonitor,
        priorityController: ProcessPriorityController,
        keepAliveInterval: Duration,
        keepAlivePollInterval: Duration,
        stoppingError: @escaping @Sendable () -> APIError?,
        recordBody: @escaping @Sendable (Data) -> Void,
        refreshCatalog: @escaping @Sendable (_ force: Bool) -> ModelCatalog,
        refuseNeverFit: @escaping @Sendable (RenderedPrompt, Configuration) async throws -> Void,
        checkExactMemory: @escaping @Sendable (RenderedPrompt, String?, Configuration) async throws -> Void
    ) {
        self.configuration = configuration
        self.host = host
        self.scheduler = scheduler
        self.preparationLimiter = preparationLimiter
        self.preparationQueue = preparationQueue
        self.state = state
        self.idleMonitor = idleMonitor
        self.priorityController = priorityController
        self.keepAliveInterval = keepAliveInterval
        self.keepAlivePollInterval = keepAlivePollInterval
        self.stoppingError = stoppingError
        self.recordBody = recordBody
        self.refreshCatalog = refreshCatalog
        self.refuseNeverFit = refuseNeverFit
        self.checkExactMemory = checkExactMemory
    }

    /// Finds the model that a request means with `modelName`. An unknown name always causes one new scan of the models directory.
    private func resolveModel(named modelName: String) throws -> (model: Configuration, catalog: ModelCatalog) {
        var catalog = refreshCatalog(false)
        // A name that is known to fit several models needs no scan. Otherwise each request with it would read the whole folder.
        if catalog.model(named: modelName) == nil, catalog.ambiguousNames[modelName] == nil {
            catalog = refreshCatalog(true)
        }
        if let selected = catalog.model(named: modelName) { return (selected, catalog) }
        if let names = catalog.ambiguousNames[modelName] {
            throw APIError.ambiguousModel(modelName, names: names)
        }
        throw catalog.models.isEmpty ? APIError.noModels : APIError.modelNotFound(modelName)
    }

    /// Counts rendered prompt tokens for `POST /v1/messages/count_tokens` without queueing or loading weights.
    func countTokens(body: Data, bodyLease: BodyBudgetLease?) async throws -> Int {
        let slots = PreparationLimiter.slots(forBodyBytes: body.count)
        do {
            let prompt: RenderedPrompt = try await preparationLimiter.withSlots(slots) {
                let parsedRequest = try await self.runOnPreparationQueue {
                    try AnthropicRequest.parse(body, requireMaxTokens: false)
                }
                let (selected, activeCatalog) = try self.resolveModel(named: parsedRequest.model)
                if activeCatalog.capabilities(for: selected).embeddings {
                    throw APIError.invalidRequest(
                        "Model \"\(selected.resolvedModelID)\" is an embedding model and only supports /v1/embeddings.")
                }
                let renderer = try await self.host.renderer(for: selected)
                return try await self.runOnPreparationQueue {
                    try renderer.render(parsedRequest)
                }
            }
            await bodyLease?.releaseAll()
            if prompt.segmentationFallback {
                state.update { $0.segmentationFallbacks += 1 }
            }
            return prompt.tokens.count
        } catch {
            await bodyLease?.releaseAll()
            throw error
        }
    }

    /// Prepares, admits, executes, and cleans up one generation request, returning the prepared
    /// prompt metadata and terminal outcome after all owned slots and reservations are released.
    func executeGeneration(
        body: Data,
        writer: ResponseWriter,
        parts: RequestPartsBox?,
        bodyLease: BodyBudgetLease?,
        format: APIFormat,
        received: ContinuousClock.Instant
    ) async throws -> (prepared: PreparedGeneration, response: any GenerationResponse, outcome: Outcome) {
        let slot = ActiveSlot(
            scheduler: scheduler, daemonState: state, idleMonitor: idleMonitor, priorityController: priorityController)

        let prepared: PreparedGeneration
        let reservation: Scheduler.Reservation
        let slots = PreparationLimiter.slots(forBodyBytes: body.count)
        do {
            let rendered: (ChatRequest, Configuration, RenderedPrompt) = try await preparationLimiter.withSlots(slots) {
                let parsedRequest: ChatRequest = try await self.runOnPreparationQueue {
                    switch format {
                    case .openAIChat:
                        return try ChatRequest.parse(body)
                    case .openAICompletions:
                        return try CompletionRequest.parse(body)
                    case .openAIResponses:
                        return try ResponsesRequest.parse(body)
                    case .anthropicMessages:
                        return try AnthropicRequest.parse(body, requireMaxTokens: true)
                    }
                }
                if self.configuration.recordRequests { self.recordBody(body) }
                let (selected, activeCatalog) = try self.resolveModel(named: parsedRequest.model)
                if activeCatalog.capabilities(for: selected).embeddings {
                    throw APIError.invalidRequest(
                        "Model \"\(selected.resolvedModelID)\" is an embedding model and only supports /v1/embeddings.")
                }
                let renderer = try await self.host.renderer(for: selected)
                let renderedPrompt = try await self.runOnPreparationQueue {
                    try renderer.render(parsedRequest)
                }
                return (parsedRequest, selected, renderedPrompt)
            }
            await bodyLease?.releaseAll()
            let (request, model, prompt) = rendered
            if prompt.segmentationFallback {
                state.update { $0.segmentationFallbacks += 1 }
            }
            guard prompt.tokens.count < model.contextWindow else {
                throw APIError.contextLengthExceeded(
                    promptTokens: prompt.tokens.count, contextWindow: model.contextWindow)
            }
            if let error = stoppingError() { throw error }
            try await refuseNeverFit(prompt, model)
            reservation = try await scheduler.admit()
            slot.claim(reservation)
            // Requests with an explicit limit keep it (clamped to the remaining context window);
            // requests without a limit use the model's `max_output_tokens` default.
            let room = model.contextWindow - prompt.tokens.count
            let maxTokens = min(request.maxTokens ?? model.maxOutputTokens, room)
            prepared = PreparedGeneration(
                request: request, model: model, prompt: prompt, maxTokens: maxTokens,
                preparationSeconds: received.duration(to: .now).secondsDouble)
        } catch {
            await bodyLease?.releaseAll()
            await slot.releaseAll()
            throw error
        }

        let response: any GenerationResponse =
            switch format {
            case .openAIChat:
                ChatResponse(
                    writer: writer, model: prepared.request.model, stream: prepared.request.stream,
                    includeUsage: prepared.request.includeUsage, includeLogprobs: prepared.request.logprobs)
            case .openAICompletions:
                CompletionResponse(
                    writer: writer, model: prepared.request.model, stream: prepared.request.stream,
                    includeUsage: prepared.request.includeUsage, includeLogprobs: prepared.request.logprobs)
            case .openAIResponses:
                OpenAIResponsesResponse(
                    writer: writer, model: prepared.request.model, stream: prepared.request.stream,
                    includeReasoningSummary: prepared.request.includeReasoningSummary,
                    includeLogprobs: prepared.request.logprobs)
            case .anthropicMessages:
                AnthropicResponse(
                    writer: writer, model: prepared.request.model, stream: prepared.request.stream,
                    promptTokens: prepared.prompt.tokens.count,
                    deferMessageStart: prepared.request.stream)
            }
        if prepared.request.stream { await response.start() }

        let outcome = await runTurn(
            prepared: prepared, reservation: reservation, slot: slot, writer: writer, parts: parts, response: response,
            format: format)
        await slot.releaseAll()
        return (prepared, response, outcome)
    }

    /// Races the queued generation turn against keep-alives, write failures, and client disconnects.
    private func runTurn(
        prepared: PreparedGeneration,
        reservation: Scheduler.Reservation,
        slot: ActiveSlot,
        writer: ResponseWriter,
        parts: RequestPartsBox?,
        response: any GenerationResponse,
        format: APIFormat
    ) async -> Outcome {
        await withTaskGroup(of: Outcome.self, returning: Outcome.self) { tasks in
            // The group cancels and joins the timer before any final response or disconnect.
            if prepared.request.stream {
                tasks.addTask {
                    await response.keepAlive(
                        interval: self.keepAliveInterval, pollInterval: self.keepAlivePollInterval)
                    return .disconnected
                }
            }
            // A stalled or broken outbound write cancels generation at once so the next request can start.
            tasks.addTask {
                for await _ in writer.failures {
                    return .disconnected
                }
                return .disconnected
            }
            // Reads the connection after the request. The stream ends when the
            // client closes it, which cancels the work at the next chunk or token.
            if let parts {
                tasks.addTask {
                    while (try? await parts.iterator.next()) != nil {}
                    return .disconnected
                }
            }
            tasks.addTask {
                await self.executeTurn(
                    prepared: prepared, reservation: reservation, slot: slot, response: response, format: format)
            }
            let first = await tasks.next() ?? .disconnected
            tasks.cancelAll()
            // When the client left first, the generation still reports how far it got.
            if case .disconnected = first {
                while let next = await tasks.next() {
                    if case .finished(.success(var summary), let queueSeconds) = next {
                        summary.finish = .cancelled
                        return .finished(.success(summary), queueSeconds: queueSeconds)
                    }
                }
            }
            return first
        }
    }

    /// Runs the single generation turn after waiting for its scheduler slot, with one cleanup path.
    private func executeTurn(
        prepared: PreparedGeneration,
        reservation: Scheduler.Reservation,
        slot: ActiveSlot,
        response: any GenerationResponse,
        format: APIFormat
    ) async -> Outcome {
        let queueSeconds: Double
        do {
            queueSeconds = try await reservation.wait()
        } catch {
            await slot.releaseAll()
            return .disconnected
        }
        slot.markDequeued()
        // A cancelled request or a request arriving during shutdown must never start a model load.
        if Task.isCancelled {
            await slot.releaseAll()
            return .disconnected
        }
        if let error = stoppingError() {
            await slot.releaseAll()
            return .finished(.failure(error), queueSeconds: queueSeconds)
        }
        let identifier = prepared.model.resolvedModelID
        slot.markRunning(modelIdentifier: identifier, promptTokens: prepared.prompt.tokens.count)
        let result: Result<GenerationSummary, Error>
        do {
            try Task.checkCancellation()
            try await checkExactMemory(prepared.prompt, prepared.request.promptCacheKey, prepared.model)
            try Task.checkCancellation()
            if let error = stoppingError() { throw error }
            let engine = try await loadModelForTurn(prepared.model, identifier: identifier)
            try Task.checkCancellation()
            // Report the exact expected cache reuse in Anthropic `message_start` now that the turn owns the model lock.
            if prepared.request.stream, format == .anthropicMessages {
                let plan = await engine.memoryPlan(for: prepared.prompt, key: prepared.request.promptCacheKey)
                await response.onCachePlan(reusedTokens: plan.reusedTokens)
            }
            let markedGenerating = NIOLockedValueBox(false)
            let coalescer: StreamingEventCoalescer? =
                prepared.request.stream
                ? StreamingEventCoalescer { event in
                    await response.event(event)
                } : nil
            let summary: GenerationSummary
            do {
                summary = try await engine.generate(
                    prompt: prepared.prompt, request: prepared.request, maxTokens: prepared.maxTokens
                ) { event in
                    // The first piece of the answer ends the prompt phase; avoid locking and encoding state on every token.
                    let shouldMark = markedGenerating.withLockedValue { marked -> Bool in
                        guard !marked else { return false }
                        marked = true
                        return true
                    }
                    if shouldMark {
                        self.state.update { $0.running?.generating = true }
                    }
                    if let coalescer {
                        await coalescer.push(event)
                    } else {
                        await response.event(event)
                    }
                }
                await coalescer?.finish()
            } catch {
                await coalescer?.cancel()
                throw error
            }
            let diskStats = await engine.takeDiskIOStats()
            if diskStats.totalBytesRead > 0 || diskStats.totalBytesWritten > 0 {
                state.recordCounters { counters in
                    counters.recordDiskIO(diskStats)
                }
            }
            await self.host.schedulePendingDiskWrite(
                for: engine,
                onStart: { self.idleMonitor.generationStarted() },
                onFinish: { writtenStats in
                    self.state.recordCounters { $0.recordDiskIO(writtenStats) }
                    self.idleMonitor.generationFinished()
                })
            result = .success(summary)
        } catch {
            result = .failure(error)
        }
        await slot.releaseAll()
        return .finished(result, queueSeconds: queueSeconds)
    }

    /// Loads a configured chat or embedding model through the shared GPU scheduler for
    /// `POST /v1/oiu/load` (Unix socket only), returning immediately when already loaded.
    func executeLoad(
        body: Data,
        parts: RequestPartsBox?,
        bodyLease: BodyBudgetLease?
    ) async throws -> OrderedJSON {
        let selected: Configuration
        let activeCatalog: ModelCatalog
        do {
            var requestedModel: String?
            if !body.isEmpty {
                let json: OrderedJSON
                do {
                    json = try OrderedJSON.parse(body)
                } catch {
                    throw APIError.invalidRequest("The request body is not valid JSON: \(error)")
                }
                guard let object = json.object else {
                    throw APIError.invalidRequest("The request body must be a JSON object.")
                }
                if let rawModel = object["model"], rawModel != .null {
                    guard let name = rawModel.string, !name.isEmpty else {
                        throw APIError.invalidRequest("\"model\" must be a non-empty string.")
                    }
                    requestedModel = name
                }
            }
            await bodyLease?.releaseAll()
            if let requestedModel {
                (selected, activeCatalog) = try resolveModel(named: requestedModel)
            } else {
                let currentCatalog = refreshCatalog(false)
                if currentCatalog.models.isEmpty { throw APIError.noModels }
                guard currentCatalog.models.count == 1, let only = currentCatalog.models.first else {
                    throw APIError.invalidRequest("Missing \"model\".")
                }
                selected = only
                activeCatalog = currentCatalog
            }
        } catch {
            await bodyLease?.releaseAll()
            throw error
        }
        if let error = stoppingError() { throw error }

        let slot = ActiveSlot(
            scheduler: scheduler, daemonState: state, idleMonitor: idleMonitor, priorityController: priorityController)
        do {
            let reservation = try await scheduler.admit()
            slot.claim(reservation)
            let identifier = selected.resolvedModelID
            let isEmbedding = activeCatalog.capabilities(for: selected).embeddings

            let result: (alreadyLoaded: Bool, loadSeconds: Double) = try await withThrowingTaskGroup(
                of: (Bool, Double)?.self
            ) { group in
                if let parts {
                    group.addTask {
                        while (try? await parts.iterator.next()) != nil {}
                        return nil
                    }
                }
                group.addTask {
                    _ = try await reservation.wait()
                    slot.markDequeued()
                    try Task.checkCancellation()
                    if let error = self.stoppingError() { throw error }
                    let started: ContinuousClock.Instant = .now
                    if isEmbedding {
                        let alreadyLoaded = await self.host.hasLoadedEmbedding(selected)
                        // Also for a loaded model, which then gets its present name.
                        _ = try await self.host.loadEmbedding(for: selected)
                        return (alreadyLoaded, alreadyLoaded ? 0 : started.duration(to: .now).secondsDouble)
                    } else {
                        let alreadyLoaded = await self.host.hasLoaded(selected)
                        // Also for a loaded model, which then gets its present name.
                        _ = try await self.loadModelForTurn(selected, identifier: identifier)
                        return (alreadyLoaded, alreadyLoaded ? 0 : started.duration(to: .now).secondsDouble)
                    }
                }
                let first = try await group.next() ?? nil
                group.cancelAll()
                guard let outcome = first else {
                    throw CancellationError()
                }
                return outcome
            }
            await slot.releaseAll()
            return .object([
                "status": "loaded",
                "model": .string(identifier),
                "already_loaded": .bool(result.alreadyLoaded),
                "load_seconds": .double((result.loadSeconds * 1000).rounded() / 1000),
            ])
        } catch {
            await slot.releaseAll()
            throw error
        }
    }

    /// Unloads loaded model weights through the shared GPU scheduler for `POST /v1/oiu/unload`
    /// (Unix socket only) without stopping the daemon.
    func executeUnload(
        body: Data,
        bodyLease: BodyBudgetLease?
    ) async throws -> OrderedJSON {
        let ifIdle: Bool
        do {
            var requestedIfIdle = false
            if !body.isEmpty {
                let json: OrderedJSON
                do {
                    json = try OrderedJSON.parse(body)
                } catch {
                    throw APIError.invalidRequest("The request body is not valid JSON: \(error)")
                }
                guard let object = json.object else {
                    throw APIError.invalidRequest("The request body must be a JSON object.")
                }
                if let rawIfIdle = object["if_idle"], rawIfIdle != .null {
                    guard let flag = rawIfIdle.bool else {
                        throw APIError.invalidRequest("\"if_idle\" must be a boolean.")
                    }
                    requestedIfIdle = flag
                }
            }
            ifIdle = requestedIfIdle
            await bodyLease?.releaseAll()
        } catch {
            await bodyLease?.releaseAll()
            throw error
        }
        if let error = stoppingError() { throw error }

        let slot = ActiveSlot(
            scheduler: scheduler, daemonState: state, idleMonitor: idleMonitor, priorityController: priorityController)
        do {
            let reservation: Scheduler.Reservation
            if ifIdle {
                guard let acquired = await scheduler.tryAcquireIfIdle() else {
                    throw APIError(
                        status: 409, type: "conflict_error", code: "server_busy",
                        message: "A request is currently running or queued.")
                }
                reservation = acquired
            } else {
                reservation = try await scheduler.admit()
            }
            slot.claim(reservation)
            _ = try await reservation.wait()
            slot.markDequeued()
            if let error = stoppingError() { throw error }

            let hadModel = await host.hasAnyLoadedModel
            if hadModel {
                state.update { $0.modelState = .unloading }
            }
            let unloaded = await host.unload()
            state.update {
                $0.model = nil
                $0.modelState = .configured
                $0.lastLoadError = nil
            }
            if let unloaded {
                log("unloaded \(unloaded) on request")
            }
            await slot.releaseAll()
            return .object([
                "status": "unloaded",
                "model": unloaded.map(OrderedJSON.string) ?? .null,
            ])
        } catch {
            await slot.releaseAll()
            throw error
        }
    }

    /// Prepares, serializes on the GPU scheduler, and runs one `POST /v1/embeddings` request.
    func executeEmbeddings(
        body: Data,
        bodyLease: BodyBudgetLease?,
        received: ContinuousClock.Instant
    ) async throws -> (response: OrderedJSON, inputCount: Int, promptTokens: Int, queueSeconds: Double) {
        let slot = ActiveSlot(
            scheduler: scheduler, daemonState: state, idleMonitor: idleMonitor, priorityController: priorityController)
        let parsedRequest: EmbeddingsRequest
        let model: Configuration
        let slots = PreparationLimiter.slots(forBodyBytes: body.count)
        do {
            (parsedRequest, model) = try await preparationLimiter.withSlots(slots) {
                let parsed = try EmbeddingsRequest.parse(body)
                let (selected, activeCatalog) = try self.resolveModel(named: parsed.model)
                guard activeCatalog.capabilities(for: selected).embeddings else {
                    throw APIError.invalidRequest(
                        "Model \"\(selected.resolvedModelID)\" does not support /v1/embeddings.")
                }
                return (parsed, selected)
            }
            await bodyLease?.releaseAll()
        } catch {
            await bodyLease?.releaseAll()
            throw error
        }

        if let error = stoppingError() { throw error }
        let reservation = try await scheduler.admit()
        slot.claim(reservation)
        do {
            let queueSeconds = try await reservation.wait()
            slot.markDequeued()
            if let error = stoppingError() { throw error }
            slot.markRunning(modelIdentifier: model.resolvedModelID, promptTokens: parsedRequest.inputs.count)
            let engine = try await host.loadEmbedding(for: model)
            let (vectors, promptTokens) = try await engine.embed(parsedRequest)
            let payload = EmbeddingsResponse.format(
                model: model.resolvedModelID, vectors: vectors,
                encodingFormat: parsedRequest.encodingFormat, promptTokens: promptTokens)
            state.recordCounters { counters in
                counters.promptTokens += promptTokens
            }
            await slot.releaseAll()
            return (
                response: payload, inputCount: parsedRequest.inputs.count,
                promptTokens: promptTokens, queueSeconds: queueSeconds
            )
        } catch {
            await slot.releaseAll()
            throw error
        }
    }

    /// Loads or reuses the engine for `model`, updating `daemon.json` load state and load/switch
    /// counters consistently without starting a load when the turn is already cancelled.
    private func loadModelForTurn(_ model: Configuration, identifier: String) async throws -> any HostedEngine {
        try Task.checkCancellation()
        let previousLoaded = await host.loadedModel
        let needsLoad = await !host.hasLoaded(model)
        let loadStarted: ContinuousClock.Instant = .now
        let engine: any HostedEngine
        do {
            if needsLoad {
                state.update {
                    $0.modelState = .loading
                    $0.lastLoadError = nil
                }
            }
            engine = try await host.loadHosted(for: model)
        } catch {
            let loaded = await host.loadedModel
            let loadError = error is CancellationError ? nil : ModelHost.safeLoadErrorMessage(error)
            state.update {
                $0.model = loaded
                $0.modelState = loaded == nil ? .configured : .loaded
                $0.lastLoadError = loadError
            }
            // Without this, the client would only learn that something went wrong inside the server.
            if let loadError, !(error is APIError) {
                log("could not load \(identifier): \(loadError)")
                throw APIError.modelLoadFailed(identifier)
            }
            throw error
        }
        if needsLoad {
            let elapsed = loadStarted.duration(to: .now).secondsDouble
            let switched = previousLoaded != nil
            state.recordCounters { counters in
                counters.modelLoads += 1
                if switched { counters.modelSwitches += 1 }
                counters.modelLoadSeconds += elapsed
            }
        }
        state.update {
            $0.model = identifier
            $0.modelState = .loaded
            $0.lastLoadError = nil
        }
        return engine
    }

    /// Executes synchronous prompt preparation work on a dedicated dispatch queue so it does not
    /// block Swift's cooperative thread pool.
    private func runOnPreparationQueue<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            preparationQueue.async {
                do {
                    continuation.resume(returning: try work())
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }
}

/// Coalesces consecutive `.content` and `.reasoning` events while a slow streaming client is
/// still draining the previous network write, applying bounded backpressure so a stalled client
/// cannot accumulate unbounded memory.
final class StreamingEventCoalescer: Sendable {
    private struct State {
        var queue: [EngineEvent] = []
        var bufferedBytes = 0
        var closed = false
        var cancelled = false
        var consumerWaiter: CheckedContinuation<EngineEvent?, Never>? = nil
        var producerWaiters: [CheckedContinuation<Void, Never>] = []
    }

    private let maxBufferedBytes: Int
    private let state = NIOLockedValueBox(State())
    private let consumerTask: Task<Void, Never>

    /// Starts one consumer task that delivers coalesced events to `deliver` in exact order.
    init(maxBufferedBytes: Int = 64 * 1024, deliver: @escaping @Sendable (EngineEvent) async -> Void) {
        self.maxBufferedBytes = max(1, maxBufferedBytes)
        let state = self.state
        self.consumerTask = Task {
            while let event = await StreamingEventCoalescer.nextEvent(from: state) {
                await deliver(event)
            }
        }
    }

    /// Enqueues `event`, merging consecutive `.content` or `.reasoning` deltas already waiting,
    /// and suspends when queued bytes reach `maxBufferedBytes`.
    func push(_ event: EngineEvent) async {
        let shouldWait = state.withLockedValue { state -> Bool in
            guard !state.closed, !state.cancelled else { return false }
            if let waiter = state.consumerWaiter {
                state.consumerWaiter = nil
                waiter.resume(returning: event)
                return false
            }
            let eventBytes = StreamingEventCoalescer.byteCount(of: event)
            if let last = state.queue.last {
                switch (last, event) {
                case (.content(let existing), .content(let incoming)):
                    state.queue[state.queue.count - 1] = .content(existing + incoming)
                    state.bufferedBytes += eventBytes
                    return state.bufferedBytes >= maxBufferedBytes
                case (
                    .contentWithLogprobs(let existingText, let existingLP),
                    .contentWithLogprobs(let incomingText, let incomingLP)
                ):
                    state.queue[state.queue.count - 1] = .contentWithLogprobs(
                        existingText + incomingText, existingLP + incomingLP)
                    state.bufferedBytes += eventBytes
                    return state.bufferedBytes >= maxBufferedBytes
                case (.reasoning(let existing), .reasoning(let incoming)):
                    state.queue[state.queue.count - 1] = .reasoning(existing + incoming)
                    state.bufferedBytes += eventBytes
                    return state.bufferedBytes >= maxBufferedBytes
                case (
                    .toolCallArgumentsDelta(let existingIndex, let existingDelta),
                    .toolCallArgumentsDelta(let incomingIndex, let incomingDelta)
                ) where existingIndex == incomingIndex:
                    state.queue[state.queue.count - 1] = .toolCallArgumentsDelta(
                        index: existingIndex, delta: existingDelta + incomingDelta)
                    state.bufferedBytes += eventBytes
                    return state.bufferedBytes >= maxBufferedBytes
                default:
                    break
                }
            }
            state.queue.append(event)
            state.bufferedBytes += eventBytes
            return state.bufferedBytes >= maxBufferedBytes
        }
        guard shouldWait else { return }
        await withCheckedContinuation { continuation in
            let resumeImmediately = state.withLockedValue { state -> Bool in
                if state.closed || state.cancelled || state.bufferedBytes < maxBufferedBytes {
                    return true
                }
                state.producerWaiters.append(continuation)
                return false
            }
            if resumeImmediately {
                continuation.resume()
            }
        }
    }

    /// Closes the queue and waits until every queued event has been delivered in order.
    func finish() async {
        let waitersToResume: (CheckedContinuation<EngineEvent?, Never>?, [CheckedContinuation<Void, Never>]) =
            state.withLockedValue { state in
                state.closed = true
                let consumer = state.consumerWaiter
                state.consumerWaiter = nil
                let producers = state.producerWaiters
                state.producerWaiters.removeAll()
                return (consumer, producers)
            }
        waitersToResume.0?.resume(returning: nil)
        for producer in waitersToResume.1 { producer.resume() }
        await consumerTask.value
    }

    /// Drops any undelivered events and waits for the consumer task to stop cleanly.
    func cancel() async {
        let waitersToResume: (CheckedContinuation<EngineEvent?, Never>?, [CheckedContinuation<Void, Never>]) =
            state.withLockedValue { state in
                state.cancelled = true
                state.closed = true
                state.queue.removeAll()
                state.bufferedBytes = 0
                let consumer = state.consumerWaiter
                state.consumerWaiter = nil
                let producers = state.producerWaiters
                state.producerWaiters.removeAll()
                return (consumer, producers)
            }
        waitersToResume.0?.resume(returning: nil)
        for producer in waitersToResume.1 { producer.resume() }
        consumerTask.cancel()
        await consumerTask.value
    }

    /// Returns the next coalesced event from `state`, suspending only while the queue is empty.
    private static func nextEvent(from state: NIOLockedValueBox<State>) async -> EngineEvent? {
        await withCheckedContinuation { continuation in
            let (immediate, done, producers): (EngineEvent?, Bool, [CheckedContinuation<Void, Never>]) =
                state.withLockedValue { state in
                    if state.cancelled {
                        let waiters = state.producerWaiters
                        state.producerWaiters.removeAll()
                        return (nil, true, waiters)
                    }
                    if !state.queue.isEmpty {
                        let next = state.queue.removeFirst()
                        state.bufferedBytes = max(0, state.bufferedBytes - byteCount(of: next))
                        let waiters = state.producerWaiters
                        state.producerWaiters.removeAll()
                        return (next, false, waiters)
                    }
                    if state.closed {
                        let waiters = state.producerWaiters
                        state.producerWaiters.removeAll()
                        return (nil, true, waiters)
                    }
                    state.consumerWaiter = continuation
                    return (nil, false, [])
                }
            for producer in producers { producer.resume() }
            if let immediate {
                continuation.resume(returning: immediate)
            } else if done {
                continuation.resume(returning: nil)
            }
        }
    }

    /// Approximate UTF-8 payload size of one engine event for backpressure accounting.
    private static func byteCount(of event: EngineEvent) -> Int {
        switch event {
        case .content(let text):
            return text.utf8.count
        case .contentWithLogprobs(let text, let entries):
            return text.utf8.count + entries.count * 64
        case .reasoning(let text):
            return text.utf8.count
        case .toolCall(let name, let arguments):
            return name.utf8.count + arguments.utf8.count
        case .toolCallStart(_, let id, let name):
            return id.utf8.count + name.utf8.count
        case .toolCallArgumentsDelta(_, let delta):
            return delta.utf8.count
        case .toolCallFinish:
            return 16
        }
    }
}
