import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOHTTP1
import OIUConfig
import OIUEngine
import OIUPrompt
import OIUProtocol

/// HTTP connection handling, access control, endpoint routing, catalog refresh, and generation dispatch for `Server`.
extension Server {
    /// Accepts incoming HTTP channels from `listener`, enforcing `maxConnections` and running each connection in a child task.
    func accept(_ listener: NIOAsyncChannel<HTTPChannel, Never>, kind: ListenerKind) async throws {
        try await listener.executeThenClose { connections in
            try await withThrowingDiscardingTaskGroup { tasks in
                for try await connection in connections {
                    let accepted = openConnections.withLockedValue { count -> Bool in
                        guard count < maxConnections else { return false }
                        count += 1
                        return true
                    }
                    guard accepted else {
                        log("dropped a connection: open connection limit (\(maxConnections)) reached")
                        // NIOAsyncChannel requires executeThenClose so its internal NIOAsyncWriter finishes cleanly.
                        tasks.addTask {
                            try? await connection.executeThenClose { _, _ in }
                        }
                        continue
                    }
                    tasks.addTask {
                        defer {
                            self.openConnections.withLockedValue { $0 -= 1 }
                        }
                        await self.handle(connection, kind: kind)
                    }
                }
            }
        }
    }

    // MARK: - One connection

    /// Serves one request per connection. Every response says Connection: close,
    /// so a client never holds an idle connection to a daemon that may exit.
    func handle(_ connection: HTTPChannel, kind: ListenerKind) async {
        let requestID = "req_" + randomHex(12)
        await LogContext.$requestID.withValue(requestID) {
            await self.handleRequest(connection, kind: kind, requestID: requestID)
        }
    }

    /// Reads, routes, and answers one HTTP request inside the active `LogContext.requestID` scope.
    private func handleRequest(_ connection: HTTPChannel, kind: ListenerKind, requestID: String) async {
        do {
            try await connection.executeThenClose { inbound, outbound in
                let acceptedAt: ContinuousClock.Instant = .now
                let headDeadline = acceptedAt.advanced(by: headReadDeadline)
                let bodyDeadline = acceptedAt.advanced(by: bodyReadDeadline)
                var parts = inbound.makeAsyncIterator()
                let writer = ResponseWriter(
                    outbound: outbound, channel: connection.channel, writeTimeout: writeTimeout,
                    requestID: requestID)
                let head: HTTPRequestHead
                guard
                    let firstPart = try await readPartWithTimeout(
                        from: &parts, channel: connection.channel, inactivityTimeout: readTimeout,
                        deadline: headDeadline),
                    case .head(let requestHead) = firstPart
                else { return }
                head = requestHead

                // Check authentication, browser guards, and route on the headers before reading up to 32 MiB of body.
                let path = head.uri.split(separator: "?").first.map(String.init) ?? head.uri
                let metricEndpoint = Self.normalizedMetricEndpoint(path)
                defer {
                    Task {
                        if let status = await writer.lastStatus {
                            let footprintMB = Self.currentFootprintMB()
                            self.state.recordCounters { counters in
                                counters.recordRequest(endpoint: metricEndpoint, status: status)
                                if footprintMB > counters.peakMemoryMB {
                                    counters.peakMemoryMB = footprintMB
                                }
                            }
                        }
                    }
                }
                let format: APIFormat =
                    (path == "/v1/messages" || path == "/v1/messages/count_tokens") ? .anthropicMessages : .openAIChat
                let peerIP = connection.channel.remoteAddress?.ipAddress
                if let refusal = checkAccess(head, kind: kind, format: format, peerIP: peerIP) {
                    if refusal.status == 401 {
                        if let peerIP {
                            let failure = authRateLimiter.recordFailure(for: peerIP)
                            if failure.shouldLog {
                                // Never log the key or header value.
                                log("request refused: 401")
                            }
                        } else {
                            log("request refused: 401")
                        }
                    } else if refusal.status == 429, refusal.code == "rate_limit_exceeded" {
                        if let peerIP {
                            let failure = authRateLimiter.recordFailure(for: peerIP)
                            if failure.shouldLog {
                                log("request refused: 429 rate_limit_exceeded")
                            }
                        } else {
                            log("request refused: 429 rate_limit_exceeded")
                        }
                    } else {
                        log("request refused: \(refusal.status) \(refusal.code ?? refusal.type)")
                    }
                    await writer.error(refusal, format: format)
                    return
                }
                if kind != .unix, let peerIP {
                    authRateLimiter.recordSuccess(for: peerIP)
                }
                enum Endpoint {
                    case generate(APIFormat)
                    case countTokens
                    case embeddings
                    case loadModel
                    case unloadModel
                }
                let endpoint: Endpoint
                switch (head.method, path) {
                case (.GET, "/health"), (.HEAD, "/health"):
                    let modelLoaded = await host.hasAnyLoadedModel
                    let isStopping = stoppingError != nil
                    let status = isStopping ? 503 : 200
                    let payload: OrderedJSON = [
                        "status": .string(isStopping ? "stopping" : "ok"),
                        "model_loaded": .bool(modelLoaded),
                    ]
                    if head.method == .HEAD {
                        await writer.jsonHead(status: status, payload)
                    } else {
                        await writer.json(status: status, payload)
                    }
                    return
                case (.GET, "/v1/models"):
                    let activeCatalog = refreshCatalogIfNeeded(force: false)
                    await writer.json(status: 200, modelsJSON(for: activeCatalog))
                    return
                case (.GET, _) where path.hasPrefix("/v1/models/"):
                    let rawIdentifier = String(path.dropFirst("/v1/models/".count))
                    let decodedIdentifier = rawIdentifier.removingPercentEncoding ?? rawIdentifier
                    var activeCatalog = refreshCatalogIfNeeded(force: false)
                    var selected = activeCatalog.model(named: decodedIdentifier)
                    if selected == nil, activeCatalog.ambiguousNames[decodedIdentifier] == nil {
                        activeCatalog = refreshCatalogIfNeeded(force: true)
                        selected = activeCatalog.model(named: decodedIdentifier)
                    }
                    if let selected {
                        await writer.json(status: 200, modelJSON(selected, in: activeCatalog))
                    } else if let names = activeCatalog.ambiguousNames[decodedIdentifier] {
                        await writer.error(.ambiguousModel(decodedIdentifier, names: names), format: format)
                    } else {
                        let error: APIError =
                            activeCatalog.models.isEmpty ? .noModels : .modelNotFound(decodedIdentifier)
                        await writer.error(error, format: format)
                    }
                    return
                case (.POST, "/v1/chat/completions"):
                    endpoint = .generate(.openAIChat)
                case (.POST, "/v1/completions"):
                    endpoint = .generate(.openAICompletions)
                case (.POST, "/v1/responses"):
                    endpoint = .generate(.openAIResponses)
                case (.POST, "/v1/messages"):
                    endpoint = .generate(.anthropicMessages)
                case (.POST, "/v1/messages/count_tokens"):
                    endpoint = .countTokens
                case (.POST, "/v1/embeddings"):
                    endpoint = .embeddings
                case (.POST, "/v1/oiu/load"):
                    // Explicit load/unload management stays on the local Unix socket only.
                    guard kind == .unix else {
                        await writer.error(.notFound, format: format)
                        return
                    }
                    endpoint = .loadModel
                case (.POST, "/v1/oiu/unload"):
                    guard kind == .unix else {
                        await writer.error(.notFound, format: format)
                        return
                    }
                    endpoint = .unloadModel
                case (.GET, "/v1/oiu/metrics"):
                    guard kind == .unix else {
                        await writer.error(.notFound, format: format)
                        return
                    }
                    let wantsJSON = head.headers["accept"].contains {
                        $0.lowercased().contains("application/json")
                    }
                    if wantsJSON {
                        await writer.raw(
                            status: 200, contentType: "application/json", body: state.jsonSnapshot())
                    } else {
                        await writer.raw(
                            status: 200, contentType: "text/plain; version=0.0.4; charset=utf-8",
                            body: state.prometheusMetrics())
                    }
                    return
                default:
                    await writer.error(.notFound, format: format)
                    return
                }

                // Refuse an oversized Content-Length at the head before sending 100 Continue or reading bytes.
                let activeBodyLimit = Server.bodyLimit(for: kind)
                let declaredLength: Int?
                if let rawLength = head.headers.first(name: "content-length")?
                    .trimmingCharacters(in: .whitespaces),
                    let length = Int(rawLength), length >= 0
                {
                    guard length <= activeBodyLimit.bytes else {
                        await writer.error(
                            APIError(
                                status: 413, type: "invalid_request_error", code: "request_too_large",
                                message: "The request body is larger than \(activeBodyLimit.label)."),
                            format: format)
                        return
                    }
                    declaredLength = length
                } else {
                    declaredLength = nil
                }

                let budgetLease = BodyBudgetLease(budget: bodyBudget)
                defer { Task { await budgetLease.releaseAll() } }

                // Reserve declared body bytes before reading so large concurrent uploads wait at the head.
                if let declaredLength, declaredLength > 0 {
                    do {
                        try await budgetLease.reserve(declaredLength, until: bodyDeadline)
                    } catch {
                        connection.channel.close(promise: nil)
                        return
                    }
                }

                // Answer `Expect: 100-continue` after access, route, size, and budget checks pass.
                if head.headers["expect"].contains(where: { $0.lowercased().contains("100-continue") }) {
                    await writer.sendContinue()
                }

                var body = ByteBuffer()
                reading: while true {
                    let nextPart = try await readPartWithTimeout(
                        from: &parts, channel: connection.channel, inactivityTimeout: readTimeout,
                        deadline: bodyDeadline)
                    switch nextPart {
                    case .body(var part)?:
                        guard body.readableBytes + part.readableBytes <= activeBodyLimit.bytes else {
                            await writer.error(
                                APIError(
                                    status: 413, type: "invalid_request_error", code: "request_too_large",
                                    message: "The request body is larger than \(activeBodyLimit.label)."),
                                format: format)
                            return
                        }
                        let newTotal = body.readableBytes + part.readableBytes
                        let extraNeeded = newTotal - budgetLease.reservedBytes
                        if extraNeeded > 0 {
                            do {
                                try await budgetLease.reserve(extraNeeded, until: bodyDeadline)
                            } catch {
                                connection.channel.close(promise: nil)
                                return
                            }
                        }
                        body.writeBuffer(&part)
                    case .end?:
                        break reading
                    case .head?, nil:
                        return
                    }
                }

                let bodyData = Data(body.readableBytesView)
                switch endpoint {
                case .generate(let generationFormat):
                    await generate(
                        body: bodyData, writer: writer, parts: RequestPartsBox(parts),
                        bodyLease: budgetLease, format: generationFormat)
                case .countTokens:
                    await countTokens(body: bodyData, writer: writer, bodyLease: budgetLease)
                case .embeddings:
                    await embeddings(body: bodyData, writer: writer, bodyLease: budgetLease)
                case .loadModel:
                    await loadModel(
                        body: bodyData, writer: writer, parts: RequestPartsBox(parts), bodyLease: budgetLease)
                case .unloadModel:
                    await unloadModel(body: bodyData, writer: writer, bodyLease: budgetLease)
                }
            }
        } catch {
            // A connection that fails mid-way needs no answer: the client is gone.
        }
    }

    /// Reads the next HTTP request part from `parts`, closing `channel` if either `inactivityTimeout`
    /// or the monotonic total `deadline` elapses first.
    private func readPartWithTimeout(
        from parts: inout NIOAsyncChannelInboundStream<HTTPServerRequestPart>.AsyncIterator,
        channel: Channel, inactivityTimeout: Duration, deadline: ContinuousClock.Instant
    ) async throws -> HTTPServerRequestPart? {
        let remaining = ContinuousClock.now.duration(to: deadline)
        guard remaining > .zero else {
            channel.close(promise: nil)
            return nil
        }
        let wait = min(inactivityTimeout, remaining)
        let watchdog = Task {
            try? await Task.sleep(for: wait)
            guard !Task.isCancelled else { return }
            channel.close(promise: nil)
        }
        defer { watchdog.cancel() }
        return try await parts.next()
    }

    /// Enforces transport-specific access control: Unix sockets need no key, plain HTTP refuses browsers and
    /// DNS rebinding (requiring exactly one loopback Host header), and every network listener requires its API key.
    func checkAccess(
        _ head: HTTPRequestHead, kind: ListenerKind, format: APIFormat, peerIP: String? = nil
    ) -> APIError? {
        switch kind {
        case .unix:
            return nil
        case .https:
            if let peerIP, let retryAfter = authRateLimiter.retryAfterSeconds(for: peerIP) {
                return APIError(
                    status: 429, type: "rate_limit_error", code: "rate_limit_exceeded",
                    message: "Too many failed authentication attempts.", retryAfter: retryAfter)
            }
            return matchAPIKey(head, format: format, expectedKeys: tlsAPIKeys) != nil ? nil : .invalidAPIKey
        case .plainHTTP(let loopbackOnly):
            if head.headers.contains(name: "origin") {
                return .forbidden("Browser requests with an Origin header are not allowed on the plain HTTP listener.")
            }
            if loopbackOnly {
                let hosts = head.headers["host"]
                guard hosts.count == 1, NetworkAddressResolver.isLoopbackHostHeader(hosts[0]) else {
                    return .forbidden(
                        "Requests on the loopback HTTP listener must use a single localhost, 127.0.0.1 or [::1] Host header."
                    )
                }
            }
            if let peerIP, let retryAfter = authRateLimiter.retryAfterSeconds(for: peerIP) {
                return APIError(
                    status: 429, type: "rate_limit_error", code: "rate_limit_exceeded",
                    message: "Too many failed authentication attempts.", retryAfter: retryAfter)
            }
            return matchAPIKey(head, format: format, expectedKeys: httpAPIKeys) != nil ? nil : .invalidAPIKey
        }
    }

    /// Checks authentication in constant time: Bearer token on all endpoints, plus `x-api-key` on Anthropic endpoints.
    func authorised(_ head: HTTPRequestHead, format: APIFormat = .openAIChat) -> Bool {
        matchAPIKey(head, format: format, expectedKeys: tlsAPIKeys ?? httpAPIKeys) != nil
    }

    /// Compares incoming auth headers against every key in `expectedKeys` in constant time without short-circuiting.
    func matchAPIKey(
        _ head: HTTPRequestHead, format: APIFormat, expectedKeys: [APIKeyEntry]?
    ) -> APIKeyEntry? {
        guard let expectedKeys, !expectedKeys.isEmpty else { return nil }
        let bearerBytes: [UInt8]? =
            if let header = head.headers.first(name: "authorization"), header.hasPrefix("Bearer ") {
                Array(header.dropFirst(7).utf8)
            } else {
                nil
            }
        let anthropicBytes: [UInt8]? =
            if format == .anthropicMessages, let keyHeader = head.headers.first(name: "x-api-key") {
                Array(keyHeader.utf8)
            } else {
                nil
            }
        var matched: APIKeyEntry?
        // Scan every configured key so timing does not leak key count or matched position.
        for entry in expectedKeys {
            let expected = Array(entry.secret.utf8)
            var entryMatched = false
            if let bearerBytes, constantTimeEqual(bearerBytes, expected) {
                entryMatched = true
            }
            if let anthropicBytes, constantTimeEqual(anthropicBytes, expected) {
                entryMatched = true
            }
            if entryMatched && matched == nil {
                matched = entry
            }
        }
        return matched
    }

    /// Scans the models directory again when something in it changed, or always with `force`, and updates the live catalog without disturbing a loaded engine.
    ///
    /// Every request calls this, so it must stay cheap when nothing changed.
    @discardableResult
    func refreshCatalogIfNeeded(force: Bool) -> ModelCatalog {
        let previous = liveSettings.withLockedValue { $0 }
        guard let state = ModelCatalog.directoryState(for: previous.configuration) else { return previous.catalog }
        if !force, state == previous.catalog.directoryState || state == previous.unusableDirectoryState {
            return previous.catalog
        }
        let refreshed: ModelCatalog
        do {
            refreshed = try ModelCatalog(previous.configuration, replacing: previous.catalog)
        } catch {
            // An unknown name forces a scan of the same folder, so only the first failure for its state is news.
            let isNews = liveSettings.withLockedValue { current in
                guard current.reloads == previous.reloads, current.unusableDirectoryState != state else { return false }
                current.unusableDirectoryState = state
                return true
            }
            if isNews {
                log(
                    "the models directory changed, but the new list of models has an error, so the old list stays: \(error)",
                    category: .config)
            }
            return catalog
        }
        // Parallel requests can scan the same change, so the catalog that this one replaces decides what is news.
        let replaced = liveSettings.withLockedValue { current -> ModelCatalog? in
            guard current.reloads == previous.reloads else { return nil }
            defer { current.catalog = refreshed }
            current.unusableDirectoryState = nil
            return current.catalog
        }
        guard let replaced else { return catalog }
        if let reason = refreshed.emptyReason, reason != replaced.emptyReason {
            log(reason, category: .config)
        }
        let newIDs = refreshed.models.map(\.resolvedModelID)
        if !newIDs.isEmpty, replaced.models.map(\.resolvedModelID) != newIDs {
            log("refreshed model catalog: \(newIDs.joined(separator: ", "))")
        }
        for model in refreshed.models
        where replaced.models.contains(where: { $0.name == model.name && $0.model != model.model }) {
            log("found another version of \(model.name.fullName), which the next request uses")
        }
        if refreshed.warnings != replaced.warnings {
            for warning in refreshed.warnings { log(warning, category: .config) }
        }
        return refreshed
    }

    /// Serializes one catalog model with its advertised capabilities and context window.
    func modelJSON(_ model: Configuration, in activeCatalog: ModelCatalog? = nil) -> OrderedJSON {
        let capabilities = (activeCatalog ?? catalog).capabilities(for: model)
        var capabilitiesObject: OrderedObject = [
            "vision": .bool(capabilities.vision),
            "tools": .bool(capabilities.tools),
            "reasoning": .bool(capabilities.reasoning),
            "mtp": .bool(capabilities.mtp),
            "embeddings": .bool(capabilities.embeddings),
            "fill_in_middle": .bool(capabilities.fillInMiddle),
        ]
        if let imageSize = capabilities.imageSize {
            capabilitiesObject["image_size"] = imageSize.orderedJSON
        }
        return .object([
            "id": .string(model.resolvedModelID),
            "object": "model",
            "owned_by": "local",
            "max_model_len": .int(model.contextWindow),
            "capabilities": .object(capabilitiesObject),
        ])
    }

    /// Serializes the OpenAI model list payload for `activeCatalog`.
    func modelsJSON(for activeCatalog: ModelCatalog) -> OrderedJSON {
        .object([
            "object": "list",
            "data": .array(activeCatalog.models.map { modelJSON($0, in: activeCatalog) }),
        ])
    }

    var models: OrderedJSON {
        modelsJSON(for: catalog)
    }

    // MARK: - Generation and token counting

    /// Warms a configured model on `POST /v1/oiu/load` (Unix socket only) through the GPU scheduler.
    private func loadModel(
        body: Data, writer: ResponseWriter, parts: RequestPartsBox?, bodyLease: BodyBudgetLease? = nil
    ) async {
        do {
            let payload = try await makeRequestCoordinator().executeLoad(
                body: body, parts: parts, bodyLease: bodyLease)
            await writer.json(status: 200, payload)
        } catch is CancellationError {
            return
        } catch let error as APIError {
            log("request refused: \(error.status) \(error.code ?? error.type)")
            await writer.error(error, format: .openAIChat)
        } catch {
            log("request refused: 500 \(type(of: error))")
            await writer.error(.server("Internal server error."), format: .openAIChat)
        }
    }

    /// Releases loaded model weights on `POST /v1/oiu/unload` (Unix socket only) without stopping the daemon.
    private func unloadModel(body: Data, writer: ResponseWriter, bodyLease: BodyBudgetLease? = nil) async {
        do {
            let payload = try await makeRequestCoordinator().executeUnload(body: body, bodyLease: bodyLease)
            await writer.json(status: 200, payload)
        } catch let error as APIError {
            log("request refused: \(error.status) \(error.code ?? error.type)")
            await writer.error(error, format: .openAIChat)
        } catch {
            log("request refused: 500 \(type(of: error))")
            await writer.error(.server("Internal server error."), format: .openAIChat)
        }
    }

    /// Computes embeddings for `POST /v1/embeddings` through the shared GPU scheduler.
    private func embeddings(body: Data, writer: ResponseWriter, bodyLease: BodyBudgetLease? = nil) async {
        let received: ContinuousClock.Instant = .now
        priorityController.workStarted()
        defer { priorityController.workFinished() }
        do {
            let result = try await makeRequestCoordinator().executeEmbeddings(
                body: body, bodyLease: bodyLease, received: received)
            await writer.json(status: 200, result.response)
            let totalSeconds = received.duration(to: .now).secondsDouble
            log(
                String(
                    format: "embeddings queue=%.2fs inputs=%d prompt=%d total=%.2fs",
                    result.queueSeconds, result.inputCount, result.promptTokens, totalSeconds))
        } catch let error as APIError {
            log("request refused: \(error.status) \(error.code ?? error.type)")
            await writer.error(error, format: .openAIChat)
        } catch {
            log("request refused: 500 \(type(of: error))")
            await writer.error(.server("Internal server error."), format: .openAIChat)
        }
    }

    /// Counts rendered prompt tokens for `POST /v1/messages/count_tokens` without queueing or loading weights.
    private func countTokens(body: Data, writer: ResponseWriter, bodyLease: BodyBudgetLease? = nil) async {
        priorityController.workStarted()
        defer { priorityController.workFinished() }
        do {
            let inputTokens = try await makeRequestCoordinator().countTokens(body: body, bodyLease: bodyLease)
            await writer.json(status: 200, .object(["input_tokens": .int(inputTokens)]))
        } catch let error as APIError {
            log("request refused: \(error.status) \(error.code ?? error.type)")
            await writer.error(error, format: .anthropicMessages)
        } catch {
            log("request refused: 500 \(type(of: error))")
            await writer.error(.server("Internal server error."), format: .anthropicMessages)
        }
    }

    /// Builds a request coordinator sharing this server's queues, host, and memory checks.
    private func makeRequestCoordinator() -> RequestCoordinator {
        RequestCoordinator(
            configuration: configuration,
            host: host,
            scheduler: scheduler,
            preparationLimiter: preparationLimiter,
            preparationQueue: preparationQueue,
            state: state,
            idleMonitor: idleMonitor,
            priorityController: priorityController,
            keepAliveInterval: keepAliveInterval,
            keepAlivePollInterval: keepAlivePollInterval,
            stoppingError: { self.stoppingError },
            recordBody: { self.record($0) },
            refreshCatalog: { self.refreshCatalogIfNeeded(force: $0) },
            refuseNeverFit: { prompt, model in try await self.refuseWhatCanNeverFit(prompt, model: model) },
            checkExactMemory: { prompt, key, model in try await self.checkMemory(for: prompt, key: key, model: model) }
        )
    }

    /// Reserve a place before the response starts so a full queue can still return HTTP 429.
    func generate(
        body: Data, writer: ResponseWriter,
        parts: RequestPartsBox? = nil, bodyLease: BodyBudgetLease? = nil, format: APIFormat
    ) async {
        let received: ContinuousClock.Instant = .now
        // Preparing a long prompt takes noticeable time, and so can the last frames. Both lie outside the slot of the request.
        priorityController.workStarted()
        defer { priorityController.workFinished() }
        let prepared: RequestCoordinator.PreparedGeneration
        let response: any GenerationResponse
        let outcome: RequestCoordinator.Outcome
        do {
            (prepared, response, outcome) = try await makeRequestCoordinator().executeGeneration(
                body: body, writer: writer, parts: parts, bodyLease: bodyLease, format: format, received: received)
        } catch let error as APIError {
            log("request refused: \(error.status) \(error.code ?? error.type)")
            await writer.error(error, format: format)
            return
        } catch {
            log("request refused: 500 \(type(of: error))")
            await writer.error(.server("Internal server error."), format: format)
            return
        }

        switch outcome {
        case .finished(.success(let summary), let queueSeconds) where summary.finish == .cancelled:
            recordGenerationCounters(summary)
            logRequest(
                preparationSeconds: prepared.preparationSeconds, prompt: prepared.prompt, queueSeconds: queueSeconds,
                summary: summary, note: "client left")
        case .finished(.success(let summary), let queueSeconds):
            recordGenerationCounters(summary)
            let finishReason = await response.finish(summary)
            let loggedFinish = summary.finish == .loop ? "loop" : finishReason
            logRequest(
                preparationSeconds: prepared.preparationSeconds, prompt: prepared.prompt, queueSeconds: queueSeconds,
                summary: summary, finishReason: loggedFinish)
        case .finished(.failure(let error), _) where !(error is CancellationError):
            if let apiError = error as? APIError {
                log("request failed: \(apiError.status) \(apiError.code ?? apiError.type)")
                await response.fail(apiError)
            } else {
                log("request failed: 500 \(type(of: error))")
                await response.fail(.server("Internal server error."))
            }
        default:
            log(
                "request cancelled: the client left after \(String(format: "%.1f", received.duration(to: .now).secondsDouble)) s"
            )
        }
    }

    /// The answer for a request that has not started while the daemon stops, or nil while it runs.
    var stoppingError: APIError? {
        if stoppingForPressure.withLockedValue({ $0 }) { return .memoryPressure }
        if stoppingOnRequest.withLockedValue({ $0 }) { return .shuttingDown }
        return nil
    }

    /// Refuses, before admission, a prompt that does not fit even after every cached prompt left
    /// memory. Delegates to `EngineMemoryGovernor.canEverFit` using lock-free `MemoryFacts`.
    func refuseWhatCanNeverFit(_ prompt: RenderedPrompt, model: Configuration) async throws {
        guard let facts = await host.memoryFacts(for: model) else { return }
        if let error = EngineMemoryGovernor.canEverFit(
            prompt: prompt, facts: facts, memoryGuard: configuration.memoryGuard)
        {
            throw error
        }
    }

    /// Runs the exact memory check inside the loaded engine's memory governor once this request
    /// holds the scheduler slot.
    func checkMemory(for prompt: RenderedPrompt, key: String?, model: Configuration) async throws {
        try await host.checkMemory(for: model, prompt: prompt, key: key, memoryGuard: configuration.memoryGuard)
    }
}
