import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import OIUConfig
import OIUPrompt
import OIUProtocol
import os

/// Receives the MTP head's state at the end of a generation, on the generation's own thread.
/// The engine reads it only after that generation has ended.
private final class DrafterHandoff: @unchecked Sendable {
    var continuation: MTPDrafterContinuation?
}

/// Transfers non-Sendable MLX prefill state across a strictly awaited child task inside one
/// `EngineActor` generation turn.
private final class PrefillWorkBox<T>: @unchecked Sendable {
    var value: T

    /// Wraps a non-Sendable value whose lifetime stays inside one awaited prefill turn.
    init(_ value: T) {
        self.value = value
    }
}

/// Generation session execution inside `EngineActor`.
extension EngineActor {
    /// Creates the token table on the first request with an output constraint, and keeps it for later requests. The table decodes texts when they are needed.
    private func ensureVocabularyTable() async -> VocabularyTokenTable {
        if let cached = self.vocabularyTable {
            return cached
        }
        let writesRecipientFrames = family.writesRecipientFrames
        let built = await container.perform { context -> VocabularyTokenTable in
            var eosIDs = Set(
                context.configuration.extraEOSTokens.compactMap {
                    context.tokenizer.convertTokenToId($0)
                })
            if let eos = context.tokenizer.eosTokenId {
                eosIDs.insert(eos)
            }
            // The tokenizer's own end token ends a document, not a turn.
            if writesRecipientFrames, let endOfTurn = context.tokenizer.convertTokenToId("<|eot|>") {
                eosIDs.insert(endOfTurn)
            }
            return VocabularyTokenTable(tokenizer: context.tokenizer, eosTokenIDs: eosIDs)
        }
        self.vocabularyTable = built
        return built
    }

    /// Executes one generation turn under the request's MLX error handler, coordinating memory
    /// eviction, cache leasing, chunked prefill, speculative or standard decoding, and explicit
    /// lease completion inside the MLX serial executor.
    func generate(
        prompt: RenderedPrompt,
        request: ChatRequest,
        maxTokens: Int,
        parameters: GenerateParameters,
        tools: [[String: any Sendable]]?,
        failure: MLXFailure,
        stopChecks: EngineStopHooks,
        onFactsUpdated: @escaping @Sendable (MemoryFacts) -> Void,
        onExpertsChanged: @escaping @Sendable (MemoryFacts) -> Void,
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async throws -> GenerationSummary {
        try await withExclusiveTurn {
            try await self.generateLocked(
                prompt: prompt, request: request, maxTokens: maxTokens, parameters: parameters,
                tools: tools, failure: failure, stopChecks: stopChecks,
                onFactsUpdated: onFactsUpdated, onExpertsChanged: onExpertsChanged, onEvent: onEvent)
        }
    }

    /// Runs one exclusive generation turn inside `EngineActor`.
    private func generateLocked(
        prompt: RenderedPrompt,
        request: ChatRequest,
        maxTokens: Int,
        parameters: GenerateParameters,
        tools: [[String: any Sendable]]?,
        failure: MLXFailure,
        stopChecks: EngineStopHooks,
        onFactsUpdated: @escaping @Sendable (MemoryFacts) -> Void,
        onExpertsChanged: @escaping @Sendable (MemoryFacts) -> Void,
        onEvent: @escaping @Sendable (EngineEvent) async -> Void
    ) async throws -> GenerationSummary {
        let started: ContinuousClock.Instant = .now
        let drafter = self.drafter
        let snapshotInterval = self.snapshotInterval
        let mtpDrafts = self.mtpDrafts
        let copyDrafts = self.copyDrafts
        let kvBits = self.kvBits
        let cache = self.cache
        let governor = self.memoryGovernor
        let settings = self.settings
        let family = self.family
        let needsVocabularyTable: Bool = {
            if request.structuredOutput != .none { return true }
            if family.writesRecipientFrames, request.toolChoice != .auto, request.toolChoice != .none { return true }
            if case .named(let toolName) = request.toolChoice,
                let parametersSchema = request.toolParametersSchema(named: toolName)
            {
                if family.forcedJSONToolArgumentsSuffix != nil {
                    return true
                }
                if family.supportsQwenXMLToolSchema,
                    QwenXMLToolArgumentsProcessor.compileParameters(from: parametersSchema) != nil
                {
                    return true
                }
            }
            return false
        }()
        let vocabularyTable: VocabularyTokenTable?
        if needsVocabularyTable {
            vocabularyTable = await self.ensureVocabularyTable()
        } else {
            vocabularyTable = nil
        }

        // Evict cold caches to stay within calibrated token limits and 95% of the GPU working set.
        let answerReservation = AnswerReservation(
            reservedTokens: governor.reservedAnswerTokens(maxTokens: maxTokens), maxTokens: maxTokens)
        if governor.exceedsWorkingSet(
            prompt: prompt, key: request.promptCacheKey, answerTokens: answerReservation.reservedTokens,
            cache: cache, hasDrafter: drafter != nil, snapshotInterval: snapshotInterval,
            activeMemory: Memory.activeMemory),
            await evictImageEncoder(unlessNeededFor: prompt, key: request.promptCacheKey)
        {
            log("moved the image encoder out of the GPU working set to fit a request")
        }
        governor.makeRoomForRequest(
            prompt: prompt, key: request.promptCacheKey, answerTokens: answerReservation.reservedTokens,
            cache: cache, hasDrafter: drafter != nil, snapshotInterval: snapshotInterval,
            activeMemory: Memory.activeMemory)
        await shrinkExpertsForRequest()
        let usualPrefillStepSize = self.prefillStepSize
        let prefillStepSize =
            family.promptStepMemory.map { memory in
                governor.promptStep(
                    base: self.prefillStepSize, largest: largestPrefillStepSize, memory: memory,
                    activeMemory: Memory.activeMemory)
            } ?? self.prefillStepSize
        let parameters = {
            var changed = parameters
            changed.prefill = PrefillParameters(stepSize: prefillStepSize)
            return changed
        }()

        let turnBox = NonSendableClosureBox { (context: ModelContext) async throws -> GenerationSummary in
            #if !OIU_REQUIRED_PATCHES_ONLY
                let streaming = expertStreaming(of: context.model)
                let expertsBefore = streaming?.statistics ?? .init()
                let handlerBefore = streaming?.onReadFailure
                streaming?.onReadFailure = { failure.record($0) }
                defer {
                    streaming?.onReadFailure = handlerBefore
                    // The next request would otherwise finish the work of this one, which can fail again and keeps its memory.
                    if let streaming, failure.message != nil {
                        streaming.discardPending()
                        Memory.clearCache()
                    }
                }
            #endif
            let resizeExperts: ((Int) -> Int)?
            #if OIU_REQUIRED_PATCHES_ONLY
                resizeExperts = nil
            #else
                resizeExperts = streaming.map { streaming in
                    { slots in
                        streaming.resize(slotsPerLayer: slots)
                        return streaming.slotsPerLayer
                    }
                }
            #endif
            let requestMemory = RunningRequestMemory(
                cache: cache, governor: governor, settings: settings, failure: failure, stopChecks: stopChecks,
                resizeExperts: resizeExperts, onExpertsChanged: onExpertsChanged)
            let lease = try cache.lease(
                tokens: prompt.cacheKeys, key: request.promptCacheKey,
                makeDrafterLayers: drafter.map { drafter in
                    // The MTP head keeps a 16-bit cache, which is small.
                    { drafter.makeState(parameters: nil).cache }
                }
            ) {
                try Engine.newTargetCache(for: context.model, parameters: parameters, kvBits: kvBits)
            }
            let entry = lease.entry
            if let drafter, lease.reused == 0 {
                entry.drafter = PromptCache.Drafter(layers: drafter.makeState(parameters: nil).cache)
            }
            if let track = entry.drafter, track.streamBytesPerToken == nil {
                track.streamBytesPerToken = cache.drafterStreamBytesPerToken
            }
            var prefillCompleted = false
            // The defer only discards a lease that exited abnormally before explicit completion.
            defer {
                cache.discard(lease)
                onFactsUpdated(governor.facts(from: cache))
            }
            if let error = stopChecks.stopAPIError() { throw error }
            // Materialize MLX image tensors inside the MLX serial executor so no MLX graph building
            // ever runs concurrently on the preparation queue.
            let imagePayload = try PromptImagePayload.materialize(
                for: prompt, after: lease.reused, using: context.processor as? any ImagePromptPreparing)
            if imagePayload != nil, !governor.holdsImageEncoder {
                governor.holdsImageEncoder = true
                // Requests that arrive from now on are checked with these facts.
                onExpertsChanged(governor.facts(from: cache))
            }

            // Run the entire prefill (snapshot segments and the iterator's tail prefill) inside a
            // child task so a stop request or MLX failure cancels `PrefillParameters.forEachChunk`
            // between chunks without waiting for the next snapshot point.
            struct PrefillOutcome {
                let snapshotPrefillSeconds: Double
                let iterator: any TokenIteratorProtocol
                let hasSpeculative: Bool
                #if !OIU_REQUIRED_PATCHES_ONLY
                    let copies: ContextCopyProposer?
                #endif
                let handoff: DrafterHandoff
            }
            let contextBox = PrefillWorkBox(context)
            let leaseBox = PrefillWorkBox(lease)
            let drafterBox = PrefillWorkBox(drafter)
            let imagePayloadBox = PrefillWorkBox(imagePayload)
            let requestMemoryBox = PrefillWorkBox(requestMemory)
            let cacheBudget = cache.budget
            Memory.peakMemory = 0
            let prefillTask = Task { () throws -> PrefillWorkBox<PrefillOutcome> in
                let localContext = contextBox.value
                let localLease = leaseBox.value
                let localEntry = localLease.entry
                let localDrafter = drafterBox.value
                let localImagePayload = imagePayloadBox.value
                let position = try Engine.readToSnapshots(
                    prompt, from: localLease, model: localContext.model, stepSize: prefillStepSize,
                    snapshotInterval: snapshotInterval, maxOptionalSnapshotBytes: cacheBudget / 2,
                    imagePayload: localImagePayload,
                    drafter: localDrafter, failure: failure, stopCheck: stopChecks.isStopRequested,
                    betweenParts: { requestMemoryBox.value.relievePressure() })
                if let error = stopChecks.stopAPIError() { throw error }
                let snapshotPrefillSeconds = started.duration(to: .now).secondsDouble

                let input = Engine.makeInput(
                    prompt: prompt, imagePayload: localImagePayload, range: position..<prompt.tokens.count)
                let targetState = position > 0 ? localEntry.states[position] : nil
                let handoff = DrafterHandoff()
                let hasOutputConstraint =
                    request.structuredOutput != .none
                    || request.toolChoice == .required
                    || (request.toolChoice != .auto && request.toolChoice != .none)
                // Log-probabilities come from steps of one token, because wider steps round differently.
                let speculative =
                    request.logprobs
                    ? nil
                    : try localDrafter.flatMap { drafter in
                        try Engine.speculativeIterator(
                            input: input, entry: localEntry, position: position, targetState: targetState,
                            model: localContext.model, drafter: drafter, drafts: mtpDrafts,
                            copyDrafts: copyDrafts, promptTokens: prompt.tokens,
                            copyContext: prompt.cacheKeys, parameters: parameters,
                            reasoningConfig: localContext.configuration.reasoningConfig,
                            tokenizer: localContext.tokenizer,
                            thinkingBudgetTokens: request.thinkingBudgetTokens,
                            constraintRequest: hasOutputConstraint ? request : nil,
                            constraintPrompt: hasOutputConstraint ? prompt : nil,
                            constraintFamily: hasOutputConstraint ? family : nil,
                            vocabularyTable: hasOutputConstraint ? vocabularyTable : nil,
                            handoff: handoff)
                    }
                #if OIU_REQUIRED_PATCHES_ONLY
                    let copying: (any TokenIteratorProtocol)? = nil
                #else
                    // Without a head, or when the head cannot continue this entry, the request can still copy from the conversation.
                    let copying =
                        request.logprobs || !copyDrafts || speculative != nil
                        ? nil
                        : try Engine.copyIterator(
                            input: input, entry: localEntry, targetState: targetState,
                            model: localContext.model, promptTokens: prompt.tokens,
                            copyContext: prompt.cacheKeys, parameters: parameters,
                            reasoningConfig: localContext.configuration.reasoningConfig,
                            tokenizer: localContext.tokenizer,
                            thinkingBudgetTokens: request.thinkingBudgetTokens,
                            constraintRequest: hasOutputConstraint ? request : nil,
                            constraintPrompt: hasOutputConstraint ? prompt : nil,
                            constraintFamily: hasOutputConstraint ? family : nil,
                            vocabularyTable: hasOutputConstraint ? vocabularyTable : nil)
                    let copies = speculative?.copyProposer ?? (copying == nil ? nil : localEntry.copyProposer)
                #endif
                let iterator: any TokenIteratorProtocol
                if let speculative {
                    iterator = speculative
                } else if let copying {
                    iterator = copying
                } else if request.logprobs {
                    let (iteratorParameters, components) = Engine.makeIteratorParametersAndComponents(
                        parameters: parameters,
                        reasoningConfig: localContext.configuration.reasoningConfig,
                        tokenizer: localContext.tokenizer,
                        thinkingBudgetTokens: request.thinkingBudgetTokens,
                        wholePromptTokens: prompt.tokens,
                        constraintRequest: hasOutputConstraint ? request : nil,
                        constraintPrompt: hasOutputConstraint ? prompt : nil,
                        constraintFamily: hasOutputConstraint ? family : nil,
                        vocabularyTable: hasOutputConstraint ? vocabularyTable : nil)
                    iterator = try TokenIterator(
                        input: input, model: localContext.model, cache: localEntry.layers, state: targetState,
                        parameters: iteratorParameters, components: components)
                } else {
                    // Penalties and thinking-budget tracking both inspect the whole prompt, while the
                    // iterator only reads the suffix after the reused cache prefix.
                    let extraConstraint =
                        hasOutputConstraint
                        ? Engine.makeOutputConstraintProcessor(
                            request: request,
                            prompt: prompt,
                            family: family,
                            tokenizer: localContext.tokenizer,
                            vocabularyTable: vocabularyTable)
                        : nil
                    let processor = Engine.makeLogitProcessor(
                        parameters: parameters, model: localContext.model,
                        reasoningConfig: localContext.configuration.reasoningConfig,
                        tokenizer: localContext.tokenizer,
                        thinkingBudgetTokens: request.thinkingBudgetTokens,
                        wholePromptTokens: prompt.tokens,
                        extraProcessor: extraConstraint)
                    iterator = try TokenIterator(
                        input: input, model: localContext.model, cache: localEntry.layers, state: targetState,
                        processor: processor, sampler: parameters.sampler(), prefill: parameters.prefill,
                        maxTokens: maxTokens)
                }
                #if OIU_REQUIRED_PATCHES_ONLY
                    return PrefillWorkBox(
                        PrefillOutcome(
                            snapshotPrefillSeconds: snapshotPrefillSeconds, iterator: iterator,
                            hasSpeculative: speculative != nil, handoff: handoff))
                #else
                    return PrefillWorkBox(
                        PrefillOutcome(
                            snapshotPrefillSeconds: snapshotPrefillSeconds, iterator: iterator,
                            hasSpeculative: speculative != nil, copies: copies, handoff: handoff))
                #endif
            }
            let alreadyStopped = stopChecks.registerPrefillCancel { prefillTask.cancel() }
            failure.setOnFailure { prefillTask.cancel() }
            if alreadyStopped { prefillTask.cancel() }
            defer {
                stopChecks.clearPrefillCancel()
                failure.setOnFailure(nil)
            }
            let prefillOutcome: PrefillOutcome
            do {
                prefillOutcome = try await withTaskCancellationHandler {
                    try await prefillTask.value.value
                } onCancel: {
                    prefillTask.cancel()
                }
                if let measured = entry.drafter?.streamBytesPerToken {
                    cache.drafterStreamBytesPerToken = measured
                }
            } catch {
                // Keep any completed prefill snapshots on cancellation or stop; drop on MLX error.
                cache.finish(lease, prefillCompleted: false, failure: failure)
                try failure.check(promptTokens: prompt.tokens.count)
                if let stopError = stopChecks.stopAPIError() { throw stopError }
                throw error
            }
            // The iterator reads the last part of the prompt when it is made.
            if failure.message != nil {
                cache.finish(lease, prefillCompleted: false, failure: failure)
                try failure.check(promptTokens: prompt.tokens.count)
            }
            if let stopError = stopChecks.stopAPIError() {
                cache.finish(lease, prefillCompleted: false, failure: failure)
                throw stopError
            }
            prefillCompleted = true
            entry.tokens = prompt.cacheKeys
            // Longer steps than usual get their own room.
            if prefillStepSize == usualPrefillStepSize, !requestMemory.hasFreedMemory {
                governor.recordPromptPeak(
                    peakMemory: Memory.peakMemory, activeMemory: Memory.activeMemory,
                    newTokens: prompt.tokens.count - lease.reused, stepTokens: prefillStepSize,
                    readsNewImage: imagePayload != nil)
            }
            if Task.isCancelled {
                cache.finish(lease, prefillCompleted: true, failure: failure)
                throw CancellationError()
            }
            let snapshotPrefillSeconds = prefillOutcome.snapshotPrefillSeconds
            let hasSpeculative = prefillOutcome.hasSpeculative
            #if !OIU_REQUIRED_PATCHES_ONLY
                let copies = prefillOutcome.copies
            #endif
            let handoff = prefillOutcome.handoff
            let loopAndStopOutcome = OSAllocatedUnfairLock(initialState: LoopAndStopOutcome())
            let resolvedToolFormat = context.configuration.toolCallFormat ?? .json
            let streamToolCallsIncrementally =
                request.stream && request.tools != nil
                && (resolvedToolFormat == .qwen35 || resolvedToolFormat == .json)
            let isRaw = request.rawPrompt != nil
            let baseHandler: any AnswerTokenLoopHandler =
                isRaw
                ? RawTextTokenLoopHandler(tokenizer: context.tokenizer, endTokens: prompt.endTokens)
                : TextToolTokenLoopHandler(
                    tokenizer: context.tokenizer,
                    stopStrings: context.configuration.effectiveStopStrings,
                    format: resolvedToolFormat,
                    tools: streamToolCallsIncrementally ? nil : tools,
                    reasoning: context.configuration.reasoningConfig.map {
                        (config: $0, primedInside: prompt.primedReasoning)
                    })
            let handler = LoopAndStopTokenLoopHandler(
                base: baseHandler,
                stopSequences: request.stopSequences,
                textHoldsToolCalls: streamToolCallsIncrementally,
                outcome: loopAndStopOutcome,
                reservation: answerReservation,
                makeRoom: { generatedTokens, growingTokens in
                    requestMemory.makeRoom(
                        heldTokens: prompt.cacheKeys.count + generatedTokens, growingTokens: growingTokens,
                        hasDrafter: drafter != nil)
                },
                betweenTokens: { requestMemory.relievePressure() })
            let iteratorTracksReasoning = prefillOutcome.iterator.reasoningTokenCount != nil
            let tokenizer = context.tokenizer
            let includeLogprobs = request.logprobs
            let requestTools = request.tools

            /// Handles one generation event from either the standard or log-probability token loop.
            func handleGenerationEvent(
                _ event: Generation,
                pendingLogprobs: inout [TokenLogProbability],
                toolParser: inout StreamingToolCallParser?,
                summary: inout GenerationSummary,
                reasoningCounter: inout ReasoningTokenCounter,
                cancelGeneration: () -> Void
            ) async {
                switch event {
                case .chunk(let text):
                    if var parser = toolParser {
                        let emitted = parser.feed(text)
                        toolParser = parser
                        for item in emitted {
                            if case .content(let piece) = item, includeLogprobs, !pendingLogprobs.isEmpty {
                                let entries = Engine.answerEntries(pendingLogprobs, of: piece)
                                pendingLogprobs.removeAll(keepingCapacity: true)
                                await onEvent(.contentWithLogprobs(piece, entries))
                            } else {
                                if case .toolCallStart = item {
                                    pendingLogprobs.removeAll(keepingCapacity: true)
                                } else if case .toolCallArgumentsDelta = item {
                                    pendingLogprobs.removeAll(keepingCapacity: true)
                                }
                                await onEvent(item)
                            }
                        }
                    } else if includeLogprobs, !pendingLogprobs.isEmpty {
                        // In a raw answer every token is text, so there is nothing before the answer to leave out.
                        let entries = isRaw ? pendingLogprobs : Engine.answerEntries(pendingLogprobs, of: text)
                        pendingLogprobs.removeAll(keepingCapacity: true)
                        await onEvent(.contentWithLogprobs(text, entries))
                    } else {
                        await onEvent(.content(text))
                    }
                case .reasoning(let text):
                    pendingLogprobs.removeAll(keepingCapacity: true)
                    if !iteratorTracksReasoning {
                        reasoningCounter.append(text)
                    }
                    await onEvent(.reasoning(text))
                case .toolCall(let call):
                    pendingLogprobs.removeAll(keepingCapacity: true)
                    await onEvent(
                        .toolCall(
                            name: call.function.name,
                            arguments: Engine.encode(
                                call.function.arguments, toolName: call.function.name, tools: requestTools)))
                case .rejectedToolCall(let rejected):
                    pendingLogprobs.removeAll(keepingCapacity: true)
                    if let call = Engine.undeclaredToolCall(in: rejected) {
                        // The model chose the name, so it can hold prompt text and stays out of the log.
                        log("the model called a tool that the request did not declare; passing the call on")
                        await onEvent(
                            .toolCall(
                                name: call.function.name, arguments: Engine.encode(call.function.arguments)))
                        return
                    }
                    if rejected.format == .atem, rejected.toolName == "commentary", !rejected.isPreviewTruncated {
                        // Muse Glimmer addresses text between tool calls to `commentary`, which the decoder takes for a tool.
                        await onEvent(.content(rejected.rawTextPreview))
                        return
                    }
                    // The model wrote something shaped like a tool call that does
                    // not parse. Passing its text on keeps the answer complete.
                    log("rejected tool call: \(rejected.reason.rawValue) \(rejected.detail ?? "")")
                    if rejected.isPreviewTruncated {
                        log("rejected tool call preview was truncated; stopping stream")
                        failure.record("rejected tool call preview was truncated")
                        cancelGeneration()
                        return
                    }
                    await onEvent(.content(rejected.rawTextPreview))
                case .info(let info):
                    if var parser = toolParser {
                        // The summary learns about a loop or a requested stop only after the last event, which is too late for the open call.
                        let isCutOff =
                            info.stopReason != .stop || loopAndStopOutcome.withLock { $0.loopDetected }
                            || stopChecks.isStopRequested()
                        let remaining = parser.finish(cutOff: isCutOff)
                        toolParser = parser
                        for item in remaining {
                            await onEvent(item)
                        }
                    }
                    summary.generatedTokens = info.generationTokenCount
                    summary.reasoningTokens = info.reasoningTokenCount ?? 0
                    summary.promptSeconds = info.promptTime
                    summary.generateSeconds = info.generateTime
                    summary.draftedTokens = info.proposedDraftTokens ?? 0
                    summary.acceptedDraftTokens = info.acceptedDraftTokens ?? 0
                    switch info.stopReason {
                    case .length: summary.finish = .length
                    case .cancelled: summary.finish = .cancelled
                    default: summary.finish = .stop
                    }
                case .steering:
                    break
                }
            }

            let readSummary: GenerationSummary
            let countedReasoningTokens: Int
            let stopped: Bool
            let generationTask: Task<Void, Never>
            if includeLogprobs {
                let (logprobStream, task) = generateLoopTask(
                    promptTokenCount: prompt.tokens.count,
                    modelConfiguration: context.configuration,
                    tokenizer: context.tokenizer,
                    iterator: prefillOutcome.iterator,
                    handler: LogProbabilityTokenLoopHandler(handler))
                generationTask = task
                let reader = Task { () -> (GenerationSummary, Int, Bool) in
                    var summary = GenerationSummary(promptTokens: prompt.tokens.count)
                    var reasoningCounter = ReasoningTokenCounter { chunk in
                        tokenizer.encode(text: chunk, addSpecialTokens: false).count
                    }
                    var pendingLogprobs: [TokenLogProbability] = []
                    var toolParser: StreamingToolCallParser? =
                        streamToolCallsIncrementally ? StreamingToolCallParser(tools: requestTools) : nil
                    var wasStopped = false
                    for await wrapped in logprobStream {
                        if !wasStopped, stopChecks.isStopRequested() {
                            wasStopped = true
                            task.cancel()
                        }
                        if failure.message != nil {
                            task.cancel()
                            if case .generation(.info) = wrapped {} else { continue }
                        }
                        switch wrapped {
                        case .probability(let probabilities):
                            pendingLogprobs.append(
                                Engine.convertLogProbabilities(probabilities, tokenizer: tokenizer))
                        case .generation(let event):
                            await handleGenerationEvent(
                                event, pendingLogprobs: &pendingLogprobs, toolParser: &toolParser,
                                summary: &summary, reasoningCounter: &reasoningCounter,
                                cancelGeneration: { task.cancel() })
                        }
                    }
                    let counted = iteratorTracksReasoning ? 0 : reasoningCounter.finish()
                    return (summary, counted, wasStopped)
                }
                (readSummary, countedReasoningTokens, stopped) = await withTaskCancellationHandler {
                    await reader.value
                } onCancel: {
                    task.cancel()
                }
            } else {
                let (stream, task) = generateLoopTask(
                    promptTokenCount: prompt.tokens.count,
                    modelConfiguration: context.configuration,
                    tokenizer: context.tokenizer,
                    iterator: prefillOutcome.iterator,
                    handler: handler)
                generationTask = task
                // An AsyncStream ends at once when the task that reads it is cancelled. The
                // generation sends its token counts and times as the last event, even after a
                // cancel, so the stream is read in a task of its own and only the generation
                // is cancelled. Otherwise the log line of a request whose client left shows zeros.
                let reader = Task { () -> (GenerationSummary, Int, Bool) in
                    var summary = GenerationSummary(promptTokens: prompt.tokens.count)
                    // Count reasoning tokens incrementally in bounded chunks when the iterator does not
                    // report them, so long thinking traces are never retained in full just for a count.
                    var reasoningCounter = ReasoningTokenCounter { chunk in
                        tokenizer.encode(text: chunk, addSpecialTokens: false).count
                    }
                    var pendingLogprobs: [TokenLogProbability] = []
                    var toolParser: StreamingToolCallParser? =
                        streamToolCallsIncrementally ? StreamingToolCallParser(tools: requestTools) : nil
                    var wasStopped = false
                    for await event in stream {
                        // Cancelling the generation ends it after the current token, and the
                        // stream still delivers the token counts as its last event.
                        if !wasStopped, stopChecks.isStopRequested() {
                            wasStopped = true
                            task.cancel()
                        }
                        // After an MLX error the tokens are garbage, so none of them goes out.
                        if failure.message != nil {
                            task.cancel()
                            if case .info = event {} else { continue }
                        }
                        await handleGenerationEvent(
                            event, pendingLogprobs: &pendingLogprobs, toolParser: &toolParser,
                            summary: &summary, reasoningCounter: &reasoningCounter,
                            cancelGeneration: { task.cancel() })
                    }
                    let counted = iteratorTracksReasoning ? 0 : reasoningCounter.finish()
                    return (summary, counted, wasStopped)
                }
                (readSummary, countedReasoningTokens, stopped) = await withTaskCancellationHandler {
                    await reader.value
                } onCancel: {
                    task.cancel()
                }
            }
            var summary = readSummary
            summary.promptSeconds += snapshotPrefillSeconds
            summary.reusedTokens = lease.reused
            summary.cacheDecision = lease.decision
            if failure.message == nil, lease.decision != .disk {
                cache.recordPrefillRate(
                    tokens: prompt.tokens.count - lease.reused, seconds: summary.promptSeconds)
            }
            await generationTask.value
            if hasSpeculative, failure.message == nil { Engine.keepDrafterState(handoff.continuation, in: entry) }
            cache.finish(lease, prefillCompleted: prefillCompleted, failure: failure)
            try failure.check(promptTokens: prompt.tokens.count)
            governor.recordAnswer(tokens: summary.generatedTokens)
            // The generation has ended, so the proposer's counts and loop/stop outcome are final.
            #if !OIU_REQUIRED_PATCHES_ONLY
                summary.copiedTokens = copies?.proposedCount ?? 0
                summary.acceptedCopiedTokens = copies?.acceptedCount ?? 0
                if let experts = streaming?.statistics {
                    summary.usedExperts = experts.used - expertsBefore.used
                    summary.readExperts = experts.read - expertsBefore.read
                    summary.expertBytesRead = experts.bytesRead - expertsBefore.bytesRead
                }
            #endif
            let recordedOutcome = loopAndStopOutcome.withLock { $0 }
            if recordedOutcome.loopDetected {
                summary.finish = .loop
            } else if let matchedStop = recordedOutcome.matchedStopSequence {
                summary.matchedStopSequence = matchedStop
                summary.finish = .stop
            }
            // Critical memory pressure ends the answer with a `memory_pressure` error event so clients
            // (such as uio) discard the partial turn and retry instead of mistaking it for a token limit.
            // A timed-out `oiu unload` (`SIGUSR1`) still ends the partial answer with `length`.
            if !Task.isCancelled, stopped {
                if stopChecks.stopAPIError() == .memoryPressure {
                    throw APIError.memoryPressure
                }
                summary.finish = .length
            }
            if Task.isCancelled { summary.finish = .cancelled }
            // The generation loop only counts reasoning tokens for some models.
            if summary.reasoningTokens == 0, countedReasoningTokens > 0 {
                summary.reasoningTokens = countedReasoningTokens
            }
            return summary
        }
        return try await container.perform { context in
            try await turnBox.runAsync(context)
        }
    }
}

/// Speculative iterator setup and tool-call argument encoding.
extension Engine {
    /// Builds a structured-output (`json_object` / `json_schema`) or forced-tool-choice (`required` / named)
    /// logit processor, respecting the model family's reasoning delimiters.
    fileprivate static func makeOutputConstraintProcessor(
        request: ChatRequest,
        prompt: RenderedPrompt,
        family: any ModelFamily,
        tokenizer: any Tokenizer,
        vocabularyTable: VocabularyTokenTable?
    ) -> (any LogitProcessor)? {
        if family.writesRecipientFrames, let vocabularyTable, let frames = RecipientFrameTokens(tokenizer: tokenizer) {
            return makeRecipientFrameProcessor(
                request: request, frames: frames, tokenizer: tokenizer, vocabularyTable: vocabularyTable)
        }
        switch request.toolChoice {
        case .required:
            let prefix = family.forcedToolCallPrefix(named: nil)
            let tokens = tokenizer.encode(text: prefix, addSpecialTokens: false)
            guard !tokens.isEmpty else { return nil }
            return ForcedPrefixLogitProcessor(
                prefixTokens: tokens, tokenizer: tokenizer,
                delimiters: family.reasoningDelimiters, primedInsideReasoning: prompt.primedReasoning)
        case .named(let toolName):
            let prefix = family.forcedToolCallPrefix(named: toolName)
            let tokens = tokenizer.encode(text: prefix, addSpecialTokens: false)
            guard !tokens.isEmpty else { return nil }
            var reasoningStarts: Set<Int> = []
            if let startMarker = family.reasoningDelimiters?.start,
                let startID = tokenizer.convertTokenToId(startMarker)
            {
                reasoningStarts.insert(startID)
            }
            if let suffix = family.forcedJSONToolArgumentsSuffix,
                let parametersSchema = request.toolParametersSchema(named: toolName),
                let vocabularyTable
            {
                let suffixTokens = tokenizer.encode(text: suffix, addSpecialTokens: false)
                return ToolArgumentsConstraintProcessor(
                    table: vocabularyTable,
                    prefixTokens: tokens,
                    suffixTokens: suffixTokens,
                    automaton: .jsonSchema(parametersSchema),
                    delimiters: family.reasoningDelimiters,
                    primedInsideReasoning: prompt.primedReasoning,
                    reasoningStartTokenIDs: reasoningStarts)
            }
            if family.supportsQwenXMLToolSchema,
                let parametersSchema = request.toolParametersSchema(named: toolName),
                let compiled = QwenXMLToolArgumentsProcessor.compileParameters(from: parametersSchema),
                let vocabularyTable
            {
                return QwenXMLToolArgumentsProcessor(
                    table: vocabularyTable,
                    prefixTokens: tokens,
                    closeParamWithNewlineTokens: tokenizer.encode(text: "\n</parameter>\n", addSpecialTokens: false),
                    closeParamDirectTokens: tokenizer.encode(text: "</parameter>\n", addSpecialTokens: false),
                    closeToolWithNewlineTokens: tokenizer.encode(text: "\n</tool_call>", addSpecialTokens: false),
                    closeToolDirectTokens: tokenizer.encode(text: "</tool_call>", addSpecialTokens: false),
                    propertyOrder: compiled.order,
                    propertySpecs: compiled.specs,
                    requiredKeys: compiled.required,
                    delimiters: family.reasoningDelimiters,
                    primedInsideReasoning: prompt.primedReasoning,
                    reasoningStartTokenIDs: reasoningStarts)
            }
            return ForcedPrefixLogitProcessor(
                prefixTokens: tokens, tokenizer: tokenizer,
                delimiters: family.reasoningDelimiters, primedInsideReasoning: prompt.primedReasoning)
        case .auto, .none:
            break
        }
        guard let vocabularyTable else { return nil }
        let automaton: JSONSchemaAutomaton
        switch request.structuredOutput {
        case .none:
            return nil
        case .jsonObject:
            automaton = .jsonObject()
        case .jsonSchema(_, let schema, _):
            automaton = .jsonSchema(schema)
        }
        var reasoningStarts: Set<Int> = []
        if let startMarker = family.reasoningDelimiters?.start,
            let startID = tokenizer.convertTokenToId(startMarker)
        {
            reasoningStarts.insert(startID)
        }
        return JSONConstrainedLogitProcessor(
            table: vocabularyTable,
            automaton: automaton,
            delimiters: family.reasoningDelimiters,
            primedInsideReasoning: prompt.primedReasoning,
            reasoningStartTokenIDs: reasoningStarts)
    }

    /// Builds the output constraint of a model that addresses each message to a recipient.
    private static func makeRecipientFrameProcessor(
        request: ChatRequest,
        frames: RecipientFrameTokens,
        tokenizer: any Tokenizer,
        vocabularyTable: VocabularyTokenTable
    ) -> (any LogitProcessor)? {
        let target: RecipientFrameConstraintProcessor.Target
        switch (request.toolChoice, request.structuredOutput) {
        case (.named(let name), _):
            target = .toolCall(names: [name], endsTurn: true)
        case (.required, _):
            let names = (request.tools ?? []).compactMap { ($0["function"] ?? $0)["name"]?.string }
            guard !names.isEmpty else { return nil }
            target = .toolCall(names: names, endsTurn: false)
        case (_, .none):
            return nil
        case (_, .jsonObject):
            target = .json(jsonAnswerProcessor(.jsonObject(), table: vocabularyTable))
        case (_, .jsonSchema(_, let schema, _)):
            target = .json(jsonAnswerProcessor(.jsonSchema(schema), table: vocabularyTable))
        }
        return RecipientFrameConstraintProcessor(
            table: vocabularyTable, tokens: frames, tokenizer: tokenizer, target: target)
    }

    /// Builds a JSON constraint for text that holds only the answer, without reasoning.
    private static func jsonAnswerProcessor(
        _ automaton: JSONSchemaAutomaton, table: VocabularyTokenTable
    ) -> JSONConstrainedLogitProcessor {
        JSONConstrainedLogitProcessor(
            table: table, automaton: automaton, delimiters: nil, primedInsideReasoning: false,
            reasoningStartTokenIDs: [])
    }

    /// Builds the processor that ends the reasoning after `maximumTokens`, or returns `nil` when the tokenizer cannot write the model's markers.
    static func makeThinkingBudgetProcessor(
        maximumTokens: Int, reasoning: ReasoningConfig, tokenizer: any Tokenizer
    ) -> ThinkingBudgetProcessor? {
        var reasoning = reasoning
        // The budget compares token IDs, and Muse Glimmer writes this marker after a space, which gives another token. Without the space, the budget would never start to count.
        if reasoning.startDelimiter == OnyxReasoningProtocol.frames.startDelimiter {
            reasoning.startDelimiter = " " + reasoning.startDelimiter
        }
        guard
            let configuration = try? ThinkingBudgetConfiguration(
                maximumTokenCount: maximumTokens, minimumAnswerTokenCount: 0,
                transitionOverride: reasoning.budgetTransition ?? .immediate)
        else { return nil }
        return try? ThinkingBudgetProcessor(configuration: configuration, reasoning: reasoning, tokenizer: tokenizer)
    }

    /// Builds the combined logit processor (penalties plus optional Anthropic thinking budget and output constraints)
    /// wrapped in `WholePromptProcessor` so cached prompts still expose the full prompt tokens.
    fileprivate static func makeLogitProcessor(
        parameters: GenerateParameters,
        model: any LanguageModel,
        reasoningConfig: ReasoningConfig?,
        tokenizer: any Tokenizer,
        thinkingBudgetTokens: Int?,
        wholePromptTokens: [Int],
        extraProcessor: (any LogitProcessor)? = nil
    ) -> (any LogitProcessor)? {
        var processors: [any LogitProcessor] = []
        if let penalty = GenerationComponents().logitProcessor(parameters: parameters, model: model) {
            processors.append(penalty)
        }
        if let budget = thinkingBudgetTokens, let reasoning = reasoningConfig,
            let budgetProcessor = makeThinkingBudgetProcessor(
                maximumTokens: budget, reasoning: reasoning, tokenizer: tokenizer)
        {
            processors.append(budgetProcessor)
        }
        if let extraProcessor {
            processors.append(extraProcessor)
        }
        guard !processors.isEmpty else { return nil }
        let combined: any LogitProcessor =
            processors.count == 1 ? processors[0] : ChainedLogitProcessor(processors: processors)
        return WholePromptProcessor(inner: combined, wholePrompt: MLXArray(wholePromptTokens))
    }

    /// The entries that belong to `text`, without the markers before it.
    ///
    /// The tokens between the reasoning and the answer, such as `</think>` or a message
    /// frame, produce no event, so their entries still wait when the answer's first text arrives.
    /// A token can also hold only a part of a character, or end in text that a stop string holds back.
    static func answerEntries(_ entries: [TokenLogProbability], of text: String) -> [TokenLogProbability] {
        let start = entries.firstIndex { entry in
            entry.token.contains("\u{FFFD}") || text.contains(entry.token) || entry.token.contains(text)
        }
        return start.map { Array(entries[$0...]) } ?? entries
    }

    /// Converts MLX's per-token log-probability output into the OpenAI wire representation,
    /// clamping non-finite values so emitted JSON remains strictly valid RFC 8259.
    static func convertLogProbabilities(
        _ probabilities: GenerateTokenLogProbabilities, tokenizer: any Tokenizer
    ) -> TokenLogProbability {
        func finiteLogprob(_ raw: Float) -> Double {
            let value = Double(raw)
            return value.isFinite ? value : -1e9
        }
        let chosenText = tokenizer.decode(tokenIds: [probabilities.chosen.token], skipSpecialTokens: false)
        let chosenBytes = Array(chosenText.utf8).map(Int.init)
        let alternatives = probabilities.topLogProbabilities.map { candidate in
            let text = tokenizer.decode(tokenIds: [candidate.token], skipSpecialTokens: false)
            return TopTokenLogProbability(
                token: text,
                logprob: finiteLogprob(candidate.logProbability),
                bytes: Array(text.utf8).map(Int.init))
        }
        return TokenLogProbability(
            token: chosenText,
            logprob: finiteLogprob(probabilities.chosen.logProbability),
            bytes: chosenBytes,
            topLogprobs: alternatives)
    }

    /// Moves whole-prompt penalties, thinking-budget tracking, and optional output constraints into
    /// `GenerationComponents` so iterators that accept `GenerateParameters` apply them over the full prompt.
    static func makeIteratorParametersAndComponents(
        parameters: GenerateParameters,
        reasoningConfig: ReasoningConfig?,
        tokenizer: any Tokenizer,
        thinkingBudgetTokens: Int?,
        wholePromptTokens: [Int],
        constraintRequest: ChatRequest? = nil,
        constraintPrompt: RenderedPrompt? = nil,
        constraintFamily: (any ModelFamily)? = nil,
        vocabularyTable: VocabularyTokenTable? = nil
    ) -> (GenerateParameters, GenerationComponents) {
        var iteratorParameters = parameters
        var components = GenerationComponents()
        let hasPenalty = parameters.processor() != nil
        let hasBudget = thinkingBudgetTokens != nil && reasoningConfig != nil
        let hasConstraint = constraintRequest != nil && constraintPrompt != nil && constraintFamily != nil
        if hasPenalty || hasBudget || hasConstraint {
            let penaltyParameters = parameters
            let promptTokens = wholePromptTokens
            let budgetTokens = thinkingBudgetTokens
            let reasoning = reasoningConfig
            components = components.appendingLogitProcessor {
                var processors: [any LogitProcessor] = []
                if let penalty = penaltyParameters.processor() {
                    processors.append(penalty)
                }
                if let budget = budgetTokens, let reasoning,
                    let budgetProcessor = Engine.makeThinkingBudgetProcessor(
                        maximumTokens: budget, reasoning: reasoning, tokenizer: tokenizer)
                {
                    processors.append(budgetProcessor)
                }
                if let constraintRequest, let constraintPrompt, let constraintFamily,
                    let extra = Engine.makeOutputConstraintProcessor(
                        request: constraintRequest,
                        prompt: constraintPrompt,
                        family: constraintFamily,
                        tokenizer: tokenizer,
                        vocabularyTable: vocabularyTable)
                {
                    processors.append(extra)
                }
                let combined: any LogitProcessor =
                    processors.count == 1 ? processors[0] : ChainedLogitProcessor(processors: processors)
                return WholePromptProcessor(inner: combined, wholePrompt: MLXArray(promptTokens))
            }
            iteratorParameters.repetitionPenalty = nil
            iteratorParameters.presencePenalty = nil
            iteratorParameters.frequencyPenalty = nil
        }
        return (iteratorParameters, components)
    }

    /// The MTP iterator for a request, or nil when the head cannot continue this entry at
    /// `position`. At position 0 the iterator fills the head's cache over the whole prompt. The
    /// head drafts up to `drafts` tokens per step, and when `copyDrafts` is true a persistent
    /// context copy proposer is reused from `entry` and extended with only the new prompt suffix.
    fileprivate static func speculativeIterator(
        input: LMInput, entry: PromptCache.Entry, position: Int, targetState: LMOutput.State?,
        model: any LanguageModel, drafter: any ResumableMTPDrafterModel, drafts: Int,
        copyDrafts: Bool, promptTokens: [Int], copyContext: [Int], parameters: GenerateParameters,
        reasoningConfig: ReasoningConfig?, tokenizer: any Tokenizer, thinkingBudgetTokens: Int?,
        constraintRequest: ChatRequest?, constraintPrompt: RenderedPrompt?, constraintFamily: (any ModelFamily)?,
        vocabularyTable: VocabularyTokenTable?, handoff: DrafterHandoff
    ) throws -> MTPSpeculativeTokenIterator? {
        var continuation: MTPDrafterContinuation?
        if position > 0 {
            guard let track = entry.drafter, let boundary = track.boundaries[position],
                track.heldTokens == position - 1
            else { return nil }
            continuation = MTPDrafterContinuation(
                state: MTPDrafterState(cache: track.layers, nextPosition: position - 1),
                targetBoundaryHidden: boundary, targetProcessedTokenCount: position)
        }
        let (iteratorParameters, components) = makeIteratorParametersAndComponents(
            parameters: parameters,
            reasoningConfig: reasoningConfig,
            tokenizer: tokenizer,
            thinkingBudgetTokens: thinkingBudgetTokens,
            wholePromptTokens: promptTokens,
            constraintRequest: constraintRequest,
            constraintPrompt: constraintPrompt,
            constraintFamily: constraintFamily,
            vocabularyTable: vocabularyTable)
        // The model checks the drafts together with the token before them. More than one draft pays off
        // only in text the head predicts well, so each step then picks its own number from measured times.
        var iterator = try MTPSpeculativeTokenIterator(
            input: input, mainModel: model, drafter: drafter, mainCache: entry.layers,
            mainState: targetState, mtpContinuation: continuation, parameters: iteratorParameters,
            blockSize: drafts + 1, blockSizing: drafts > 1 ? .adaptive : .fixed, components: components
        ) { handoff.continuation = $0 }
        #if !OIU_REQUIRED_PATCHES_ONLY
            if copyDrafts {
                iterator.copyProposer = copyProposer(of: entry, context: copyContext)
            }
            // A copy whose first token the head did not guess is mostly rejected, and a rejected
            // copy costs a wide step for one token.
            iterator.copiesNeedDrafterAgreement = true
        #endif
        return iterator
    }

    #if !OIU_REQUIRED_PATCHES_ONLY
        /// The copy index of `entry` for a request with the tokens `context`. It extends the index of the last turn instead of building a new one. `context` holds negative keys for images, which the index skips.
        private static func copyProposer(of entry: PromptCache.Entry, context: [Int]) -> ContextCopyProposer {
            if let existing = entry.copyProposer, existing.count <= context.count {
                existing.resetRoundState()
                if existing.count < context.count { existing.extend(context[existing.count...]) }
                return existing
            }
            // A match of 6 tokens is enough, because the first token of most copies is checked before the wide step: by the head, or without one by the model.
            let proposer = ContextCopyProposer(context: context, minimumMatch: 6)
            entry.copyProposer = proposer
            return proposer
        }

        /// The iterator for a request without an MTP head or draft model. It writes one token per step, and checks several at once when the answer repeats a part of the conversation.
        static func copyIterator(
            input: LMInput, entry: PromptCache.Entry, targetState: LMOutput.State?, model: any LanguageModel,
            promptTokens: [Int], copyContext: [Int], parameters: GenerateParameters,
            reasoningConfig: ReasoningConfig?, tokenizer: any Tokenizer, thinkingBudgetTokens: Int?,
            constraintRequest: ChatRequest?, constraintPrompt: RenderedPrompt?, constraintFamily: (any ModelFamily)?,
            vocabularyTable: VocabularyTokenTable?
        ) throws -> PromptLookupTokenIterator {
            var (iteratorParameters, components) = makeIteratorParametersAndComponents(
                parameters: parameters,
                reasoningConfig: reasoningConfig,
                tokenizer: tokenizer,
                thinkingBudgetTokens: thinkingBudgetTokens,
                wholePromptTokens: promptTokens,
                constraintRequest: constraintRequest,
                constraintPrompt: constraintPrompt,
                constraintFamily: constraintFamily,
                vocabularyTable: vocabularyTable)
            // The layers of the entry already have their number of bits.
            iteratorParameters.kvBits = nil
            // The proposer chooses the length of a copy and pauses by itself.
            let proposer = copyProposer(of: entry, context: copyContext)
            return try PromptLookupTokenIterator(
                input: input, model: model, cache: entry.layers, state: targetState,
                parameters: iteratorParameters, components: components,
                configuration: PromptLookupConfiguration(maxDraftTokens: proposer.wideCopy, adaptive: false),
                copyProposer: proposer)
        }
    #endif

    /// Keeps the MTP head's state at the end of a generation with the entry, so the next
    /// request of the conversation can draft from its start. Without a state, the head
    /// can still continue at the entry's earlier snapshot points.
    fileprivate static func keepDrafterState(_ continuation: MTPDrafterContinuation?, in entry: PromptCache.Entry) {
        guard let continuation else { return }
        let track = entry.drafter ?? PromptCache.Drafter(layers: continuation.state.cache)
        track.layers = continuation.state.cache
        track.boundaries[continuation.targetProcessedTokenCount] = continuation.targetBoundaryHidden
        entry.drafter = track
    }

    /// Encodes tool-call arguments as JSON, ordering object keys by the matching tool's JSON
    /// schema (`properties`) when available so arguments follow the schema order (for example
    /// `path` before `content` in `write_file`) instead of alphabetical order. Any keys not
    /// listed in the schema follow in sorted order.
    static func encode(
        _ arguments: [String: JSONValue], toolName: String? = nil, tools: [OrderedJSON]? = nil
    ) -> String {
        let schema = toolName.flatMap { Self.parameterSchema(forToolNamed: $0, in: tools) }
        let ordered = Self.orderedJSON(from: .object(arguments), schema: schema)
        return ordered.serialized
    }

    /// Finds the JSON schema for `toolName`'s parameters in `tools`, supporting both OpenAI
    /// (`function.parameters`) and flat (`parameters` / `input_schema`) tool definitions.
    private static func parameterSchema(forToolNamed name: String, in tools: [OrderedJSON]?) -> OrderedJSON? {
        guard let tools else { return nil }
        for tool in tools {
            if let function = tool["function"], function["name"]?.string == name {
                return function["parameters"]
            }
            if tool["name"]?.string == name {
                return tool["parameters"] ?? tool["input_schema"]
            }
        }
        return nil
    }

    /// Converts a `JSONValue` to `OrderedJSON`, preserving `schema["properties"]` key order
    /// recursively for objects and sorting any keys absent from the schema.
    private static func orderedJSON(from value: JSONValue, schema: OrderedJSON?) -> OrderedJSON {
        switch value {
        case .null:
            return .null
        case .bool(let flag):
            return .bool(flag)
        case .int(let number):
            return .int(number)
        case .double(let number):
            return .double(number)
        case .string(let text):
            return .string(text)
        case .array(let items):
            let itemSchema = schema?["items"]
            return .array(items.map { orderedJSON(from: $0, schema: itemSchema) })
        case .object(let dictionary):
            var result = OrderedObject()
            let properties = schema?["properties"]?.object
            if let properties {
                for (key, propertySchema) in properties {
                    if let child = dictionary[key] {
                        result[key] = orderedJSON(from: child, schema: propertySchema)
                    }
                }
            }
            for key in dictionary.keys.sorted() where result[key] == nil {
                if let child = dictionary[key] {
                    result[key] = orderedJSON(from: child, schema: nil)
                }
            }
            return .object(result)
        }
    }
}

/// Counts reasoning tokens in bounded chunks so long reasoning streams do not retain their full text in memory.
struct ReasoningTokenCounter {
    private let countChunk: (String) -> Int
    private let flushThresholdBytes: Int
    private let hardLimitBytes: Int
    private var buffer = ""
    private var totalTokens = 0

    /// Creates a counter that encodes flushed text chunks with `countChunk`.
    init(
        flushThresholdBytes: Int = 4096,
        hardLimitBytes: Int = 8192,
        countChunk: @escaping (String) -> Int
    ) {
        self.flushThresholdBytes = flushThresholdBytes
        self.hardLimitBytes = hardLimitBytes
        self.countChunk = countChunk
    }

    /// Appends one streamed reasoning piece and flushes once the buffer reaches a safe whitespace boundary.
    mutating func append(_ piece: String) {
        guard !piece.isEmpty else { return }
        buffer.append(piece)
        let byteCount = buffer.utf8.count
        if (byteCount >= flushThresholdBytes && buffer.last?.isWhitespace == true) || byteCount >= hardLimitBytes {
            flush()
        }
    }

    /// Flushes any trailing buffered text and returns the total reasoning token count.
    mutating func finish() -> Int {
        flush()
        return totalTokens
    }

    /// Encodes and clears the current buffer.
    private mutating func flush() {
        guard !buffer.isEmpty else { return }
        totalTokens += countChunk(buffer)
        buffer.removeAll(keepingCapacity: true)
    }
}

/// Thread-safe record of whether a generation stopped because of a loop or a client stop sequence.
struct LoopAndStopOutcome: Sendable {
    var loopDetected = false
    var matchedStopSequence: String? = nil
}

/// A token handler that produces the events of an answer.
protocol AnswerTokenLoopHandler: TokenLoopHandler where Output == Generation {}

extension TextToolTokenLoopHandler: AnswerTokenLoopHandler {}

/// Passes every token of the answer on as text, for a raw prompt. Reasoning marks and tool calls stay in the text.
struct RawTextTokenLoopHandler: AnswerTokenLoopHandler {
    typealias Output = Generation

    private var detokenizer: NaiveStreamingDetokenizer
    /// Tokens that end the answer, next to the end tokens of the model.
    let additionalStopTokenIDs: Set<Int>

    /// Creates a handler that decodes with `tokenizer` and stops at `endTokens`.
    init(tokenizer: any Tokenizer, endTokens: Set<Int> = []) {
        additionalStopTokenIDs = endTokens
        detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
    }

    /// Decodes `token` and emits the text that is complete.
    mutating func onToken(
        _ token: Int, logProbabilities: DeferredTokenLogProbabilities?, emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        detokenizer.append(token: token)
        guard let text = detokenizer.next(), !text.isEmpty else { return .more }
        return emit(.chunk(text)) ? .more : .cancelled
    }

    /// Leaves the end token out of the text.
    mutating func onStopToken(
        _ token: Int, logProbabilities: DeferredTokenLogProbabilities?, emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition { .more }

    /// Emits the text that still waited for the rest of a character.
    mutating func onGenerationEnd(emit: (sending Generation) -> Bool) -> TokenLoopDisposition {
        guard let text = detokenizer.finish() else { return .more }
        return emit(.chunk(text)) ? .more : .cancelled
    }

    /// Passes the counts and times of the generation on.
    func infoEvent(_ info: GenerateCompletionInfo) -> Generation { .info(info) }
}

/// Wraps the handler of an answer to stop token loops and match client
/// stop sequences without altering the underlying iterator or speculative fast paths.
struct LoopAndStopTokenLoopHandler: TokenLoopHandler {
    typealias Output = Generation

    private var base: any AnswerTokenLoopHandler
    private var loopDetector = TokenLoopDetector()
    private var stopFilter: AnswerStopFilter
    private let outcome: OSAllocatedUnfairLock<LoopAndStopOutcome>
    private var reservation: AnswerReservation?
    private let makeRoom: (_ generatedTokens: Int, _ growingTokens: Int) -> Void
    private let betweenTokens: () -> Void
    private var stoppedByFilter = false
    private var stoppedByLoop = false
    /// Whether the model ended the response itself, so that a call without its closing tag is complete.
    private var endedByModel = false

    /// Creates a handler enforcing `stopSequences` and the loop detector over `base`. `textHoldsToolCalls` says that `base` passes tool calls on as text. `makeRoom` runs on the generation thread between two tokens, each time the answer needs more room than `reservation` holds.
    init(
        base: any AnswerTokenLoopHandler,
        stopSequences: [String],
        textHoldsToolCalls: Bool,
        outcome: OSAllocatedUnfairLock<LoopAndStopOutcome>,
        reservation: AnswerReservation? = nil,
        makeRoom: @escaping (_ generatedTokens: Int, _ growingTokens: Int) -> Void = { _, _ in },
        betweenTokens: @escaping () -> Void = {}
    ) {
        self.base = base
        self.stopFilter = AnswerStopFilter(
            sequences: stopSequences, textHoldsToolCalls: textHoldsToolCalls)
        self.outcome = outcome
        self.reservation = reservation
        self.makeRoom = makeRoom
        self.betweenTokens = betweenTokens
    }

    var additionalStopTokenIDs: Set<Int> { base.additionalStopTokenIDs }
    /// Always true, because only the stop token tells this handler that the model ended the response. The base ignores the token when it has no use for it.
    var receivesStopTokens: Bool { true }
    var canEndForSteering: Bool { base.canEndForSteering }

    /// Checks for a token loop before decoding `token` and filtering content stop strings.
    mutating func onToken(
        _ token: Int,
        logProbabilities: DeferredTokenLogProbabilities?,
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        if loopDetector.observe(token) {
            stoppedByLoop = true
            outcome.withLock { $0.loopDetected = true }
            return .stop
        }
        betweenTokens()
        if let growingTokens = reservation?.addToken() {
            makeRoom(reservation?.generatedTokens ?? 0, growingTokens)
        }
        guard stopFilter.isActive else {
            let disposition = base.onToken(token, logProbabilities: logProbabilities, emit: emit)
            if disposition == .stop { endedByModel = true }
            return disposition
        }
        var filter = stopFilter
        var matched: String?
        let disposition = base.onToken(token, logProbabilities: logProbabilities) { event in
            Self.forwardEvent(event, filter: &filter, matched: &matched, emit: emit)
        }
        stopFilter = filter
        if let matched {
            stoppedByFilter = true
            outcome.withLock { $0.matchedStopSequence = matched }
            return .stop
        }
        if disposition == .stop { endedByModel = true }
        return disposition
    }

    /// Forwards stop tokens while keeping stop-sequence filtering active.
    mutating func onStopToken(
        _ token: Int,
        logProbabilities: DeferredTokenLogProbabilities?,
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        guard !stoppedByLoop, !stoppedByFilter else { return .stop }
        endedByModel = true
        guard stopFilter.isActive else {
            return base.onStopToken(token, logProbabilities: logProbabilities, emit: emit)
        }
        var filter = stopFilter
        var matched: String?
        let disposition = base.onStopToken(token, logProbabilities: logProbabilities) { event in
            Self.forwardEvent(event, filter: &filter, matched: &matched, emit: emit)
        }
        stopFilter = filter
        if let matched {
            stoppedByFilter = true
            outcome.withLock { $0.matchedStopSequence = matched }
            return .stop
        }
        return disposition
    }

    /// Flushes remaining buffered text unless generation already stopped on a loop or stop sequence.
    ///
    /// The base also completes a call that is still open. When the model did not end the response itself, the rest of that call is unknown, so it is left out.
    mutating func onGenerationEnd(emit: (sending Generation) -> Bool) -> TokenLoopDisposition {
        guard !stoppedByLoop, !stoppedByFilter else { return .more }
        let endedByModel = endedByModel
        guard stopFilter.isActive else {
            return base.onGenerationEnd { event in
                !endedByModel && Self.isToolCall(event) ? true : emit(event)
            }
        }
        var filter = stopFilter
        var matched: String?
        let disposition = base.onGenerationEnd { event in
            if !endedByModel, Self.isToolCall(event) { return true }
            return Self.forwardEvent(event, filter: &filter, matched: &matched, emit: emit)
        }
        if let matched {
            stopFilter = filter
            stoppedByFilter = true
            outcome.withLock { $0.matchedStopSequence = matched }
            return .stop
        }
        let (trailing, found) = filter.finish()
        stopFilter = filter
        if !trailing.isEmpty, !emit(.chunk(trailing)) {
            return .cancelled
        }
        if let found {
            stoppedByFilter = true
            outcome.withLock { $0.matchedStopSequence = found }
            return .stop
        }
        return disposition
    }

    /// Whether `event` is a tool call, parsed or rejected.
    private static func isToolCall(_ event: Generation) -> Bool {
        switch event {
        case .toolCall, .rejectedToolCall: true
        default: false
        }
    }

    /// Forwards the completion info event unchanged.
    func infoEvent(_ info: GenerateCompletionInfo) -> Generation {
        base.infoEvent(info)
    }

    /// Applies `filter` to content chunks and flushes pending text before tool calls.
    private static func forwardEvent(
        _ event: Generation,
        filter: inout AnswerStopFilter,
        matched: inout String?,
        emit: (sending Generation) -> Bool
    ) -> Bool {
        switch event {
        case .chunk(let text):
            let (safe, found) = filter.append(text)
            if !safe.isEmpty, !emit(.chunk(safe)) {
                return false
            }
            if let found {
                matched = found
                return false
            }
            return true
        case .toolCall, .rejectedToolCall:
            // Without tool calls in the text, nothing that was held back can complete a stop sequence.
            let trailing = filter.finish().emit
            if !trailing.isEmpty, !emit(.chunk(trailing)) {
                return false
            }
            return emit(event)
        default:
            return emit(event)
        }
    }
}
