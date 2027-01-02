import Foundation
import MLX
import MLXLMCommon
import OIUPrompt
import OIUProtocol

/// Prompt prefill, snapshot scheduling, MTP stream prefill, and whole-prompt logit processing.
extension Engine {
    /// Builds an `LMInput` for `range` of `prompt`, attaching only the preprocessed images whose
    /// token spans fall within `range`.
    static func makeInput(prompt: RenderedPrompt, imagePayload: PromptImagePayload? = nil, range: Range<Int>) -> LMInput
    {
        let slice = Array(prompt.tokens[range])
        let image = imagePayload?.slice(in: range)
        return LMInput(text: LMInput.Text(tokens: MLXArray(slice)), image: image)
    }

    /// Reads the prompt from the end of the cached start up to its last snapshot
    /// point, taking a snapshot at each point, and returns the position reached.
    ///
    /// The token iterator reads the rest of the prompt, at least one token, because
    /// it needs a token to predict the next one.
    ///
    /// With an MTP head, the head's cache follows: it reads each part with the model's streams.
    /// When that fails, the entry drops the head's cache and the request drafts only copies.
    /// After each part it throws the MLX error in `failure`, if there is one.
    /// `betweenParts` runs before each part, when no step of the model runs, and may free memory.
    static func readToSnapshots(
        _ prompt: RenderedPrompt, from lease: PromptCache.Lease, model: any LanguageModel, stepSize: Int,
        snapshotInterval: Int, maxOptionalSnapshotBytes: Int = Int.max,
        imagePayload: PromptImagePayload? = nil,
        drafter: (any ResumableMTPDrafterModel)? = nil, failure: MLXFailure? = nil,
        stopCheck: (@Sendable () -> Bool)? = nil, betweenParts: () -> Void = {}
    ) throws -> Int {
        let entry = lease.entry
        entry.resumeLength = prompt.resumeLength ?? prompt.tokens.count
        entry.stableStart = prompt.stableStart
        // A copy of an entry, or one from the disk cache, that starts at the end of the system prompt belongs to another conversation. The entry itself is only taken again after a request that was cancelled there.
        if lease.decision != .hit, lease.reused > 0, lease.reused == prompt.stableStart {
            entry.stableStartIsShared = true
        }
        let mandatoryPoints = Set(prompt.snapshotPoints.filter { $0 < prompt.tokens.count })
        if !mandatoryPoints.isEmpty {
            var preferred = entry.persistentPointLengths ?? []
            preferred.formUnion(mandatoryPoints)
            entry.persistentPointLengths = preferred
        }
        let optionalPoints = Set(resumePoints(prompt, interval: snapshotInterval)).subtracting(mandatoryPoints)
        var position = lease.reused
        var targetState: LMOutput.State? = position > 0 ? entry.states[position] : nil
        let points = snapshotPoints(prompt, after: position, interval: snapshotInterval)
        let keepsStatesInside = canKeepStatesInsidePart(prompt, entry: entry, model: model)
        for point in points {
            // The part that ends at a later point also takes the snapshot of this one. The points of
            // the interval still end a part, so that memory can come free there.
            let isIntervalPoint = snapshotInterval > 0 && point.isMultiple(of: snapshotInterval)
            if keepsStatesInside, mandatoryPoints.contains(point), !isIntervalPoint, point != points.last { continue }
            let innerPoints = points.filter { position < $0 && $0 < point }
            try Task.checkCancellation()
            if stopCheck?() == true { throw APIError.memoryPressure }
            betweenParts()
            if let drafter, let track = entry.drafter {
                var chunkStart = position
                // Groups take as many chunks as the budget allows. Until a prefill has measured
                // the bytes of the streams per token, the first group is one chunk.
                var groupTokens =
                    track.streamBytesPerToken.map { drafterGroupTokens(stepSize: stepSize, bytesPerToken: $0) }
                    ?? stepSize
                while chunkStart < point {
                    try Task.checkCancellation()
                    if stopCheck?() == true { throw APIError.memoryPressure }
                    betweenParts()
                    let chunkEnd = prefillChunkEnd(
                        from: chunkStart, upTo: point, stepSize: groupTokens, imageRanges: prompt.imageRanges)
                    let chunkRange = chunkStart..<chunkEnd
                    let chunkTokens = prompt.tokens[chunkRange]
                    let chunkInput = makeInput(prompt: prompt, imagePayload: imagePayload, range: chunkRange)
                    // The head reads the model's streams of a whole group at once. A group bounds the
                    // memory of those streams, and a group of several chunks lets the model's own
                    // prefill overlap the GPU work of one chunk with building the next, and read the
                    // next chunk's n-gram rows ahead. One chunk per group cost Qwen4 about 1.5 s per
                    // 21,000 tokens on an M6.
                    let (streams, positionDeltas, updatedState) = try prefillWithStreams(
                        chunkInput, tokenCount: chunkTokens.count, model: model, cache: entry.layers,
                        state: targetState, stepSize: stepSize, targetLayerIds: drafter.targetLayerIds)
                    targetState = updatedState
                    if let streams, chunkTokens.count > 0 {
                        let bytesPerToken = streams.nbytes / chunkTokens.count
                        track.streamBytesPerToken = bytesPerToken
                        groupTokens = drafterGroupTokens(stepSize: stepSize, bytesPerToken: bytesPerToken)
                    }
                    let extended = streams.map { streams in
                        extend(
                            track, drafter: drafter, model: model, tokens: chunkTokens, streams: streams,
                            positionDeltas: positionDeltas, next: prompt.tokens[chunkEnd])
                    }
                    if chunkStart > position {
                        track.boundaries.removeValue(forKey: chunkStart)
                    }
                    if extended != true {
                        entry.drafter = nil
                        if chunkEnd < point {
                            let remainingInput = makeInput(
                                prompt: prompt, imagePayload: imagePayload, range: chunkEnd..<point)
                            targetState = try prefill(
                                remainingInput, model: model, cache: entry.layers, state: targetState,
                                stepSize: stepSize)
                        }
                        break
                    }
                    chunkStart = chunkEnd
                }
            } else {
                entry.keepStates(at: innerPoints, after: position)
                let range = position..<point
                let segmentInput = makeInput(prompt: prompt, imagePayload: imagePayload, range: range)
                do {
                    targetState = try prefill(
                        segmentInput, model: model, cache: entry.layers, state: targetState, stepSize: stepSize)
                } catch {
                    // A cancelled request keeps the snapshots that it reached. The cache cuts the entry back to the last one.
                    if failure?.message == nil, let reached = entry.takeSnapshots(at: innerPoints) {
                        entry.tokens = Array(prompt.cacheKeys[..<reached])
                    }
                    throw error
                }
            }
            entry.drafter?.keepWindow(at: point)
            try failure?.check(promptTokens: prompt.tokens.count)
            entry.takeSnapshots(at: innerPoints)
            entry.tokens = Array(prompt.cacheKeys[..<point])
            if let targetState, !targetState.isEmpty {
                entry.states[point] = targetState
            }
            entry.takeSnapshot()
            entry.keepSnapshots(
                mandatory: mandatoryPoints, optional: optionalPoints, maxOptionalBytes: maxOptionalSnapshotBytes)
            position = point
            if stopCheck?() == true { throw APIError.memoryPressure }
        }
        entry.keepSnapshots(
            mandatory: mandatoryPoints, optional: optionalPoints, maxOptionalBytes: maxOptionalSnapshotBytes)
        return position
    }

    /// Whether one part of the prompt can also take the snapshots at points inside it.
    ///
    /// Each part is a pass through all layers. With streamed experts, a short pass reads many of
    /// them for few tokens, so fewer passes save time.
    static func canKeepStatesInsidePart(
        _ prompt: RenderedPrompt, entry: PromptCache.Entry, model: any LanguageModel
    ) -> Bool {
        #if OIU_REQUIRED_PATCHES_ONLY
            return false
        #else
            // The head and a state of the model itself are only known where a part ends.
            return model is any StatePointModel && entry.drafter == nil && entry.states.isEmpty
                && prompt.imageRanges.isEmpty && entry.snapshotLayers.allSatisfy { entry.layers[$0] is MambaCache }
        #endif
    }

    /// The tokens of one group the MTP head reads at once, when the model's streams take
    /// `bytesPerToken`: as many whole prefill chunks as fit in `budgetBytes`, and at least one.
    /// The budget defaults to 1/64 of the GPU working set (about 420 MB on a 32 GB Mac and 90 MB
    /// on an 8 GB one), so the streams stay a small part of the memory a prompt may use.
    static func drafterGroupTokens(
        stepSize: Int, bytesPerToken: Int,
        budgetBytes: Int = (GPU.maxRecommendedWorkingSetBytes() ?? (4 << 30)) / 64
    ) -> Int {
        guard stepSize > 0 else { return Int.max }
        let chunkBytes = max(bytesPerToken, 1) * stepSize
        return stepSize * max(budgetBytes / chunkBytes, 1)
    }

    /// Computes the next prefill chunk end between `start` and `limit`, advancing by `stepSize`
    /// without splitting inside an image token span.
    static func prefillChunkEnd(
        from start: Int, upTo limit: Int, stepSize: Int, imageRanges: [Range<Int>]
    ) -> Int {
        guard stepSize > 0, limit - start > stepSize else { return limit }
        var end = start + stepSize
        if let enclosing = imageRanges.first(where: { $0.lowerBound < end && end < $0.upperBound }) {
            end = min(enclosing.upperBound, limit)
        }
        return end
    }

    /// Reads `input` into `cache` like `prefill`, and returns the model's hidden states / streams
    /// for every token, optional M-RoPE position deltas, and updated persistent target state.
    static func prefillWithStreams(
        _ input: LMInput, tokenCount: Int, model: any LanguageModel, cache: [any KVCache],
        state incomingState: LMOutput.State? = nil, stepSize: Int,
        targetLayerIds: [Int]? = nil
    ) throws -> (streams: MLXArray?, positionDeltas: MLXArray?, targetState: LMOutput.State?) {
        var state = incomingState ?? LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpTargetLayerIdsKey] = targetLayerIds
        var streams: MLXArray?
        var positionDeltas: MLXArray?
        var outState: LMOutput.State?
        switch try model.prepare(input, cache: cache, state: state, prefill: PrefillParameters(stepSize: stepSize)) {
        case .tokens(let rest):
            if rest.tokens.size > 0 {
                let output = model(LMInput.Text(tokens: rest.tokens.reshaped([1, -1])), cache: cache, state: state)
                outState = output.state
                // Only the rows of this last forward come back, which is every token only
                // when the model's own prepare read none of them.
                if rest.tokens.size == tokenCount {
                    streams = output.state?[mtpLastHiddenStatesKey]
                    positionDeltas = output.state?[mtpPositionDeltasKey]
                }
            }
        case .logits(let output):
            outState = output.state
            streams = output.state?[mtpLastHiddenStatesKey]
            positionDeltas = output.state?[mtpPositionDeltasKey]
        }
        let persisted = persistentTargetState(from: outState ?? incomingState)
        var arraysToEval: [MLXArray] = []
        for layer in cache { arraysToEval.append(contentsOf: layer.state) }
        if let persisted, let stateArrays = try? persisted.serializedArrays() {
            arraysToEval.append(contentsOf: stateArrays.values)
        }
        if !arraysToEval.isEmpty { eval(arraysToEval) }
        guard let streams, streams.ndim == 3, streams.dim(1) >= tokenCount else {
            return (nil, positionDeltas, persisted)
        }
        return (streams, positionDeltas, persisted)
    }

    /// Adds the prompt part `tokens` to the MTP head's cache, with the model's `streams` for
    /// those tokens, and keeps the streams of the last token for the next part. `next` is the
    /// prompt token after the part. The head drafts it, and the draft is dropped again.
    static func extend(
        _ track: PromptCache.Drafter, drafter: any ResumableMTPDrafterModel, model: any LanguageModel,
        tokens: ArraySlice<Int>, streams: MLXArray, positionDeltas: MLXArray? = nil, next: Int
    ) -> Bool {
        let start = tokens.startIndex
        let end = tokens.endIndex
        let suffix = MLXArray(Array(tokens))
        let bonus = MLXArray([Int32(next)])
        let sampler = ArgMaxSampler()
        var state = MTPDrafterState(cache: track.layers, nextPosition: max(start - 1, 0))
        if start == 0 {
            drafter.prepareDrafterState(
                target: model, promptTokens: suffix, targetHidden: streams, firstBonus: bonus,
                positionDeltas: positionDeltas, state: &state, sampler: sampler)
        } else {
            guard let boundary = track.boundaries[start], track.heldTokens == start - 1,
                drafter.resumeDrafterState(
                    target: model, suffixTokens: suffix, suffixTargetHidden: streams,
                    targetBoundaryHidden: boundary, firstBonus: bonus, positionDeltas: positionDeltas,
                    state: &state, sampler: sampler)
            else { return false }
        }
        // A slice shares the buffer of the streams of the whole part, so a computed copy keeps
        // only the last token's streams alive.
        let last = streams[0..., (tokens.count - 1)..<tokens.count, 0...] * MLXArray(1, dtype: streams.dtype)
        guard
            drafter.finalizeDrafterState(
                target: model, targetBoundaryHidden: last, targetProcessedTokenCount: end, discardedTargetTokens: 0,
                positionDeltas: positionDeltas, state: &state)
        else { return false }
        track.layers = state.cache
        track.boundaries[end] = last
        eval(track.layers.flatMap(\.state) + [last])
        return true
    }

    /// The lengths at which a later request may resume this prompt: the renderer's
    /// points and the multiples of `interval`, never landing inside an image token span.
    static func resumePoints(_ prompt: RenderedPrompt, interval: Int) -> [Int] {
        var points = Set(prompt.snapshotPoints)
        if interval > 0 {
            for rawPoint in stride(from: interval, to: prompt.tokens.count, by: interval) {
                if let enclosing = prompt.imageRanges.first(where: {
                    $0.lowerBound < rawPoint && rawPoint < $0.upperBound
                }) {
                    points.insert(enclosing.upperBound)
                } else {
                    points.insert(rawPoint)
                }
            }
        }
        return points.filter { point in
            point < prompt.tokens.count
                && !prompt.imageRanges.contains { $0.lowerBound < point && point < $0.upperBound }
        }.sorted()
    }

    /// The positions after `start` where the cache takes a snapshot while the prompt is read.
    ///
    /// The end of the last message is where the next step of an agent loop
    /// resumes. The end of the stable start (system prompt and tools) is what
    /// subagents and new conversations in the same project share. The extra points
    /// every `interval` tokens keep most of a long prompt's work when the
    /// request is cancelled or when a conversation changes in the middle. A model
    /// whose layers can all be cut back takes snapshots without copies, which mark
    /// where the disk cache cuts its segments.
    static func snapshotPoints(_ prompt: RenderedPrompt, after start: Int, interval: Int) -> [Int] {
        resumePoints(prompt, interval: interval).filter { $0 > start }
    }

    /// Reads `tokens` into `cache` without sampling, in chunks of `stepSize`, returning any
    /// persistent model state emitted by the forward pass.
    @discardableResult
    static func prefill(
        _ tokens: ArraySlice<Int>, model: any LanguageModel, cache: [any KVCache],
        state: LMOutput.State? = nil, stepSize: Int
    ) throws -> LMOutput.State? {
        guard !tokens.isEmpty else { return state }
        return try prefill(
            LMInput(tokens: MLXArray(Array(tokens))), model: model, cache: cache, state: state, stepSize: stepSize)
    }

    /// Reads `input` (text or multimodal) into `cache` without sampling, in chunks of `stepSize`,
    /// returning any persistent target model state (such as VLM M-RoPE position deltas).
    @discardableResult
    static func prefill(
        _ input: LMInput, model: any LanguageModel, cache: [any KVCache],
        state incomingState: LMOutput.State? = nil, stepSize: Int
    ) throws -> LMOutput.State? {
        guard input.text.tokens.size > 0 else { return incomingState }
        var outState: LMOutput.State?
        switch try model.prepare(
            input, cache: cache, state: incomingState, prefill: PrefillParameters(stepSize: stepSize))
        {
        case .tokens(let rest):
            if rest.tokens.size > 0 {
                let output = model(
                    LMInput.Text(tokens: rest.tokens.reshaped([1, -1])), cache: cache, state: incomingState)
                outState = output.state
            }
        case .logits(let output):
            outState = output.state
        }
        let persisted = persistentTargetState(from: outState ?? incomingState)
        var arraysToEval: [MLXArray] = []
        for layer in cache { arraysToEval.append(contentsOf: layer.state) }
        if let persisted, let stateArrays = try? persisted.serializedArrays() {
            arraysToEval.append(contentsOf: stateArrays.values)
        }
        if !arraysToEval.isEmpty { eval(arraysToEval) }
        return persisted
    }
}

/// Hands the whole prompt to the logit processors.
///
/// Penalties such as the presence penalty look at the last tokens of the prompt.
/// With a cache, the token iterator only reads the part of the prompt after the
/// cached start, and would give the processors only that part. The sampling would
/// then differ from a request without a cache.
struct WholePromptProcessor: LogitProcessor {
    var inner: any LogitProcessor
    let wholePrompt: MLXArray

    /// Lets the drafts be checked together when the wrapped processors allow it. Without this, each draft waits for the GPU.
    var supportsDraftReplay: Bool { inner.supportsDraftReplay }

    mutating func prompt(_ prompt: MLXArray) {
        inner.prompt(wholePrompt)
    }

    func process(logits: MLXArray) -> MLXArray {
        inner.process(logits: logits)
    }

    mutating func didSample(token: MLXArray) {
        inner.didSample(token: token)
    }

    mutating func didEmit(token: Int) {
        inner.didEmit(token: token)
    }

    mutating func finalizeGeneration() {
        inner.finalizeGeneration()
    }

    func removingAll(where shouldBeRemoved: (any LogitProcessor) -> Bool) -> (any LogitProcessor)? {
        inner.removingAll(where: shouldBeRemoved).map { WholePromptProcessor(inner: $0, wholePrompt: wholePrompt) }
    }

    func copy() -> WholePromptProcessor {
        WholePromptProcessor(inner: inner.copy(), wholePrompt: wholePrompt)
    }
}
