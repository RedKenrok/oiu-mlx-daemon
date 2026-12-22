import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// CPU-only tests for speculative sampling distribution invariance and engine-ownership invariants
/// (lease completion, retained per-component memory measurements).
struct SpeculativeSamplingTests {
    /// Speculative acceptance/rejection sampling (standard Leviathan et al. rule) with fixed target
    /// probabilities keeps the exact target distribution under:
    /// 1. plain categorical sampling,
    /// 2. speculative head drafting,
    /// 3. forced always-wrong context copy,
    /// 4. forced fully-accepted context copy, and
    /// 5. repetition penalty applied equally to both plain and speculative verification.
    @Test func speculativeSamplingAndContextCopiesPreserveTargetDistribution() {
        let vocab = 8
        let baseLogits: [Double] = [1.8, 1.4, 1.0, 0.7, 0.4, 0.1, -0.3, -0.8]

        /// Softmax over `logits` (optionally applying a repetition penalty to `penalizedToken`).
        func targetDistribution(penalizedToken: Int? = nil, penalty: Double = 1.0) -> [Double] {
            var adjusted = baseLogits
            if let token = penalizedToken, penalty != 1.0 {
                adjusted[token] = adjusted[token] > 0 ? adjusted[token] / penalty : adjusted[token] * penalty
            }
            let maximum = adjusted.max() ?? 0
            let exps = adjusted.map { exp($0 - maximum) }
            let sum = exps.reduce(0, +)
            return exps.map { $0 / sum }
        }

        /// Deterministic xorshift64 uniform float in [0, 1).
        struct PRNG {
            var state: UInt64
            mutating func uniform() -> Double {
                state &+= 0x9e37_79b9_7f4a_7c15
                var z = state
                z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
                z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
                let value = z ^ (z >> 31)
                return Double(value >> 11) / Double(1 << 53)
            }
            mutating func sample(_ probs: [Double]) -> Int {
                let u = uniform()
                var cumulative = 0.0
                for (index, p) in probs.enumerated() {
                    cumulative += p
                    if u < cumulative { return index }
                }
                return probs.count - 1
            }
        }

        /// One speculative verification draw: accepts `draft` with `min(1, p(draft)/q(draft))`,
        /// otherwise draws from normalized `max(0, p - q)`.
        func speculativeDraw(target p: [Double], draft q: [Double], rng: inout PRNG) -> Int {
            let proposed = rng.sample(q)
            let acceptProb = q[proposed] > 0 ? min(1.0, p[proposed] / q[proposed]) : 0.0
            if rng.uniform() < acceptProb { return proposed }
            var residual = zip(p, q).map { max(0.0, $0 - $1) }
            let sum = residual.reduce(0, +)
            guard sum > 0 else { return rng.sample(p) }
            residual = residual.map { $0 / sum }
            return rng.sample(residual)
        }

        /// Total variation distance between empirical frequencies and exact `expected` probabilities.
        func totalVariationDistance(counts: [Int], expected: [Double]) -> Double {
            let total = Double(counts.reduce(0, +))
            return 0.5 * zip(counts, expected).reduce(0.0) { $0 + abs(Double($1.0) / total - $1.1) }
        }

        let sampleCount = 40_000
        let tolerance = 0.015
        let plainTarget = targetDistribution()

        // 1. Plain sampling.
        var rng = PRNG(state: 101)
        var plainCounts = Array(repeating: 0, count: vocab)
        for _ in 0..<sampleCount { plainCounts[rng.sample(plainTarget)] += 1 }
        #expect(totalVariationDistance(counts: plainCounts, expected: plainTarget) < tolerance)

        // 2. Speculative head drafts (skewed draft distribution).
        let headDraft: [Double] = [0.40, 0.20, 0.15, 0.10, 0.05, 0.04, 0.03, 0.03]
        rng = PRNG(state: 202)
        var headCounts = Array(repeating: 0, count: vocab)
        for _ in 0..<sampleCount { headCounts[speculativeDraw(target: plainTarget, draft: headDraft, rng: &rng)] += 1 }
        #expect(totalVariationDistance(counts: headCounts, expected: plainTarget) < tolerance)

        // 3. Forced always-wrong context copy (point mass on lowest-probability token 7).
        var alwaysWrongDraft = Array(repeating: 0.0, count: vocab)
        alwaysWrongDraft[7] = 1.0
        rng = PRNG(state: 303)
        var wrongCopyCounts = Array(repeating: 0, count: vocab)
        for _ in 0..<sampleCount {
            wrongCopyCounts[speculativeDraw(target: plainTarget, draft: alwaysWrongDraft, rng: &rng)] += 1
        }
        #expect(totalVariationDistance(counts: wrongCopyCounts, expected: plainTarget) < tolerance)

        // 4. Forced fully-accepted context copy (exact match to target distribution).
        rng = PRNG(state: 404)
        var exactCopyCounts = Array(repeating: 0, count: vocab)
        for _ in 0..<sampleCount {
            exactCopyCounts[speculativeDraw(target: plainTarget, draft: plainTarget, rng: &rng)] += 1
        }
        #expect(totalVariationDistance(counts: exactCopyCounts, expected: plainTarget) < tolerance)

        // 5. Repetition penalty applied identically to plain and speculative verification.
        let penalizedTarget = targetDistribution(penalizedToken: 0, penalty: 1.5)
        rng = PRNG(state: 505)
        var penalizedSpecCounts = Array(repeating: 0, count: vocab)
        for _ in 0..<sampleCount {
            penalizedSpecCounts[speculativeDraw(target: penalizedTarget, draft: headDraft, rng: &rng)] += 1
        }
        #expect(totalVariationDistance(counts: penalizedSpecCounts, expected: penalizedTarget) < tolerance)
    }

    /// Verifies `PromptCache.finish(_:prefillCompleted:failure:)` and `discard(_:)` are idempotent:
    /// `discard` after `finish` leaves the stored entry intact, while `discard` on an unfinished
    /// lease drops it cleanly.
    @Test func leaseCompletionAndDiscardAreIdempotent() {
        let cache = PromptCache(budget: 1 << 20)
        let lease1 = cache.lease(tokens: [1, 2, 3, 4], key: nil) { [] }
        lease1.entry.tokens = [1, 2, 3, 4]
        cache.finish(lease1, prefillCompleted: true, failure: MLXFailure())
        #expect(lease1.isCompleted)
        #expect(cache.entries.count == 1)
        // A deferred discard after explicit completion must be a no-op.
        cache.discard(lease1)
        #expect(cache.entries.count == 1)

        // An unfinished lease discarded on an abnormal exit never enters the cache.
        let lease2 = cache.lease(tokens: [5, 6, 7], key: nil) { [] }
        lease2.entry.tokens = [5, 6, 7]
        cache.discard(lease2)
        #expect(lease2.isCompleted)
        #expect(cache.entries.count == 1)
        #expect(cache.entries[0].tokens == [1, 2, 3, 4])
    }

    /// A lookup table that stays in the checkpoint file takes no room from the cached prompts, even when
    /// it is larger than the GPU working set. Memory that the model really holds does.
    @Test func backedTablesDoNotPushPromptsOutOfMemory() {
        /// Returns how many cached prompts leave memory for a new prompt when MLX reports `activeMemory`.
        func moved(activeMemory: Int) -> Int {
            let cache = PromptCache(budget: 1 << 20)
            for start in [100, 200] {
                let entry = PromptCache.Entry(layers: [KVCacheSimple()])
                entry.tokens = Array(start..<start + 10)
                cache.store(entry)
            }
            let governor = EngineMemoryGovernor(
                backedTableBytes: 13 << 30, cacheBudgetBytes: 1 << 20, residentTokenLimit: nil,
                memoryGuard: .balanced, workingSetBytes: 10 << 30)
            return governor.makeRoomForRequest(
                prompt: RenderedPrompt(tokens: [1, 2, 3], primedReasoning: false), key: nil, answerTokens: 1,
                cache: cache, hasDrafter: false, snapshotInterval: 0, activeMemory: activeMemory)
        }
        #expect(moved(activeMemory: 21 << 30) == 0)
        #expect(moved(activeMemory: 23 << 30) == 2)
    }

    /// Verifies `EngineMemoryGovernor` measures target growth, drafter growth, snapshots, and step
    /// peak separately and retains those last valid measurements after every cache entry is evicted.
    @Test func memoryGovernorRetainsSeparateMeasurementsAfterEviction() {
        let attention = KVCacheSimple()
        _ = attention.update(
            keys: MLXArray.zeros([1, 2, 10, 16], dtype: .float16),
            values: MLXArray.zeros([1, 2, 10, 16], dtype: .float16))
        let recurrent = MambaCache()
        recurrent[0] = MLXArray.zeros([1, 4, 16], dtype: .float16)

        let drafterLayer = KVCacheSimple()
        _ = drafterLayer.update(
            keys: MLXArray.zeros([1, 1, 9, 16], dtype: .float16),
            values: MLXArray.zeros([1, 1, 9, 16], dtype: .float16))

        let cache = PromptCache(budget: 1 << 20)
        let entry = PromptCache.Entry(layers: [attention, recurrent])
        entry.tokens = Array(1...10)
        entry.takeSnapshot()
        let drafter = PromptCache.Drafter(layers: [drafterLayer])
        drafter.boundaries[10] = MLXArray.zeros([1, 1, 16], dtype: .float16)
        entry.drafter = drafter
        cache.store(entry)

        let governor = EngineMemoryGovernor(
            backedTableBytes: 4 << 30, cacheBudgetBytes: 512 << 20, residentTokenLimit: 4096,
            memoryGuard: .balanced, workingSetBytes: 24 << 30)
        _ = governor.recordWarmUpPeak(peakMemory: 6 << 30, activeMemory: 5 << 30)
        governor.recordMeasurements(from: cache)

        let targetBefore = governor.targetBytesPerToken
        let drafterBefore = governor.drafterBytesPerToken
        let snapshotBefore = governor.snapshotBytes
        #expect((targetBefore ?? 0) > 0)
        #expect((drafterBefore ?? 0) > 0)
        #expect(snapshotBefore > 0)
        #expect(governor.stepReserveBytes == 1 << 30)

        // Evict every entry; the governor must retain all separate measurements.
        _ = cache.evictAll()
        let facts = governor.facts(from: cache)
        #expect(facts.cachedBytes == 0)
        #expect(facts.targetBytesPerToken == targetBefore)
        #expect(facts.drafterBytesPerToken == drafterBefore)
        #expect(facts.snapshotBytes == snapshotBefore)
        #expect(facts.bytesPerToken == (targetBefore ?? 0) + (drafterBefore ?? 0))
    }
}
