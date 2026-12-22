import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// Deterministic random-sequence tests for `PromptCache` without a GPU or downloaded model.
/// Compares every `lease` against a simple reference oracle ("longest common prefix that is a
/// restorable length, leaving at least 1 unread token") across plain attention, recurrent,
/// sliding-window (`RotatingKVCache`), and `CacheList` layer topologies.
struct TurnCacheRandomSequenceTests {
    /// Deterministic xorshift64 PRNG so every random sequence is reproducible across CI runs.
    private struct SplitMix64 {
        var state: UInt64

        /// Returns the next deterministic 64-bit value.
        mutating func next() -> UInt64 {
            state &+= 0x9e37_79b9_7f4a_7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
            z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
            return z ^ (z >> 31)
        }

        /// Returns a deterministic integer in `0..<bound`.
        mutating func int(below bound: Int) -> Int {
            Int(next() % UInt64(bound))
        }
    }

    /// Reference model of one cached entry for oracle comparison.
    private struct ReferenceEntry {
        var tokens: [Int]
        var resumeLength: Int
        var restorableLengths: Set<Int>?
        var key: String?
        var lastUse: Int
    }

    /// Layer shapes exercised by the random-sequence tests.
    enum Topology: String, CaseIterable {
        case attentionOnly
        case mixedRecurrent
        case rotatingWindow
        case cacheListWithIndexer
        case cacheListWithWindow

        /// Builds fresh layers matching `self`.
        func makeLayers() -> [any KVCache] {
            switch self {
            case .attentionOnly:
                return [KVCacheSimple(), KVCacheSimple()]
            case .mixedRecurrent:
                return [KVCacheSimple(), MambaCache()]
            case .rotatingWindow:
                return [KVCacheSimple(), RotatingKVCache(maxSize: 16)]
            case .cacheListWithIndexer:
                return [CacheList(KVCacheSimple(), KVCacheSimple()), MambaCache()]
            case .cacheListWithWindow:
                return [CacheList(KVCacheSimple(), RotatingKVCache(maxSize: 16))]
            }
        }

        /// Fills `layers` to represent `tokenCount` tokens.
        func fill(_ layers: [any KVCache], tokenCount: Int) {
            guard tokenCount > 0 else { return }
            let values = MLXArray.zeros([1, 1, tokenCount, 4])
            for layer in layers {
                if let simple = layer as? KVCacheSimple {
                    _ = simple.update(keys: values, values: values)
                } else if let rotating = layer as? RotatingKVCache {
                    _ = rotating.update(keys: values, values: values)
                } else if let list = layer as? CacheList {
                    for index in 0..<2 {
                        _ = list[index].update(keys: values, values: values)
                    }
                } else if let mamba = layer as? MambaCache {
                    mamba.state = [MLXArray.zeros([1, 2, 4]), MLXArray.zeros([1, 2, 4])]
                }
            }
        }

        /// Whether every layer in `self` can trim arbitrarily without snapshots.
        var isFullyTrimmable: Bool {
            self == .attentionOnly || self == .cacheListWithIndexer && false
        }
    }

    /// Computes the reference oracle's best reusable prefix length and decision across `entries`.
    private static func referenceChoice(
        entries: [ReferenceEntry], tokens: [Int], key: String?
    ) -> (reused: Int, decision: PromptCache.Decision) {
        let limit = max(0, tokens.count - 1)
        var best: (reused: Int, keyMatch: Bool, lastUse: Int, decision: PromptCache.Decision)?
        for entry in entries {
            let shared = min(commonPrefixLength(entry.tokens, tokens), limit)
            let usable: Int
            if let restorable = entry.restorableLengths {
                usable = restorable.filter { $0 <= shared }.max() ?? 0
            } else {
                usable = shared
            }
            guard usable > 0 else { continue }
            let decision: PromptCache.Decision = usable >= entry.resumeLength ? .hit : .branch
            let keyMatch = key != nil && entry.key == key
            let candidate = (usable, keyMatch, entry.lastUse, decision)
            if let current = best {
                if candidate.0 > current.0
                    || (candidate.0 == current.0 && candidate.1 && !current.1)
                    || (candidate.0 == current.0 && candidate.1 == current.1 && candidate.2 > current.2)
                {
                    best = candidate
                }
            } else {
                best = candidate
            }
        }
        return best.map { ($0.reused, $0.decision) } ?? (0, .miss)
    }

    /// A layer that combines unbounded keys with a bounded part goes back to a snapshot in both parts,
    /// and a branch leaves its source unchanged. Convolution states report that they can be trimmed,
    /// so this also covers the check that tells such a cache from one with its whole history.
    @Test func mixedCacheListGoesBackToSnapshot() throws {
        let convolution = ConvolutionStatesCache(slots: 1, stateLength: 2, maximumRewind: 4)
        let layer = CacheList(KVCacheSimple(), convolution)

        /// Reads the tokens `range`, whose values are their positions.
        func read(_ range: Range<Int>) {
            let values = MLXArray(range.map { Float($0) }).reshaped(1, 1, range.count, 1)
            _ = layer[0].update(keys: values, values: values)
            let state = MLXArray([Float(range.upperBound - 2), Float(range.upperBound - 1)]).reshaped(1, 2, 1)
            (layer[1] as? ConvolutionStatesCache)?.commit(states: [state], windows: nil, count: range.count)
        }
        /// Checks that both parts of `entry` hold exactly the first `length` tokens.
        func expect(_ entry: PromptCache.Entry, holds length: Int) throws {
            let list = try #require(entry.layers[0] as? CacheList)
            #expect(list[0].offset == length && list[1].offset == length)
            #expect(list[0].state[0].asArray(Float.self) == (0..<length).map { Float($0) })
            #expect(list[1].state[0].asArray(Float.self) == [Float(length - 2), Float(length - 1)])
        }

        let entry = PromptCache.Entry(layers: [layer])
        #expect(entry.snapshotLayers == [0])
        read(0..<6)
        entry.tokens = Array(0..<6)
        entry.takeSnapshot()
        // The snapshot holds the convolution state alone, not a second copy of the keys.
        #expect(entry.snapshots[0].bytes == 2 * MemoryLayout<Float>.size)
        read(6..<16)
        entry.tokens = Array(0..<16)

        try expect(entry.branch(at: 6), holds: 6)
        try expect(entry, holds: 16)
        entry.restore(to: 6)
        try expect(entry, holds: 6)
        // A second restore proves that the first one did not use up the snapshot.
        read(6..<8)
        entry.tokens = Array(0..<8)
        entry.restore(to: 6)
        try expect(entry, holds: 6)
        #expect(!DiskCache.supports(entry.layers, snapshotLayers: entry.snapshotLayers))
    }

    /// Runs 80 random operations (prompts, branches, cancels, evictions) per topology and checks
    /// every lease against the reference oracle.
    @Test(arguments: Topology.allCases)
    func randomSequencesMatchReferenceOracle(topology: Topology) throws {
        var rng = SplitMix64(state: 0xC0FFEE ^ UInt64(topology.rawValue.hashValue.magnitude))
        // Keep a generous byte budget so eviction timing is driven explicitly by our shed/evict steps.
        let cache = PromptCache(budget: 1 << 30)
        var reference: [ReferenceEntry] = []
        var conversations: [[Int]] = [
            Array(1...24),
            Array(1...12) + Array(100...115),
            Array(200...220),
        ]
        var nextClock = 1

        for step in 0..<80 {
            let action = rng.int(below: 10)
            // Occasional shed or full eviction.
            if action == 0 && reference.count > 1 {
                _ = cache.shed()
                if let latest = reference.max(by: { $0.lastUse < $1.lastUse }) {
                    reference = [latest]
                }
                continue
            }
            if action == 1 && !reference.isEmpty {
                _ = cache.evictAll()
                reference.removeAll()
                continue
            }

            // Pick an existing conversation prefix and extend or branch it.
            let baseIndex = rng.int(below: conversations.count)
            let base = conversations[baseIndex]
            let cut = rng.int(below: max(1, base.count)) + 1
            let extra = (0..<(rng.int(below: 8) + 2)).map { _ in 300 + rng.int(below: 50) }
            let prompt = Array(base.prefix(cut)) + extra
            let key = rng.int(below: 3) == 0 ? "conv-\(baseIndex)" : nil

            let expected = Self.referenceChoice(entries: reference, tokens: prompt, key: key)
            let lease = try cache.lease(tokens: prompt, key: key) { topology.makeLayers() }
            #expect(
                lease.reused == expected.reused,
                "\(topology.rawValue) step \(step): reused \(lease.reused) != expected \(expected.reused)")
            #expect(
                lease.decision == expected.decision,
                "\(topology.rawValue) step \(step): decision \(lease.decision) != expected \(expected.decision)")

            // On a hit, the reference entry is taken out of the pool until stored back.
            if lease.decision == .hit {
                if let index = reference.firstIndex(where: {
                    let shared = min(commonPrefixLength($0.tokens, prompt), max(0, prompt.count - 1))
                    let usable = $0.restorableLengths.map { $0.filter { $0 <= shared }.max() ?? 0 } ?? shared
                    return usable == lease.reused && usable >= $0.resumeLength
                }) {
                    reference.remove(at: index)
                }
            }

            // Simulate prefill of remaining tokens + snapshot at resume point (or mid-prefill cancel).
            let cancelled = rng.int(below: 5) == 0
            let resumeLength = max(1, prompt.count - 2)
            let entry = lease.entry
            let remaining = prompt.count - lease.reused
            topology.fill(entry.layers, tokenCount: remaining)

            if cancelled {
                // Cancelled before reaching any snapshot leaves entry unresumable if it has snapshot layers.
                if !entry.snapshotLayers.isEmpty {
                    if lease.reused > 0 {
                        entry.restore(to: lease.reused)
                        entry.tokens = Array(prompt.prefix(lease.reused))
                        entry.resumeLength = lease.reused
                        entry.lastUse = nextClock
                        nextClock += 1
                        cache.store(entry)
                        reference.append(
                            ReferenceEntry(
                                tokens: entry.tokens, resumeLength: entry.resumeLength,
                                restorableLengths: Set(entry.snapshots.map(\.length)),
                                key: entry.key, lastUse: entry.lastUse))
                    } else {
                        // Dropped on cancel before any snapshot.
                        entry.tokens = []
                        cache.finish(entry, failure: MLXFailure())
                    }
                } else {
                    entry.tokens = prompt
                    entry.resumeLength = prompt.count
                    entry.lastUse = nextClock
                    nextClock += 1
                    cache.store(entry)
                    reference.append(
                        ReferenceEntry(
                            tokens: entry.tokens, resumeLength: entry.resumeLength,
                            restorableLengths: nil, key: entry.key, lastUse: entry.lastUse))
                }
                continue
            }

            // Normal completion: record snapshot at resumeLength when needed, then store.
            if !entry.snapshotLayers.isEmpty {
                entry.tokens = Array(prompt.prefix(resumeLength))
                entry.takeSnapshot()
                entry.keepSnapshots(at: [resumeLength])
            }
            entry.tokens = prompt
            entry.resumeLength = resumeLength
            entry.lastUse = nextClock
            nextClock += 1
            cache.store(entry)
            conversations[baseIndex] = prompt

            // Mirror cache's actual restorable lengths (including any earlier preserved snapshots).
            reference.append(
                ReferenceEntry(
                    tokens: entry.tokens, resumeLength: entry.resumeLength,
                    restorableLengths: entry.restorableLengths.map(Set.init),
                    key: entry.key, lastUse: entry.lastUse))
        }

        // Cache entries count must stay in sync with our reference pool.
        #expect(cache.entries.count == reference.count)
    }
}
