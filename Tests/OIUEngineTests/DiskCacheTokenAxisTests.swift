import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// A cache of one row per token `[B, T, D]`, like Qwen4's indexer keys, with an optional second
/// array of the same rows, like the positions the indexer keeps after an image.
final class TokenRowsCache: BaseKVCache, TokenSegmentableKVCache {
    override class var serializedClassName: String? { "OIUCoreTests.TokenRowsCache" }

    var rows: MLXArray?
    var extra: MLXArray?
    var isTokenSegmentable: Bool { true }

    override init() {
        // A `CacheList` restores its children by their registered name.
        try? registerKVCacheType(TokenRowsCache.self)
        super.init()
    }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        let cache = TokenRowsCache()
        cache.state = state
        return cache
    }

    /// Adds the rows of the tokens `range`, each holding its position.
    func append(_ range: Range<Int>) {
        let new = MLXArray(range.map(Float.init)).reshaped([1, range.count, 1])
        rows = rows.map { concatenated([$0, new], axis: 1) } ?? new
        if let extra { self.extra = concatenated([extra, new], axis: 1) }
        offset += range.count
    }

    override var state: [MLXArray] {
        get { [rows, extra].compactMap { $0?[0..., ..<offset, 0...] } }
        set {
            rows = newValue.first
            extra = newValue.count > 1 ? newValue[1] : nil
            offset = rows?.dim(1) ?? 0
        }
    }

    override var isTrimmable: Bool { true }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        let trimmed = min(max(n, 0), offset)
        offset -= trimmed
        return trimmed
    }

    override func copy() -> any KVCache {
        let copy = TokenRowsCache()
        copy.state = state
        return copy
    }
}

/// The disk cache with layers like Qwen4's: attention keys and indexer keys in one `CacheList`,
/// a recurrent layer, and the MTP head's cache.
struct DiskCacheTokenAxisTests {
    /// An entry with a `CacheList` of 4-D attention keys and 3-D rows, and a recurrent layer,
    /// that has read `tokens` with a snapshot after each length in `snapshots`. With
    /// `extraFrom`, the rows cache starts to keep a second array at that length.
    static func entry(tokens: [Int], snapshots: [Int], extraFrom: Int? = nil) -> PromptCache.Entry {
        let attention = KVCacheSimple()
        let rows = TokenRowsCache()
        let recurrent = MambaCache()
        let entry = PromptCache.Entry(layers: [CacheList(attention, rows), recurrent])
        var position = 0
        for length in snapshots + [tokens.count] where length > position {
            if let extraFrom, extraFrom <= position, rows.extra == nil {
                rows.extra = rows.rows
            }
            let values = MLXArray((position..<length).map(Float.init)).reshaped([1, 1, length - position, 1])
            _ = attention.update(keys: values, values: values)
            rows.append(position..<length)
            recurrent[0] = MLXArray([Float(length)])
            recurrent[1] = MLXArray([Float(length)])
            entry.tokens = Array(tokens[..<length])
            if snapshots.contains(length) { entry.takeSnapshot() }
            position = length
        }
        return entry
    }

    /// Fresh layers of the same types, as the model would make them.
    static func freshLayers() -> [any KVCache] {
        [CacheList(KVCacheSimple(), TokenRowsCache()), MambaCache()]
    }

    /// The MTP head's cache for an entry of `length` tokens: one row less than the entry, with
    /// the streams kept at each of `boundaries`.
    static func drafter(length: Int, boundaries: [Int]) -> PromptCache.Drafter {
        let keys = KVCacheSimple()
        let values = MLXArray((0..<(length - 1)).map(Float.init)).reshaped([1, 1, length - 1, 1])
        _ = keys.update(keys: values, values: values)
        let drafter = PromptCache.Drafter(layers: [keys])
        for boundary in boundaries { drafter.boundaries[boundary] = MLXArray([Float(boundary * 10)]) }
        return drafter
    }

    @Test func joinsStatesWithTheTokensOnTheSecondToLastAxis() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        let entry = Self.entry(tokens: Array(1...6), snapshots: [2, 4])
        #expect(DiskCache.supports(entry.layers, snapshotLayers: entry.snapshotLayers))
        try disk.write(entry)

        let reopened = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        let name = try #require(reopened.records.keys.first)
        let loaded = try reopened.load(name, length: 4, fresh: Self.freshLayers(), snapshotLayers: [1])
        let state = loaded.layers[0].state
        #expect(state.count == 3)
        #expect(state[0].shape == [1, 1, 4, 1])
        #expect(state[0].asArray(Float.self) == [0, 1, 2, 3])
        #expect(state[2].shape == [1, 4, 1])
        #expect(state[2].asArray(Float.self) == [0, 1, 2, 3])
        #expect(loaded.layers[1].state[0].asArray(Float.self) == [4])
        #expect(loaded.drafter == nil)
    }

    @Test func rejectsLayersThatCannotBeCutByTokens() {
        #expect(!DiskCache.supports([RotatingKVCache(maxSize: 8)], snapshotLayers: []))
        #expect(!DiskCache.supports([CacheList(KVCacheSimple(), RotatingKVCache(maxSize: 8))], snapshotLayers: []))
        #expect(DiskCache.supports([QuantizedKVCache(groupSize: 64, bits: 8)], snapshotLayers: []))
        #expect(
            DiskCache.supports(
                [CacheList(KVCacheSimple(), QuantizedKVCache(groupSize: 64, bits: 8))], snapshotLayers: []))
        #expect(DiskCache.supports([CacheList(KVCacheSimple(), TokenRowsCache())], snapshotLayers: []))
    }

    @Test func storesAndRestoresQuantizedKVCacheBlocks() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "qkv", limit: 1 << 30, blockSize: 2)

        let cache = QuantizedKVCache(groupSize: 64, bits: 8)
        let keyValues: [Float] = (0..<(1 * 2 * 6 * 64)).map { index in Float(index % 29) * 0.05 }
        let valueValues: [Float] = (0..<(1 * 2 * 6 * 64)).map { index in Float((index + 7) % 31) * 0.05 }
        let keys = MLXArray(keyValues).reshaped([1, 2, 6, 64])
        let values = MLXArray(valueValues).reshaped([1, 2, 6, 64])
        _ = cache.updateQuantized(keys: keys, values: values)
        eval(cache.state)

        let entry = PromptCache.Entry(layers: [cache])
        entry.tokens = [10, 20, 30, 40, 50, 60]
        entry.takeSnapshot()
        try disk.write(entry)

        let reopened = try DiskCache(cacheDirectory: directory.path, fingerprint: "qkv", limit: 1 << 30, blockSize: 2)
        let name = try #require(reopened.records.keys.first)

        // Restore at a mid-block length (5 tokens across 3 two-token blocks) and verify offset and tensors match.
        let loaded = try reopened.load(
            name, length: 5, fresh: [QuantizedKVCache(groupSize: 64, bits: 8)], snapshotLayers: [])
        let restored = try #require(loaded.layers.first as? QuantizedKVCache)
        #expect(restored.offset == 5)
        #expect(restored.state.count == cache.state.count)
        for index in restored.state.indices {
            let expectedSlice = cache.state[index][0..., 0..., ..<5, 0...]
            #expect(restored.state[index].shape == expectedSlice.shape)
            #expect(allClose(restored.state[index], expectedSlice).item(Bool.self))
        }
    }

    @Test func storesTheHeadAndReadsItBack() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        let entry = Self.entry(tokens: Array(1...6), snapshots: [2, 4])
        entry.drafter = Self.drafter(length: 6, boundaries: [2, 4])
        try disk.write(entry)
        let blockNames = try FileManager.default.contentsOfDirectory(atPath: disk.blocksDirectory.path)
        let pointNames = try FileManager.default.contentsOfDirectory(atPath: disk.pointsDirectory.path)
        #expect(blockNames.count == 2)
        #expect(pointNames.count == 2)

        let reopened = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        let name = try #require(reopened.records.keys.first)
        let loaded = try reopened.load(
            name, length: 4, fresh: Self.freshLayers(), freshDrafter: [KVCacheSimple()], snapshotLayers: [1])
        let drafter = try #require(loaded.drafter)
        #expect(drafter.heldTokens == 3)
        #expect(drafter.layers[0].state[0].asArray(Float.self) == [0, 1, 2])
        #expect(drafter.boundaries[4]?.asArray(Float.self) == [40])

        // Without the head's layers, as when a request generates without drafts, the entry still loads.
        let plain = try reopened.load(name, length: 4, fresh: Self.freshLayers(), snapshotLayers: [1])
        #expect(plain.drafter == nil)
    }

    /// The cache of a draft layer that keeps only the last 4 tokens, with a copy of that window at each of `points`.
    static func windowDrafter(length: Int, points: [Int]) -> PromptCache.Drafter {
        let layer = RotatingKVCache(maxSize: 4, keep: 0)
        let drafter = PromptCache.Drafter(layers: [layer])
        for position in 0..<(length - 1) {
            let value = MLXArray([Float(position)]).reshaped([1, 1, 1, 1])
            _ = layer.update(keys: value, values: value)
            guard points.contains(position + 2) else { continue }
            drafter.boundaries[position + 2] = MLXArray([Float((position + 2) * 10)])
            drafter.keepWindow(at: position + 2)
        }
        return drafter
    }

    /// The positions that the window of a draft layer holds.
    private static func window(_ drafter: PromptCache.Drafter?) -> [Float]? {
        drafter?.layers[0].state.first?.asArray(Float.self).sorted()
    }

    /// A window cannot be cut back once it is full, so the head returns to a copy, as often as needed.
    @Test func aWindowGoesBackToItsSnapshotPoints() throws {
        let drafter = Self.windowDrafter(length: 40, points: [8, 20])
        #expect(drafter.keepsOnlyWindow)
        #expect(Self.window(drafter) == [35, 36, 37, 38])
        let branch = try #require(drafter.branch(at: 20))
        #expect(branch.heldTokens == 19)
        #expect(Self.window(branch) == [15, 16, 17, 18])
        #expect(drafter.branch(at: 21) == nil)
        // The branch and the head go on without a change to the copies.
        let value = MLXArray([Float(99)]).reshaped([1, 1, 1, 1])
        _ = branch.layers[0].update(keys: value, values: value)
        eval(branch.layers[0].state)
        #expect(Self.window(drafter.branch(at: 20)) == [15, 16, 17, 18])
        #expect(Self.window(drafter) == [35, 36, 37, 38])
        #expect(drafter.restore(to: 8))
        #expect(Self.window(drafter) == [3, 4, 5, 6])
        #expect(drafter.windows.keys.sorted() == [8])
        // Dropping a snapshot drops its window.
        drafter.keep(at: [])
        #expect(drafter.windows.isEmpty)
        #expect(!drafter.restore(to: 8))
    }

    /// A longer conversation takes no more memory for the head.
    @Test func aWindowDoesNotGrowWithTheConversation() {
        let short = Self.windowDrafter(length: 40, points: [8, 20])
        let long = Self.windowDrafter(length: 400, points: [80, 200])
        #expect(short.bytes == long.bytes)
        #expect(short.windowBytes == 4 * 2 * MemoryLayout<Float>.size)
        #expect(Self.drafter(length: 40, boundaries: [8]).windowBytes == 0)
    }

    /// A window goes into the point files, and the blocks do not name it.
    @Test func storesTheWindowOfADraftLayerWithEachPoint() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        let entry = Self.entry(tokens: Array(1...20), snapshots: [7, 14])
        entry.drafter = Self.windowDrafter(length: 20, points: [7, 14])
        try disk.write(entry)
        #expect(entry.writtenBlocks.allSatisfy { !$0.hasDrafter })

        let reopened = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        let name = try #require(reopened.records.keys.first)
        for (length, expected) in [(7, [2, 3, 4, 5]), (14, [9, 10, 11, 12])] as [(Int, [Float])] {
            let loaded = try reopened.load(
                name, length: length, fresh: Self.freshLayers(),
                freshDrafter: [RotatingKVCache(maxSize: 4, keep: 0)], snapshotLayers: [1])
            let drafter = try #require(loaded.drafter)
            #expect(drafter.heldTokens == length - 1)
            #expect(Self.window(drafter) == expected)
            #expect(drafter.boundaries[length]?.asArray(Float.self) == [Float(length * 10)])
            // The loaded entry can return to its point after it has read more.
            #expect(drafter.windows.keys.sorted() == [length])
        }
        let plain = try reopened.load(name, length: 14, fresh: Self.freshLayers(), snapshotLayers: [1])
        #expect(plain.drafter == nil)
    }

    /// Blocks without the head must not stand in for blocks with it, or a shared start would
    /// keep the head out of every later conversation.
    @Test func aChainWithoutTheHeadIsWrittenAgainWithIt() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        let plain = Self.entry(tokens: Array(1...6), snapshots: [2, 4])
        try disk.write(plain)
        let withHead = Self.entry(tokens: Array(1...8), snapshots: [2, 4, 7])
        withHead.writtenBlocks = plain.writtenBlocks
        withHead.drafter = Self.drafter(length: 8, boundaries: [2, 4, 7])
        try disk.write(withHead)
        #expect(withHead.writtenBlocks.count == 4)
        #expect(withHead.writtenBlocks.allSatisfy { $0.hasDrafter })
        let name = try #require(disk.records.first(where: { $0.value.tokens.count == 7 })?.key)
        let loaded = try disk.load(
            name, length: 7, fresh: Self.freshLayers(), freshDrafter: [KVCacheSimple()], snapshotLayers: [1])
        #expect(loaded.drafter?.heldTokens == 6)
    }

    /// A cache that starts to keep another array, as Qwen4's indexer does after an image, cannot
    /// be joined with its earlier blocks, so its chain gets its own layout hash.
    @Test func aChangedLayoutStartsANewChain() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        let before = Self.entry(tokens: Array(1...6), snapshots: [2, 4])
        try disk.write(before)
        let after = Self.entry(tokens: Array(1...8), snapshots: [2, 4, 7], extraFrom: 4)
        after.writtenBlocks = before.writtenBlocks
        try disk.write(after)
        #expect(after.writtenBlocks.map(\.start) == [0, 2, 4, 6])
        #expect(Set(after.writtenBlocks.map(\.layout)).count == 1)
        #expect(after.writtenBlocks.first?.layout != before.writtenBlocks.first?.layout)
        let name = try #require(disk.records.first(where: { $0.value.tokens.count == 7 })?.key)
        let loaded = try disk.load(name, length: 7, fresh: Self.freshLayers(), snapshotLayers: [1])
        #expect(loaded.layers[0].state.count == 4)
        #expect(loaded.layers[0].state[3].asArray(Float.self) == (0..<7).map(Float.init))
    }

    @Test func refusesToJoinSegmentsThatHoldDifferentArrays() {
        let one = MLXArray([Float(0)]).reshaped([1, 1, 1])
        let segments: [([String: MLXArray], [String: String])] = [
            (["0.0": one], ["0": "[\"\"]"]),
            (["0.0": one, "0.1": one], ["0": "[\"\"]"]),
        ]
        #expect(throws: DiskCacheError.self) { try DiskCache.joined(segments, prefix: "0") }
    }

    /// A readable segment must still hold the tokens its record promises, in the same layout as
    /// the other segments, or the joined cache would not match its tokens.
    @Test func refusesSegmentsOfTheWrongLengthOrLayout() throws {
        let twoTokens = MLXArray.zeros([1, 2, 2, 4], dtype: .float16)
        let threeTokens = MLXArray.zeros([1, 2, 3, 4], dtype: .float16)
        let metadata = ["0": "[]"]
        let fitting: [([String: MLXArray], [String: String])] = [
            (["0.0": twoTokens], metadata), (["0.0": threeTokens], metadata),
        ]
        let (state, _) = try DiskCache.joined(fitting, prefix: "0", spans: [2, 3])
        #expect(state[0].shape == [1, 2, 5, 4])

        #expect(throws: DiskCacheError.self) { try DiskCache.joined(fitting, prefix: "0", spans: [2, 2]) }
        let otherHeads: [([String: MLXArray], [String: String])] = [
            (["0.0": twoTokens], metadata), (["0.0": MLXArray.zeros([1, 4, 3, 4], dtype: .float16)], metadata),
        ]
        #expect(throws: DiskCacheError.self) { try DiskCache.joined(otherHeads, prefix: "0", spans: [2, 3]) }
        let otherType: [([String: MLXArray], [String: String])] = [
            (["0.0": twoTokens], metadata), (["0.0": MLXArray.zeros([1, 2, 3, 4], dtype: .float32)], metadata),
        ]
        #expect(throws: DiskCacheError.self) { try DiskCache.joined(otherType, prefix: "0", spans: [2, 3]) }
    }
}
