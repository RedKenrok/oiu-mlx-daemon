import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt

/// What the disk cache saves, and which caches it removes when a model is loaded.
struct DiskCacheSavingTests {
    /// Opens a disk cache with small blocks, so that short conversations fill more than one.
    private static func open(
        _ directory: URL, fingerprint: String = "test", minimumTokens: Int = 0, owner: DiskCache.Owner? = nil
    ) throws -> DiskCache {
        try DiskCache(
            cacheDirectory: directory.path, fingerprint: fingerprint, limit: 1 << 30, blockSize: 2,
            minimumTokens: minimumTokens, owner: owner)
    }

    /// An entry whose system prompt ends after `start` tokens.
    private static func entry(tokens: [Int], start: Int, snapshots: [Int]) -> PromptCache.Entry {
        let entry = DiskCacheTests.entry(tokens: tokens, snapshots: snapshots)
        entry.stableStart = start
        return entry
    }

    /// The names of the folders with caches.
    private static func folders(in directory: URL) throws -> Set<String> {
        Set(
            try FileManager.default.contentsOfDirectory(atPath: directory.appendingPathComponent("prompts").path)
                .filter { !$0.hasPrefix("index.sqlite") })
    }

    @Test func savesOnlyConversationsOfTheMinimumLength() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try Self.open(directory, minimumTokens: 6)
        let cache = PromptCache(budget: 0, disk: disk)
        // With a budget of 0, each conversation pushes the one before it out of memory.
        for (use, tokens) in [Array(1...5), Array(11...16), Array(21...25)].enumerated() {
            let entry = DiskCacheTests.entry(tokens: tokens, snapshots: [tokens.count])
            entry.lastUse = use + 1
            cache.store(entry)
        }
        #expect(cache.hasPendingWrites)
        #expect(cache.writePending() == 1)
        #expect(cache.writeAll() == 0)
        #expect(disk.records.values.map(\.tokens) == [Array(11...16)])
    }

    @Test func savesTheEndOfTheSystemPromptForASecondConversation() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try Self.open(directory)
        try disk.write(Self.entry(tokens: Array(1...8), start: 3, snapshots: [3, 6, 8]))
        #expect(disk.records.values.map(\.resumableLengths) == [[6, 8]])

        // A later turn is the same conversation, also when it comes from a daemon that has started again.
        try disk.write(Self.entry(tokens: Array(1...10), start: 3, snapshots: [3, 10]))
        #expect(disk.records.values.map(\.resumableLengths) == [[10]])

        // Another system prompt with the same length changes nothing.
        try disk.write(Self.entry(tokens: Array(51...58), start: 3, snapshots: [3, 8]))
        #expect(disk.records.values.allSatisfy { !$0.resumableLengths.contains(3) })

        let second = [1, 2, 3, 30, 31, 32]
        try disk.write(Self.entry(tokens: second, start: 3, snapshots: [3, 6]))
        #expect(disk.records.values.first { $0.tokens == second }?.resumableLengths == [3, 6])
        let match = try #require(disk.findBestMatch(for: [1, 2, 3, 40, 41]))
        #expect(match.length == 3)
        let loaded = try disk.load(
            match.name, length: 3, fresh: [KVCacheSimple(), MambaCache()], snapshotLayers: [1])
        #expect(loaded.layers[1].state[0].asArray(Float.self) == [3])
    }

    /// A conversation that ends with the system prompt has no other point.
    @Test func savesTheLastPointAlsoAtTheEndOfTheSystemPrompt() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try Self.open(directory)
        try disk.write(Self.entry(tokens: Array(1...5), start: 3, snapshots: [3]))
        #expect(disk.records.values.map(\.resumableLengths) == [[3]])
    }

    /// A conversation that started from the system prompt of another one in memory can be too short for the disk cache. The longer one is then saved with that point.
    @Test func aSecondConversationInMemoryMarksTheSystemPrompt() throws {
        let cache = PromptCache(budget: 1 << 30)
        let first = Self.entry(tokens: Array(1...8), start: 3, snapshots: [3, 8])
        first.resumeLength = 8
        cache.store(first)
        let branch = cache.lease(tokens: [1, 2, 3, 30, 31], key: nil) { [KVCacheSimple(), MambaCache()] }
        #expect(branch.reused == 3)
        #expect(first.stableStartIsShared)
        #expect(branch.entry.stableStartIsShared)

        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try Self.open(directory)
        try disk.write(first)
        #expect(disk.records.values.map(\.resumableLengths) == [[3, 8]])
    }

    /// Going back into the system prompt leaves no point at its end.
    @Test func goingBackIntoTheSystemPromptForgetsItsEnd() {
        let entry = Self.entry(tokens: Array(1...8), start: 6, snapshots: [3, 6])
        entry.stableStartIsShared = true
        #expect(entry.branch(at: 6).stableStart == 6)
        #expect(entry.branch(at: 3).stableStart == nil)
        entry.restore(to: 3)
        #expect(entry.stableStart == nil)
        #expect(!entry.stableStartIsShared)
    }

    /// All models share one index, so equal prompts of two models must not get the same rows.
    @Test func equalConversationsOfTwoModelsStayApart() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        for model in ["first", "second"] {
            try Self.open(directory, fingerprint: model)
                .write(DiskCacheTests.entry(tokens: Array(1...6), snapshots: [4, 6]))
        }
        for model in ["first", "second"] {
            let disk = try Self.open(directory, fingerprint: model)
            let match = try #require(disk.findBestMatch(for: Array(1...7)))
            let loaded = try disk.load(
                match.name, length: 6, fresh: [KVCacheSimple(), MambaCache()], snapshotLayers: [1])
            #expect(loaded.tokens == Array(1...6))
        }
    }

    @Test func removesTheCachesThatNoModelCanUse() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let models = directory.appendingPathComponent("models")
        /// A model with a folder of its own, as this build would load it.
        func owner(_ name: String) throws -> DiskCache.Owner {
            let folder = models.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            return DiskCache.Owner(name: name, modelDirectory: folder.path)
        }
        /// Saves one conversation of `owner` in the caches of `fingerprint`.
        func save(_ fingerprint: String, owner: DiskCache.Owner?) throws {
            try Self.open(directory, fingerprint: fingerprint, owner: owner)
                .write(DiskCacheTests.entry(tokens: Array(1...6), snapshots: [4, 6]))
        }
        let changed = try owner("changed")
        try save("other", owner: owner("other"))
        try save("deleted", owner: owner("deleted"))
        try save("unplugged", owner: DiskCache.Owner(name: "unplugged", modelDirectory: "/Volumes/\(UUID())/model"))
        try save("before", owner: changed)
        let old = try owner("old-build")
        try save(
            "old-build",
            owner: DiskCache.Owner(
                name: old.name, modelDirectory: old.modelDirectory, family: old.family, code: "other code"))
        // An index of an older build names no owners.
        try save("unknown", owner: nil)
        #expect(
            try Self.folders(in: directory) == ["other", "deleted", "unplugged", "before", "unknown", "old-build"])

        try FileManager.default.removeItem(at: models.appendingPathComponent("deleted"))
        let disk = try Self.open(directory, fingerprint: "after", owner: changed)
        #expect(try Self.folders(in: directory) == ["other", "unplugged", "after"])
        #expect(Set(try disk.index.allModels()) == ["other", "unplugged", "after"])
        #expect(try Self.open(directory, fingerprint: "other").records.count == 1)
        #expect(try disk.index.listConversations().count == 2)
    }

    /// The link and the working directory can lead nowhere at a later start, for example when a drive is not connected.
    @Test func anOwnerKeepsTheRealFolderOfItsModel() throws {
        let directory = try DiskCacheTests.temporaryDirectory().resolvingSymlinksInPath()
        defer { try? FileManager.default.removeItem(at: directory) }
        let folder = directory.appendingPathComponent("real")
        let link = directory.appendingPathComponent("link")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: folder)
        #expect(DiskCache.Owner(name: "linked", modelDirectory: link.path).modelDirectory == folder.path)
        #expect(DiskCache.Owner(name: "relative", modelDirectory: "model").modelDirectory.hasPrefix("/"))
    }

    /// Without layers that need copies, the points hold only a row of the draft head, and the conversation can resume nowhere else.
    @Test func attentionOnlyModelsWithAHeadKeepTheSystemPrompt() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let layer = KVCacheSimple()
        let entry = PromptCache.Entry(layers: [layer])
        let head = PromptCache.Drafter(layers: [KVCacheSimple()])
        for length in [3, 8] {
            let rows = MLXArray.zeros([1, 1, length - entry.tokens.count, 4])
            _ = layer.update(keys: rows, values: rows)
            entry.tokens = Array(1...length)
            entry.takeSnapshot()
            head.boundaries[length] = MLXArray.zeros([1, 1, 4])
        }
        let headRows = MLXArray.zeros([1, 1, 7, 4])
        _ = head.layers[0].update(keys: headRows, values: headRows)
        entry.drafter = head
        entry.stableStart = 3
        let disk = try Self.open(directory)
        try disk.write(entry)
        #expect(disk.records.values.map(\.resumableLengths) == [[3, 8]])
    }

    /// When the time to write runs out before the next point, the end of the system prompt is all that is left.
    @Test func aDeadlineKeepsTheSystemPromptWhenNothingLaterFits() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try Self.open(directory)
        // The first block is always written, and the deadline has passed before the second.
        try disk.write(Self.entry(tokens: Array(1...8), start: 2, snapshots: [2, 8]), deadline: .now)
        #expect(disk.records.values.map(\.resumableLengths) == [[2]])
    }

    /// Two names for one checkpoint can have different settings, and each keeps its own caches.
    @Test func twoNamesForOneFolderKeepTheirCaches() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        for name in ["first", "second", "first"] {
            _ = try Self.open(
                directory, fingerprint: name, owner: DiskCache.Owner(name: name, modelDirectory: directory.path))
        }
        #expect(try Self.folders(in: directory) == ["first", "second"])
    }
}
