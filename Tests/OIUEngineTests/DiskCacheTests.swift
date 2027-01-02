import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// The disk cache, with hand-made layers: an attention layer and a recurrent layer, as in Qwen3.5.
struct DiskCacheTests {
    /// A cache directory of its own for each test, removed by the caller.
    static func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-disk-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// An entry that has read `tokens`, with a snapshot after each length in `snapshots`.
    /// The attention values count up with the position and the recurrent state is the
    /// length, so a restored layer shows which tokens it holds.
    static func entry(tokens: [Int], snapshots: [Int]) -> PromptCache.Entry {
        let attention = KVCacheSimple()
        let recurrent = MambaCache()
        let entry = PromptCache.Entry(layers: [attention, recurrent])
        var position = 0
        for length in snapshots + [tokens.count] where length > position {
            let values = MLXArray((position..<length).map(Float.init)).reshaped([1, 1, length - position, 1])
            _ = attention.update(keys: values, values: values)
            recurrent[0] = MLXArray([Float(length)])
            recurrent[1] = MLXArray([Float(length)])
            entry.tokens = Array(tokens[..<length])
            if snapshots.contains(length) { entry.takeSnapshot() }
            position = length
        }
        return entry
    }

    /// A point without the model's state would restore wrong positions. So when a state holds a
    /// value that cannot be stored, the chain ends at the point before it.
    @Test func chainEndsBeforeAStateThatCannotBeStored() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        let entry = Self.entry(tokens: Array(1...6), snapshots: [2, 4])
        let deltaKey = LMOutput.Key<MLXArray>("positionDeltas")
        var storable = LMOutput.State()
        storable[deltaKey] = MLXArray([-4 as Int32])
        entry.states[2] = storable
        var unstorable = storable
        unstorable[LMOutput.Key<String>("label")] = "not an array"
        entry.states[4] = unstorable
        try disk.write(entry)

        let (name, record) = try #require(disk.records.first)
        #expect(record.resumableLengths == [2])
        let loaded = try disk.load(name, length: 2, fresh: [KVCacheSimple(), MambaCache()], snapshotLayers: [1])
        #expect(loaded.states[2]?[deltaKey]?.asArray(Int32.self) == [-4])
    }

    @Test func writesAnEntryAndReadsItBackAtASnapshot() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        try disk.write(Self.entry(tokens: Array(1...6), snapshots: [2, 4]))

        let reopened = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        let (name, record) = try #require(reopened.records.first)
        #expect(record.resumableLengths == [2, 4])
        let loaded = try reopened.load(name, length: 4, fresh: [KVCacheSimple(), MambaCache()], snapshotLayers: [1])
        #expect(loaded.tokens == [1, 2, 3, 4])
        #expect(loaded.layers[0].state[0].asArray(Float.self) == [0, 1, 2, 3])
        #expect(loaded.layers[1].state[0].asArray(Float.self) == [4])
        #expect(loaded.snapshots.map(\.length) == [4])
    }

    @Test func aLongerEntryReplacesTheEntryItContinues() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        let entry = Self.entry(tokens: Array(1...6), snapshots: [2, 4])
        try disk.write(entry)
        let longer = Self.entry(tokens: Array(1...8), snapshots: [2, 4, 7])
        longer.writtenBlocks = entry.writtenBlocks
        try disk.write(longer)
        #expect(disk.records.count == 1)
        #expect(disk.records.first?.value.resumableLengths == [2, 4, 7])
    }

    /// An entry that was read at its end no longer holds the point at the end of the system prompt, but new conversations still start there. The points of earlier turns go, so their number does not grow.
    @Test func keepsTheFirstPointOfTheConversationItContinues() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        let first = Self.entry(tokens: Array(1...10), snapshots: [3, 6, 10])
        first.stableStart = 3
        first.stableStartIsShared = true
        try disk.write(first)
        for length in [14, 18] {
            try disk.write(Self.entry(tokens: Array(1...length), snapshots: [length]))
            #expect(disk.records.count == 1)
            #expect(disk.records.first?.value.resumableLengths == [3, length])
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: disk.pointsDirectory.path).count == 2)

        let reopened = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        let match = try #require(reopened.findBestMatch(for: [1, 2, 3, 50, 51]))
        #expect(match.length == 3)
        let loaded = try reopened.load(
            match.name, length: 3, fresh: [KVCacheSimple(), MambaCache()], snapshotLayers: [1])
        #expect(loaded.layers[0].state[0].asArray(Float.self) == [0, 1, 2])
        #expect(loaded.layers[1].state[0].asArray(Float.self) == [3])

        // Another conversation leaves this one and its point alone.
        try reopened.write(Self.entry(tokens: Array(30...36), snapshots: [5]))
        #expect(reopened.records.values.map(\.resumableLengths).sorted { $0.count > $1.count } == [[3, 18], [5]])
        #expect(try FileManager.default.contentsOfDirectory(atPath: reopened.pointsDirectory.path).count == 3)
    }

    /// Equal boundaries are common when unrelated prompts use the same template.
    @Test func independentEntriesSurviveEqualSnapshotPositions() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        try disk.write(Self.entry(tokens: [1, 2, 3], snapshots: [2]))
        try disk.write(Self.entry(tokens: [7, 8, 9], snapshots: [2]))
        let reopened = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        #expect(Set(reopened.records.values.map(\.tokens)) == [[1, 2], [7, 8]])
    }

    /// A dormant model may fit alone while several together exceed the shared budget.
    @Test func countsInactiveModelsTogether() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let prompts = directory.appendingPathComponent("prompts")
        for name in ["first", "second"] {
            let folder = prompts.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try Data(count: 800).write(to: folder.appendingPathComponent("segment"))
        }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "current", limit: 1000)
        let foldersBefore = try FileManager.default.contentsOfDirectory(atPath: prompts.path)
            .filter { !$0.hasPrefix("index.sqlite") }
        #expect(foldersBefore.count == 2)
        try disk.write(Self.entry(tokens: [1, 2, 3], snapshots: [2]))
        let foldersAfter = try FileManager.default.contentsOfDirectory(atPath: prompts.path)
            .filter { !$0.hasPrefix("index.sqlite") }
        #expect(foldersAfter == ["current"])
        #expect(disk.records.count == 1)
    }

    /// Models used in turn share the budget by last use. A small overrun removes the oldest
    /// entries, whichever model they belong to, and never the whole folder of a recent model.
    @Test func sharesTheBudgetAcrossModelsByLastUse() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        var disks: [String: DiskCache] = [:]
        // The first model was used last, so its entries are the newest.
        for (index, model) in ["second", "third", "first"].enumerated() {
            let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: model, limit: 1 << 30)
            for turn in 0..<2 {
                let start = 10 * (2 * index + turn) + 1
                try disk.write(Self.entry(tokens: Array(start...(start + 3)), snapshots: [2]))
                Thread.sleep(forTimeInterval: 0.01)
            }
            disks[model] = disk
        }
        let prompts = directory.appendingPathComponent("prompts")
        let total = try disks["first"]!.index.totalTrackedBytes()
        // A budget a little below the total: the oldest entry, of the second model, must go.
        let first = try DiskCache(cacheDirectory: directory.path, fingerprint: "first", limit: total - 100)
        #expect(first.records.count == 2)
        let left = try FileManager.default.contentsOfDirectory(atPath: prompts.path)
            .filter { !$0.hasPrefix("index.sqlite") }.sorted()
        #expect(left == ["first", "second", "third"])
        let counts = try ["second", "third"].map { model in
            try DiskCache(cacheDirectory: directory.path, fingerprint: model, limit: 1 << 30).records.count
        }
        #expect(counts == [1, 2])
        #expect(disks.count == 3)
    }

    /// Count shared files once and keep shared blocks and points until their last conversation leaves.
    @Test func sharedSegmentsSurviveEviction() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        try disk.write(Self.entry(tokens: [1, 2, 3, 4], snapshots: [2, 4]))
        try disk.write(Self.entry(tokens: [1, 2, 5, 6], snapshots: [2, 4]))
        let blockFiles = try FileManager.default.contentsOfDirectory(
            at: disk.blocksDirectory, includingPropertiesForKeys: nil)
        let pointFiles = try FileManager.default.contentsOfDirectory(
            at: disk.pointsDirectory, includingPropertiesForKeys: nil)
        // Three fixed blocks ([1,2], [3,4], [5,6]) and three point files (shared 2, plus 4 for each branch).
        #expect(blockFiles.count == 3)
        #expect(pointFiles.count == 3)
        let total = try disk.index.totalTrackedBytes()
        let limited = try DiskCache(
            cacheDirectory: directory.path, fingerprint: "test", limit: total - 1, blockSize: 2)
        #expect(limited.records.count == 1)
        let name = try #require(limited.records.keys.first)
        let loaded = try limited.load(name, length: 4, fresh: [KVCacheSimple(), MambaCache()], snapshotLayers: [1])
        #expect(loaded.tokens == [1, 2, 5, 6])
    }

    /// A new entry must displace the oldest one under a tight budget.
    @Test func dropsTheLeastRecentlyUsedEntryOverTheLimit() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let first = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        let live = Self.entry(tokens: [1, 2, 3], snapshots: [2])
        try first.write(live)
        let size = try first.index.totalTrackedBytes()

        let limited = try DiskCache(
            cacheDirectory: directory.path, fingerprint: "test", limit: size + size / 2, blockSize: 2)
        try limited.write(Self.entry(tokens: [7, 8, 9], snapshots: [2]))
        #expect(limited.records.count == 1)
        #expect(limited.records.first?.value.tokens == [7, 8])
        // One block file and one point file.
        #expect(try FileManager.default.contentsOfDirectory(atPath: limited.blocksDirectory.path).count == 1)
        #expect(try FileManager.default.contentsOfDirectory(atPath: limited.pointsDirectory.path).count == 1)

        // A live entry must recreate blocks that a competing write evicted before idle exit.
        try limited.write(live)
        let reopened = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        #expect(reopened.records.first?.value.tokens == [1, 2])
    }

    /// Fixed blocks hold attention layers and point files hold recurrent-layer copies.
    @Test func writesTheCopiesIntoPointFiles() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 2)
        try disk.write(Self.entry(tokens: Array(1...6), snapshots: [2, 4]))
        let blockNames = try FileManager.default.contentsOfDirectory(atPath: disk.blocksDirectory.path)
        let pointNames = try FileManager.default.contentsOfDirectory(atPath: disk.pointsDirectory.path)
        #expect(blockNames.count == 2)
        #expect(pointNames.count == 2)
        let (name, record) = try #require(disk.records.first)
        #expect(record.resumableLengths == [2, 4])
        for length in [2, 4] {
            let loaded = try disk.load(
                name, length: length, fresh: [KVCacheSimple(), MambaCache()], snapshotLayers: [1])
            #expect(loaded.layers[0].state[0].asArray(Float.self) == (0..<length).map(Float.init))
            #expect(loaded.layers[1].state[0].asArray(Float.self) == [Float(length)])
        }
    }

    /// The bytes of the block and point files stored for this model.
    static func segmentBytes(_ disk: DiskCache) throws -> Int {
        DiskCache.size(of: disk.blocksDirectory) + DiskCache.size(of: disk.pointsDirectory)
    }

    /// Over the budget, the oldest points in the middle of a chain go first, and the entry
    /// stays readable at its first point and its newest ones.
    @Test func dropsPointsInTheMiddleBeforeEntries() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 4)
        let entry = Self.entry(tokens: Array(1...20), snapshots: Array(stride(from: 2, through: 18, by: 2)))
        try disk.write(entry)
        let total = try disk.index.totalTrackedBytes()

        let limited = try DiskCache(
            cacheDirectory: directory.path, fingerprint: "test", limit: total - 1, blockSize: 4)
        let (name, record) = try #require(limited.records.first)
        #expect(record.resumableLengths == [2, 6, 8, 10, 12, 14, 16, 18])
        let loaded = try limited.load(name, length: 18, fresh: [KVCacheSimple(), MambaCache()], snapshotLayers: [1])
        #expect(loaded.layers[1].state[0].asArray(Float.self) == [18])
    }

    /// A point that another conversation also uses stays, such as the end of a shared system prompt.
    @Test func keepsPointsThatOtherEntriesShare() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 4)
        let snapshots = Array(stride(from: 2, through: 18, by: 2))
        try disk.write(Self.entry(tokens: Array(1...20), snapshots: snapshots))
        try disk.write(Self.entry(tokens: Array(1...6) + Array(100..<114), snapshots: snapshots))
        let total = try disk.index.totalTrackedBytes()

        let limited = try DiskCache(
            cacheDirectory: directory.path, fingerprint: "test", limit: total - 1, blockSize: 4)
        #expect(limited.records.count == 2)
        let first = try #require(limited.records.values.first { $0.tokens.last == 18 })
        #expect(first.resumableLengths == [2, 4, 6, 10, 12, 14, 16, 18])
    }

    /// Verifies v2 disk cache guarantees: cache hits write no files, mtime and README changes keep
    /// the fingerprint unchanged, orphaned files from a simulated crash are cleaned on startup,
    /// legacy v1 folders are migrated away, persistentPointLengths skips intermediate points, and
    /// I/O counters are split by segment, point, and index.
    @Test func fixedBlocksSQLiteHitCrashRecoveryFingerprintAndSplitCounters() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // 1. Legacy v1 folders are removed on first v2 start.
        let legacyEntries = directory.appendingPathComponent("prompts/oldmodel/entries")
        let legacySegments = directory.appendingPathComponent("prompts/oldmodel/segments")
        try FileManager.default.createDirectory(at: legacyEntries, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: legacySegments, withIntermediateDirectories: true)
        try Data("legacy".utf8).write(to: legacyEntries.appendingPathComponent("abc.json"))

        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 4)
        #expect(!FileManager.default.fileExists(atPath: legacyEntries.path))
        #expect(!FileManager.default.fileExists(atPath: legacySegments.path))

        // 2. Write with persistentPointLengths skips intermediate interval snapshots (6), keeping 2 and 10.
        let entry = Self.entry(tokens: Array(1...10), snapshots: [2, 6, 10])
        entry.persistentPointLengths = [2, 10]
        try disk.write(entry)
        let writeStats = disk.takeIOStats()
        #expect(writeStats.segmentBytesWritten > 0)
        #expect(writeStats.pointBytesWritten > 0)
        let (name, record) = try #require(disk.records.first)
        #expect(record.resumableLengths == [2, 10])

        // 3. Cache hit updates only SQLite last_use and writes zero block or point files.
        let blockCountBefore = try FileManager.default.contentsOfDirectory(atPath: disk.blocksDirectory.path).count
        let pointCountBefore = try FileManager.default.contentsOfDirectory(atPath: disk.pointsDirectory.path).count
        let loaded = try disk.load(name, length: 10, fresh: [KVCacheSimple(), MambaCache()], snapshotLayers: [1])
        #expect(loaded.tokens == Array(1...10))
        let hitStats = disk.takeIOStats()
        #expect(hitStats.segmentBytesWritten == 0)
        #expect(hitStats.pointBytesWritten == 0)
        #expect(hitStats.segmentBytesRead > 0)
        #expect(hitStats.pointBytesRead > 0)
        #expect(
            try FileManager.default.contentsOfDirectory(atPath: disk.blocksDirectory.path).count == blockCountBefore)
        #expect(
            try FileManager.default.contentsOfDirectory(atPath: disk.pointsDirectory.path).count == pointCountBefore)

        // 4. Simulated crash between file rename and SQLite commit leaves an orphan file that startup deletes.
        let orphanBlock = disk.blocksDirectory.appendingPathComponent("deadbeef.safetensors")
        let orphanPoint = disk.pointsDirectory.appendingPathComponent("cafebabe.safetensors")
        try Data("orphan".utf8).write(to: orphanBlock)
        try Data("orphan".utf8).write(to: orphanPoint)
        let reopened = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 4)
        #expect(!FileManager.default.fileExists(atPath: orphanBlock.path))
        #expect(!FileManager.default.fileExists(atPath: orphanPoint.path))
        #expect(reopened.conversationCount == 1)

        // 5. Meaning-based fingerprint ignores mtimes and README.md, but changes when config.json changes.
        let modelDir = directory.appendingPathComponent("model")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        let configURL = modelDir.appendingPathComponent("config.json")
        let weightURL = modelDir.appendingPathComponent("model.safetensors")
        let readmeURL = modelDir.appendingPathComponent("README.md")
        try Data("{\"model_type\":\"qwen3_5\"}".utf8).write(to: configURL)
        try Data(repeating: 0x42, count: 1_024).write(to: weightURL)
        try Data("# Model\n".utf8).write(to: readmeURL)
        let baselineFingerprint = try DiskCache.fingerprint(modelDirectory: modelDir)
        try Data("# Updated README\n".utf8).write(to: readmeURL)
        try FileManager.default.setAttributes(
            [.modificationDate: Date(timeIntervalSince1970: 1_600_000_000)], ofItemAtPath: weightURL.path)
        #expect(try DiskCache.fingerprint(modelDirectory: modelDir) == baselineFingerprint)
        try Data("{\"model_type\":\"qwen4\"}".utf8).write(to: configURL)
        #expect(try DiskCache.fingerprint(modelDirectory: modelDir) != baselineFingerprint)
    }

    /// Two downloaded checkpoints may refer to different blobs under the same local filename.
    @Test func fingerprintsLinkedCheckpoints() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        var fingerprints = Set<String>()
        for name in ["first", "second"] {
            let folder = directory.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let blob = directory.appendingPathComponent(name + ".blob")
            try Data(name.utf8).write(to: blob)
            try FileManager.default.createSymbolicLink(
                at: folder.appendingPathComponent("config.json"), withDestinationURL: blob)
            fingerprints.insert(try DiskCache.fingerprint(modelDirectory: folder))
        }
        #expect(fingerprints.count == 2)
    }

    /// Changing checkpoint metadata must invalidate prior caches.
    @Test func theFingerprintFollowsTheModelFiles() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data("{}".utf8).write(to: directory.appendingPathComponent("config.json"))
        let before = try DiskCache.fingerprint(modelDirectory: directory)
        #expect(try DiskCache.fingerprint(modelDirectory: directory) == before)
        try Data("{\"a\":1}".utf8).write(to: directory.appendingPathComponent("config.json"))
        #expect(try DiskCache.fingerprint(modelDirectory: directory) != before)
    }

    /// The entry of a request is evaluated when the request ends, and that evaluation can be the
    /// first MLX work that fails. The failed entry must then leave the cache without reaching the
    /// SSD, and an older record of the conversation must still restore.
    @Test func entryThatFailsToEvaluateNeverReachesTheSSD() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        try disk.write(Self.entry(tokens: Array(1...6), snapshots: [2, 4]))
        let cache = PromptCache(budget: Int.max, disk: disk)
        let failure = MLXFailure()
        Stream.withNewDefaultStream(device: .gpu) {
            withErrorHandler({ failure.record($0) }) {
                // One row more than a single Metal buffer may hold, so evaluating the keys fails.
                // The limit depends on the Mac: about 5 GB on an 8 GB M1, but more than 8 GB on a
                // 32 GB Mac, so a fixed size would succeed on larger Macs. MLX refuses the buffer
                // before it allocates anything, so the size costs no memory.
                let rowBytes = (1 << 16) * MemoryLayout<Float>.size
                let rows = GPU.deviceInfo().maxBufferSize / rowBytes + 1
                let keys = MLXArray.ones([1, 1, rows, 1 << 16], type: Float.self) * 2
                let attention = KVCacheSimple()
                _ = attention.update(keys: keys, values: keys)
                let entry = PromptCache.Entry(layers: [attention])
                entry.tokens = Array(1...8)
                cache.finish(entry, failure: failure)
            }
        }
        #expect(failure.message != nil)
        #expect(cache.entries.isEmpty)
        #expect(disk.records.count == 1)
        let (name, _) = try #require(disk.records.first)
        let loaded = try disk.load(name, length: 4, fresh: [KVCacheSimple(), MambaCache()], snapshotLayers: [1])
        #expect(loaded.tokens == [1, 2, 3, 4])
    }

    /// Chooses between an in-memory cache match and a longer SSD match by predicted wall-clock time,
    /// keeping `PromptCache.plan` and `PromptCache.lease` in lockstep.
    @Test func choosesMemoryOrDiskByPredictedTime() throws {
        // 1. Direct heuristic checks: small token lead stays in memory; large lead or empty memory picks SSD.
        #expect(
            !PromptCache.shouldPreferDisk(
                diskLength: 19_520, diskBytes: 400_000_000, memoryLength: 19_500,
                prefillTokensPerSecond: 1_000, diskReadBytesPerSecond: 2_000_000_000))
        #expect(
            PromptCache.shouldPreferDisk(
                diskLength: 20_500, diskBytes: 400_000_000, memoryLength: 12_000,
                prefillTokensPerSecond: 1_000, diskReadBytesPerSecond: 2_000_000_000))
        #expect(
            PromptCache.shouldPreferDisk(
                diskLength: 500, diskBytes: 50_000_000, memoryLength: 0,
                prefillTokensPerSecond: 1_000, diskReadBytesPerSecond: 2_000_000_000))

        // 2. End-to-end plan and lease agreement with a real DiskCache + SQLite index.
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(
            cacheDirectory: directory.path, fingerprint: "time-choice", limit: 1 << 30, blockSize: 4)
        // Store a 10-token conversation on SSD (snapshot at 10).
        let diskEntry = Self.entry(tokens: Array(1...10), snapshots: [6, 10])
        try disk.write(diskEntry)

        let cache = PromptCache(budget: 1 << 30, disk: disk)
        // Keep an 8-token prefix in memory (only 2 fewer tokens than SSD).
        let memoryEntry = Self.entry(tokens: Array(1...8), snapshots: [8])
        memoryEntry.resumeLength = 8
        cache.store(memoryEntry)

        let prompt = RenderedPrompt(
            tokens: Array(1...12), primedReasoning: false, resumeLength: 12, snapshotPoints: [])
        // Fast prefill (1,000 tok/s -> 2 tokens = 2 ms) beats the 30 ms SSD load floor: stay in memory.
        cache.prefillTokensPerSecond = 1_000
        cache.diskReadBytesPerSecond = 1_500_000_000
        let planFastPrefill = cache.plan(
            for: prompt, key: nil, snapshotInterval: 0, maxOptionalSnapshotBytes: 0, preferringDrafter: false)
        #expect(planFastPrefill.decision == .hit)
        #expect(planFastPrefill.reusedTokens == 8)
        let leaseFastPrefill = cache.lease(tokens: prompt.cacheKeys, key: nil) { [KVCacheSimple(), MambaCache()] }
        #expect(leaseFastPrefill.decision == .hit)
        #expect(leaseFastPrefill.reused == 8)
        cache.store(leaseFastPrefill.entry)

        // Very slow prefill (10 tok/s -> 2 tokens = 200 ms) loses to the tiny SSD load (~30 ms): pick SSD.
        cache.prefillTokensPerSecond = 10
        let planSlowPrefill = cache.plan(
            for: prompt, key: nil, snapshotInterval: 0, maxOptionalSnapshotBytes: 0, preferringDrafter: false)
        #expect(planSlowPrefill.decision == .disk)
        #expect(planSlowPrefill.reusedTokens == 10)
        let leaseSlowPrefill = cache.lease(tokens: prompt.cacheKeys, key: nil) { [KVCacheSimple(), MambaCache()] }
        #expect(leaseSlowPrefill.decision == .disk)
        #expect(leaseSlowPrefill.reused == 10)
    }
}
