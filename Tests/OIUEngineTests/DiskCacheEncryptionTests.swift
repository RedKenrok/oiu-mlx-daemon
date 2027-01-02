import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import OIUConfig
@testable import OIUEngine

/// The encrypted disk cache. It must give the same numbers as the plain one, and leave nothing that can be read without the key.
///
/// One test at a time, because each waits for the Secure Enclave on a thread of the shared pool, and its answer needs a free one.
@Suite(.serialized, .enabled(if: SecureEnclave.isAvailable, "Needs a Secure Enclave."))
struct DiskCacheEncryptionTests {
    /// Tokens that do not appear in a file by chance.
    private static let tokens = (1...9).map { 7_310_001 + $0 * 1_117 }

    /// Opens a disk cache with small blocks.
    private static func open(_ directory: URL, encrypted: Bool, fingerprint: String = "test") throws -> DiskCache {
        try DiskCache(
            cacheDirectory: directory.path, fingerprint: fingerprint, limit: 1 << 30, blockSize: 4,
            encrypted: encrypted)
    }

    /// An entry with random numbers of several types, a draft head and a state of the model.
    private static func entry() -> PromptCache.Entry {
        let attention = KVCacheSimple()
        let recurrent = MambaCache()
        let head = PromptCache.Drafter(layers: [KVCacheSimple()])
        let entry = PromptCache.Entry(layers: [attention, recurrent])
        for length in [5, 9] {
            let count = length - entry.tokens.count
            _ = attention.update(
                keys: MLXRandom.normal([1, 2, count, 8]).asType(.bfloat16),
                values: MLXRandom.normal([1, 2, count, 8]).asType(.float16))
            recurrent[0] = MLXRandom.normal([1, 3, 4])
            recurrent[1] = MLXRandom.randInt(low: 0, high: 1_000, [1, 6]).asType(.int32)
            let headCount = length - 1 - (head.layers[0].offset)
            let rows = MLXRandom.normal([1, 1, headCount, 4]).asType(.bfloat16)
            _ = head.layers[0].update(keys: rows, values: rows)
            head.boundaries[length] = MLXRandom.normal([1, 1, 16])
            var state = LMOutput.State()
            state[LMOutput.Key<MLXArray>("positionDeltas")] = MLXArray([-Int32(length)])
            entry.tokens = Array(tokens[..<length])
            entry.takeSnapshot()
            entry.states[length] = state
        }
        entry.drafter = head
        return entry
    }

    /// All files below `directory`.
    private static func files(in directory: URL) -> [URL] {
        let files = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: [.isRegularFileKey])
        return (files?.allObjects as? [URL] ?? []).filter {
            (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
        }
    }

    /// The bytes of every array of a loaded entry.
    private static func bytes(of entry: PromptCache.Entry) -> [Data] {
        let layers = entry.layers + (entry.drafter?.layers ?? [])
        let arrays =
            layers.flatMap(\.state) + (entry.drafter.map { Array($0.boundaries.values) } ?? [])
            + entry.states.values.flatMap { Array(((try? $0.serializedArrays()) ?? [:]).values) }
        return arrays.map { $0.asData(access: .copy).data }
    }

    @Test(arguments: [5, 9])
    func givesTheSameBitsAsThePlainCache(length: Int) throws {
        let entry = Self.entry()
        let loaded = try [false, true].map { encrypted in
            let directory = try DiskCacheTests.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            try Self.open(directory, encrypted: encrypted).write(entry)
            let disk = try Self.open(directory, encrypted: encrypted)
            let match = try #require(disk.findBestMatch(for: Array(Self.tokens[..<length]) + [1, 2]))
            #expect(match.length == length)
            return try disk.load(
                match.name, length: length, fresh: [KVCacheSimple(), MambaCache()], freshDrafter: [KVCacheSimple()],
                snapshotLayers: [1])
        }
        #expect(loaded[1].drafter != nil)
        #expect(loaded[1].states[length] != nil)
        #expect(loaded[1].tokens == Array(Self.tokens[..<length]))
        #expect(Self.bytes(of: loaded[0]) == Self.bytes(of: loaded[1]))
        #expect(loaded[1].layers[0].state.map(\.dtype) == [.bfloat16, .float16])
    }

    /// The index has the tokens in two places: its own file, and the log that SQLite writes first.
    @Test func noFileHoldsTheTokens() throws {
        let found = try [false, true].map { encrypted in
            let directory = try DiskCacheTests.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let disk = try Self.open(directory, encrypted: encrypted)
            try disk.write(Self.entry())
            let text = DiskCacheIndex.encodeTokens(Array(Self.tokens[2...3]))
            let files = Self.files(in: directory)
            #expect(files.contains { $0.lastPathComponent == "index.sqlite-wal" })
            for file in files {
                let mode = try FileManager.default.attributesOfItem(atPath: file.path)[.posixPermissions] as? Int
                if file.lastPathComponent == "key" || file.pathExtension == "safetensors" { #expect(mode == 0o600) }
            }
            return try withExtendedLifetime(disk) {
                try files.contains { try Data(contentsOf: $0).range(of: text) != nil }
            }
        }
        #expect(found == [true, false])
    }

    /// The same text gets another name in each cache folder, so a guess of the text cannot be checked.
    @Test func namesDependOnTheKey() throws {
        let entry = Self.entry()
        let names = try [false, true, true].map { encrypted in
            let directory = try DiskCacheTests.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let disk = try Self.open(directory, encrypted: encrypted)
            try disk.write(entry)
            let record = try #require(disk.records.first)
            return Set(
                [record.key] + record.value.blocks.flatMap { [$0.hash, $0.tokenHash] } + record.value.points.map(\.id))
        }
        #expect(names[0].isDisjoint(with: names[1]))
        #expect(names[1].isDisjoint(with: names[2]))
    }

    /// A changed byte in any file, or a file in the place of another, removes the conversation and never gives wrong numbers.
    @Test(arguments: ["blocks", "points"], ["changed", "swapped", "cut"])
    func damagedFilesAreRemoved(folder: String, damage: String) throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try Self.open(directory, encrypted: true)
        try disk.write(Self.entry())
        let files = Self.files(in: disk.directory.appendingPathComponent(folder))
        try #require(files.count >= 2)
        let contents = try files.map { try Data(contentsOf: $0) }
        for (index, file) in files.enumerated() {
            var data = contents[index]
            switch damage {
            case "changed":
                // The first array after the header, which belongs to a layer of the model.
                let header = data[8..<16].reversed().reduce(0) { $0 << 8 | Int($1) }
                data[16 + header + 20] ^= 1
            case "swapped": data = contents[(index + 1) % files.count]
            default: data = data.prefix(data.count / 2)
            }
            try data.write(to: file)
        }
        let cache = PromptCache(budget: 1 << 30, disk: disk)
        let lease = cache.lease(tokens: Self.tokens + [1, 2], key: nil) { [KVCacheSimple(), MambaCache()] }
        #expect(lease.decision == .miss)
        #expect(disk.records.isEmpty)
    }

    /// Tokens that do not open match nothing, and do not stop the writes of other conversations.
    @Test func damagedTokensLeaveTheOtherConversationsAlone() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try Self.open(directory, encrypted: true)
        try disk.write(Self.entry())
        try disk.index.execute("UPDATE conversations SET tokens_blob = zeroblob(length(tokens_blob));")
        #expect(disk.findBestMatch(for: Self.tokens + [1, 2]) == nil)
        try disk.write(DiskCacheTests.entry(tokens: Array(1...12), snapshots: [12]))
        #expect(disk.conversationCount == 2)
        #expect(disk.findBestMatch(for: Array(1...14))?.length == 12)
    }

    /// A damaged part of the draft head goes with its conversation. It would otherwise stay damaged for good.
    @Test func aDamagedHeadRemovesTheConversation() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try Self.open(directory, encrypted: true)
        try disk.write(Self.entry())
        for file in Self.files(in: disk.blocksDirectory) {
            // The arrays are in the order of their names, so the last one belongs to the head.
            var data = try Data(contentsOf: file)
            data[data.count - 20] ^= 1
            try data.write(to: file)
        }
        let cache = PromptCache(budget: 1 << 30, disk: disk)
        let lease = cache.lease(
            tokens: Self.tokens + [1, 2], key: nil, makeDrafterLayers: { [KVCacheSimple()] },
            makeLayers: { [KVCacheSimple(), MambaCache()] })
        #expect(lease.decision == .miss)
        #expect(disk.records.isEmpty)
    }

    /// Without a place for the key, the error is one that the load of a model survives.
    @Test func aKeyThatCannotBeWrittenIsAKeyError() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        let prompts = directory.appendingPathComponent("prompts")
        let manager = FileManager.default
        try manager.createDirectory(
            at: prompts, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o500])
        defer {
            try? manager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: prompts.path)
            try? manager.removeItem(at: directory)
        }
        #expect(throws: DiskCacheKeyError.self) { try Self.open(directory, encrypted: true) }
    }

    /// A switch in either direction removes the files of all models, not only those of the loaded one.
    @Test func aSwitchRemovesTheFilesOfAllModels() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let key = directory.appendingPathComponent("prompts/key")
        for encrypted in [false, true, false] {
            for model in ["first", "second"] {
                let disk = try Self.open(directory, encrypted: encrypted, fingerprint: model)
                #expect(disk.records.isEmpty)
                try disk.write(Self.entry())
            }
            #expect(FileManager.default.fileExists(atPath: key.path) == encrypted)
            // A start without a switch keeps both.
            for model in ["first", "second"] {
                #expect(try Self.open(directory, encrypted: encrypted, fingerprint: model).records.count == 1)
            }
            let next = try Self.open(directory, encrypted: !encrypted, fingerprint: "third")
            #expect(try next.index.listConversations().isEmpty)
            #expect(Self.files(in: directory).allSatisfy { $0.pathExtension != "safetensors" })
            _ = try Self.open(directory, encrypted: encrypted, fingerprint: "third")
        }
    }

    /// A key from another Mac does not open here. The cache then starts empty, with a key of its own.
    @Test(arguments: [0, 40, 200])
    func aKeyThatDoesNotWorkGivesAnEmptyCache(keptBytes: Int) throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try Self.open(directory, encrypted: true).write(Self.entry())
        let key = directory.appendingPathComponent("prompts/key")
        let before = try Data(contentsOf: key)
        try (before.prefix(keptBytes) + Data(count: before.count - keptBytes)).write(to: key)
        #expect(try Self.open(directory, encrypted: true).records.isEmpty)
        #expect(Self.files(in: directory).allSatisfy { $0.pathExtension != "safetensors" })
        try Self.open(directory, encrypted: true).write(Self.entry())
        #expect(try Self.open(directory, encrypted: true).records.count == 1)
    }
}
