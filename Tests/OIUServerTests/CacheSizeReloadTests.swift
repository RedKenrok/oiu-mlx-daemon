import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUServer

extension EngineActor {
    /// The memory that the governor counts for prompt caches.
    var governedCacheBytes: Int { memoryGovernor.cacheBudgetBytes }
}

/// Tests that a reload gives a loaded model the new sizes of the prompt caches in memory and on disk.
@Suite(.serialized) struct CacheSizeReloadTests {
    /// What the caches of a loaded engine look like.
    private struct Caches: Equatable {
        var budget: Int
        var diskLimit: Int?
        var inMemory: Int
        var onDisk: Int
    }

    /// Reads the caches of `engine`.
    private static func caches(of engine: Engine) async throws -> Caches {
        try await engine.performForTesting { _, cache, _ in
            Caches(
                budget: cache.budget, diskLimit: cache.disk?.limit, inMemory: cache.entries.count,
                onDisk: cache.disk?.conversationCount ?? 0)
        }
    }

    /// Puts three conversations of different text into the cache of `engine`.
    private static func addConversations(to engine: Engine) async throws {
        try await engine.performForTesting { _, cache, _ in
            for start in [100, 200, 300] {
                let layer = KVCacheSimple()
                let values = MLXArray.zeros([1, 1, 4, 8])
                _ = layer.update(keys: values, values: values)
                let entry = PromptCache.Entry(layers: [layer])
                entry.tokens = Array(start..<(start + 4))
                entry.takeSnapshot()
                entry.lastUse = start
                cache.store(entry)
            }
        }
    }

    /// Each reload changes the caches of the model that is already in memory, and keeps the most recent conversation.
    @Test func reloadChangesBothCacheSizesOfALoadedModel() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-sizes-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let model = try LazyModelTests.makeCheckpoint(in: root, name: "Alpha")
        let configFile = root.appendingPathComponent("config.toml")
        func writeSizes(memory: String, disk: String) throws {
            let text = """
                model = "\(model.path)"
                cache_directory = "\(root.appendingPathComponent("cache").path)"
                memory_cache = "\(memory)"
                disk_cache = "\(disk)"
                """
            try Data(text.utf8).write(to: configFile)
        }
        try writeSizes(memory: "16MB", disk: "0")
        let (engine, _, engineDirectory) = try StoppingTests.makeChunkedEngine()
        defer { try? FileManager.default.removeItem(at: engineDirectory) }
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {}, releaseWiredBuffers: {},
            engineLoader: { _, _, _ in engine })
        let server = try Server(
            configuration: try Configuration.load(arguments: ["--config", configFile.path]), sockets: nil,
            readTimeout: .seconds(5), reloadArguments: ["--config", configFile.path], host: host)
        _ = try await host.loadHosted(for: server.catalog.models[0])
        try await Self.addConversations(to: engine)

        try writeSizes(memory: "64MB", disk: "2GB")
        #expect(await server.reload())
        await host.waitForPendingDiskWrite()
        #expect(
            try await Self.caches(of: engine)
                == Caches(budget: 64_000_000, diskLimit: 2_000_000_000, inMemory: 3, onDisk: 0))
        #expect(engine.hasDiskCache)
        #expect(await engine.runtime.governedCacheBytes == 64_000_000)

        // The conversations that no longer fit in memory move to the disk that the same reload makes larger.
        try writeSizes(memory: "0", disk: "3GB")
        #expect(await server.reload())
        await host.waitForPendingDiskWrite()
        #expect(
            try await Self.caches(of: engine) == Caches(budget: 0, diskLimit: 3_000_000_000, inMemory: 1, onDisk: 2))
        #expect(await engine.runtime.governedCacheBytes == 0)

        // A limit below the saved conversations removes them from the disk.
        try writeSizes(memory: "0", disk: "0.000001MB")
        #expect(await server.reload())
        #expect(try await Self.caches(of: engine) == Caches(budget: 0, diskLimit: 1, inMemory: 1, onDisk: 0))

        try writeSizes(memory: "0", disk: "0")
        #expect(await server.reload())
        #expect(try await Self.caches(of: engine) == Caches(budget: 0, diskLimit: nil, inMemory: 1, onDisk: 0))
        #expect(!engine.hasDiskCache)
    }
}
