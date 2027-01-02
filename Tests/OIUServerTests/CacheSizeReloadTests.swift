import Foundation
import MLX
import MLXLMCommon
import NIOConcurrencyHelpers
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

extension EngineActor {
    /// The memory that the governor counts for prompt caches.
    var governedCacheBytes: Int { memoryGovernor.cacheBudgetBytes }

    /// The memory for older conversations, readable while a request holds the model.
    var cacheBudget: Int { cache.budget }

    /// Holds the model, as a running request does, until `gate` opens.
    func holdTurn(until gate: Gate) async {
        await withExclusiveTurn { try? await gate.wait() }
    }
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

    /// Puts three conversations of different text into the cache of `engine`, each just long enough for the disk cache.
    private static func addConversations(to engine: Engine) async throws {
        try await engine.performForTesting { _, cache, _ in
            let length = DiskCache.defaultMinimumTokens
            for start in [10_000, 20_000, 30_000] {
                let layer = KVCacheSimple()
                let values = MLXArray.zeros([1, 1, length, 8])
                _ = layer.update(keys: values, values: values)
                let entry = PromptCache.Entry(layers: [layer])
                entry.tokens = Array(start..<(start + length))
                entry.takeSnapshot()
                entry.lastUse = start
                cache.store(entry)
            }
        }
    }

    /// A server with a loaded engine, and the settings file that it reads on a reload.
    private struct Daemon {
        let root: URL
        let engineDirectory: URL
        let engine: Engine
        let host: ModelHost
        let server: Server

        /// The cache directory of the settings file.
        var cacheDirectory: URL { root.appendingPathComponent("cache") }

        /// Starts with `memory_cache = "16MB"` and the given `disk_cache`. `disk` is the disk cache that the engine already has. Without a `fingerprint`, the files of the model could not be read at the load.
        init(
            diskSize: String = "0", disk: sending DiskCache? = nil, fingerprint: String? = "chunked-engine"
        ) async throws {
            root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-sizes-\(UUID().uuidString)")
            let model = try LazyModelTests.makeCheckpoint(in: root, name: "Alpha")
            let configFile = root.appendingPathComponent("config.toml")
            try Self.write(memory: "16MB", disk: diskSize, model: model, root: root)
            let (engine, _, engineDirectory) = try StoppingTests.makeChunkedEngine(
                disk: disk, diskCacheFingerprint: fingerprint)
            self.engine = engine
            self.engineDirectory = engineDirectory
            host = ModelHost(
                readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {}, releaseWiredBuffers: {},
                engineLoader: { _, _, _ in engine })
            server = try Server(
                configuration: try Configuration.load(arguments: ["--config", configFile.path]), sockets: nil,
                readTimeout: .seconds(5), reloadArguments: ["--config", configFile.path], host: host)
            _ = try await host.loadHosted(for: server.catalog.models[0])
        }

        /// Writes the settings file with these sizes.
        private static func write(memory: String, disk: String, model: URL, root: URL) throws {
            let text = """
                model = "\(model.path)"
                cache_directory = "\(root.appendingPathComponent("cache").path)"
                memory_cache = "\(memory)"
                disk_cache = "\(disk)"
                """
            try Data(text.utf8).write(to: root.appendingPathComponent("config.toml"))
        }

        /// Writes the sizes to the settings file and reloads it.
        func reload(memory: String, disk: String) async throws {
            try Self.write(memory: memory, disk: disk, model: root.appendingPathComponent("Alpha"), root: root)
            #expect(await server.reload())
        }

        /// Waits until `count` tasks wait for the model.
        func waitForWaitingTurns(_ count: Int) async throws {
            while await engine.runtime.turnWaiters.count < count { try await Task.sleep(for: .milliseconds(5)) }
        }

        /// Removes the files.
        func cleanUp() {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: engineDirectory)
        }
    }

    /// Opens a disk cache outside the folder of a `Daemon`.
    private static func makeDisk(
        in directory: URL, saveArrays: @escaping DiskCache.FileSaver = DiskCache.save(arrays:metadata:to:)
    ) throws -> DiskCache {
        try DiskCache(
            cacheDirectory: directory.path, fingerprint: "reload-test", limit: 2_000_000_000, saveArrays: saveArrays)
    }

    /// Each reload changes the caches of the model that is already in memory, and keeps the most recent conversation.
    @Test func reloadChangesBothCacheSizesOfALoadedModel() async throws {
        let daemon = try await Daemon()
        defer { daemon.cleanUp() }
        let engine = daemon.engine
        try await Self.addConversations(to: engine)

        try await daemon.reload(memory: "64MB", disk: "2GB")
        await daemon.host.waitForPendingDiskWrite()
        #expect(
            try await Self.caches(of: engine)
                == Caches(budget: 64_000_000, diskLimit: 2_000_000_000, inMemory: 3, onDisk: 0))
        #expect(engine.hasDiskCache)
        #expect(await engine.runtime.governedCacheBytes == 64_000_000)

        // The conversations that no longer fit in memory move to the disk that the same reload makes larger.
        try await daemon.reload(memory: "0", disk: "3GB")
        await daemon.host.waitForPendingDiskWrite()
        #expect(
            try await Self.caches(of: engine) == Caches(budget: 0, diskLimit: 3_000_000_000, inMemory: 1, onDisk: 2))
        #expect(await engine.runtime.governedCacheBytes == 0)

        // A limit below the saved conversations removes them from the disk.
        try await daemon.reload(memory: "0", disk: "0.000001MB")
        #expect(try await Self.caches(of: engine) == Caches(budget: 0, diskLimit: 1, inMemory: 1, onDisk: 0))

        try await daemon.reload(memory: "0", disk: "0")
        #expect(try await Self.caches(of: engine) == Caches(budget: 0, diskLimit: nil, inMemory: 1, onDisk: 0))
        #expect(!engine.hasDiskCache)
    }

    /// While the conversations that a reload moves out of memory are written, the daemon is not idle, so it does not unload or exit and drop them. The bytes reach the counters.
    @Test func writesAfterAReloadKeepTheDaemonBusyAndAreCounted() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-sizes-disk-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let mayWrite = DispatchSemaphore(value: 0)
        let disk = try Self.makeDisk(in: directory) { arrays, metadata, url in
            _ = mayWrite.wait(timeout: .now() + 60)
            try DiskCache.save(arrays: arrays, metadata: metadata, to: url)
        }
        let daemon = try await Daemon(diskSize: "2GB", disk: disk)
        defer { daemon.cleanUp() }
        try await Self.addConversations(to: daemon.engine)
        #expect(daemon.server.idleMonitor.isIdle(for: 0))

        try await daemon.reload(memory: "0", disk: "2GB")
        #expect(!daemon.server.idleMonitor.isIdle(for: 0))
        for _ in 0..<100 { mayWrite.signal() }
        await daemon.host.waitForPendingDiskWrite()
        #expect(daemon.server.idleMonitor.isIdle(for: 0))
        #expect(try await Self.caches(of: daemon.engine).onDisk == 2)
        #expect(daemon.server.state.countersSnapshot.diskSegmentBytesWritten > 0)
    }

    /// Bytes that were written before a reload turns the disk cache off still reach the counters.
    @Test func bytesAreCountedWhenAReloadTurnsTheDiskCacheOff() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-sizes-disk-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let daemon = try await Daemon(diskSize: "2GB", disk: try Self.makeDisk(in: directory))
        defer { daemon.cleanUp() }
        try await Self.addConversations(to: daemon.engine)
        _ = try await daemon.engine.performForTesting { _, cache, _ in cache.writeAll() }

        try await daemon.reload(memory: "16MB", disk: "0")
        await daemon.host.waitForPendingDiskWrite()
        #expect(!daemon.engine.hasDiskCache)
        #expect(daemon.server.state.countersSnapshot.diskSegmentBytesWritten > 0)
    }

    /// When the disk cache cannot open, the next reload tries again, also when the settings file is still the same.
    @Test func reloadTriesAFailedDiskCacheAgain() async throws {
        let daemon = try await Daemon()
        defer { daemon.cleanUp() }
        let obstacle = daemon.cacheDirectory.appendingPathComponent("prompts")
        try FileManager.default.createDirectory(at: daemon.cacheDirectory, withIntermediateDirectories: true)
        try Data().write(to: obstacle)
        try await daemon.reload(memory: "64MB", disk: "2GB")
        #expect(try await Self.caches(of: daemon.engine).budget == 64_000_000)
        #expect(!daemon.engine.hasDiskCache)

        try FileManager.default.removeItem(at: obstacle)
        try await daemon.reload(memory: "64MB", disk: "2GB")
        #expect(daemon.engine.hasDiskCache)
        #expect(try await Self.caches(of: daemon.engine).diskLimit == 2_000_000_000)
    }

    /// When a reload turns the disk cache on and makes the memory smaller, a disk cache that cannot open leaves the conversations in memory. The next reload then applies both sizes.
    @Test func failedDiskCacheKeepsTheConversationsInMemory() async throws {
        let daemon = try await Daemon()
        defer { daemon.cleanUp() }
        try await Self.addConversations(to: daemon.engine)
        let obstacle = daemon.cacheDirectory.appendingPathComponent("prompts")
        try FileManager.default.createDirectory(at: daemon.cacheDirectory, withIntermediateDirectories: true)
        try Data().write(to: obstacle)
        try await daemon.reload(memory: "0", disk: "2GB")
        #expect(
            try await Self.caches(of: daemon.engine)
                == Caches(budget: 16 * 1024 * 1024, diskLimit: nil, inMemory: 3, onDisk: 0))

        try FileManager.default.removeItem(at: obstacle)
        try await daemon.reload(memory: "0", disk: "2GB")
        await daemon.host.waitForPendingDiskWrite()
        #expect(
            try await Self.caches(of: daemon.engine)
                == Caches(budget: 0, diskLimit: 2_000_000_000, inMemory: 1, onDisk: 2))
    }

    /// After a disk cache that could not open, a reload that no longer asks for one still makes the memory smaller.
    @Test func smallerMemoryAppliesOnceTheDiskCacheIsNotAskedFor() async throws {
        let daemon = try await Daemon()
        defer { daemon.cleanUp() }
        try FileManager.default.createDirectory(at: daemon.cacheDirectory, withIntermediateDirectories: true)
        try Data().write(to: daemon.cacheDirectory.appendingPathComponent("prompts"))
        try await daemon.reload(memory: "0", disk: "2GB")
        #expect(try await Self.caches(of: daemon.engine).budget == 16 * 1024 * 1024)
        try await daemon.reload(memory: "0", disk: "0")
        #expect(try await Self.caches(of: daemon.engine).budget == 0)
    }

    /// The log says what makes a failed disk cache work: another reload, or another load when the files of the model could not be read.
    @Test(arguments: [nil, "chunked-engine"] as [String?])
    func logSaysWhenAFailedDiskCacheCanWork(fingerprint: String?) async throws {
        let daemon = try await Daemon(fingerprint: fingerprint)
        defer { daemon.cleanUp() }
        try FileManager.default.createDirectory(at: daemon.cacheDirectory, withIntermediateDirectories: true)
        try Data().write(to: daemon.cacheDirectory.appendingPathComponent("prompts"))
        let lines = NIOLockedValueBox<[String]>([])
        let observer: @Sendable (String) -> Void = { line in lines.withLockedValue { $0.append(line) } }
        try await LogContext.$observer.withValue(observer) {
            try await daemon.reload(memory: "16MB", disk: "2GB")
        }
        let failure = try #require(
            lines.withLockedValue { $0.first { $0.contains("could not turn the disk cache on") } })
        #expect(failure.contains("the model must load again") == (fingerprint == nil))
        #expect(failure.contains("the next reload tries again") == (fingerprint != nil))
    }

    /// An unload or a stop writes the conversations that a reload moved out of memory. Only critical memory pressure drops those that still wait, because the daemon must then exit soon.
    @Test(arguments: [(nil, 3), (.shuttingDown, 3), (.memoryPressure, 2)] as [(EngineStopReason?, Int)])
    func unloadWritesConversationsThatAReloadMovedOut(stopReason: EngineStopReason?, saved: Int) async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-sizes-disk-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let (mayWrite, hasStarted) = (DispatchSemaphore(value: 0), Gate())
        let disk = try Self.makeDisk(in: directory) { arrays, metadata, url in
            hasStarted.open()
            _ = mayWrite.wait(timeout: .now() + 60)
            try DiskCache.save(arrays: arrays, metadata: metadata, to: url)
        }
        let daemon = try await Daemon(diskSize: "2GB", disk: disk)
        defer { daemon.cleanUp() }
        try await Self.addConversations(to: daemon.engine)
        try await daemon.reload(memory: "0", disk: "2GB")
        try await hasStarted.wait()

        // The first of two waiting conversations is being written when the stop comes.
        if let stopReason {
            await daemon.host.requestStop(reason: stopReason)
        } else {
            await daemon.host.stopPendingDiskWrites()
        }
        for _ in 0..<100 { mayWrite.signal() }
        #expect(await daemon.host.unload() != nil)
        #expect(try await Self.caches(of: daemon.engine).onDisk == saved)
    }

    /// The bytes that an unload or a stop writes reach the counters.
    @Test(arguments: [false, true]) func writesOfAnUnloadOrAStopAreCounted(stops: Bool) async throws {
        let daemon = try await TestDaemon.start(queueSize: 1, engine: FakeHostedEngine(persistedBytes: 1234))
        if stops {
            daemon.server.stop()
            try await daemon.running.value
        } else {
            let response = try await daemon.post(path: "/v1/oiu/unload", body: "{}")
            #expect(await response.waitFor("200 OK"))
            await response.close()
        }
        #expect(daemon.server.state.countersSnapshot.diskSegmentBytesWritten == 1234)
        await daemon.stop()
    }

    /// Carries a weak reference to an engine, which shows when the last owner lets go of it.
    private final class WeakEngine: @unchecked Sendable {
        weak var engine: FakeHostedEngine?
    }

    /// A change of the cache sizes that comes while an unload writes ends before the unload clears the buffers of MLX. Otherwise it still holds the model then.
    @Test func unloadWaitsForASizeChangeThatCameDuringItsWrite() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-sizes-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var configuration = Configuration()
        configuration.model = try LazyModelTests.makeCheckpoint(in: root, name: "Alpha").path
        configuration.memoryCache = .gigabytes(1)
        let (mayPersist, mayChange, sizeChangeStarted) = (Gate(), Gate(), NIOLockedValueBox<Gate?>(nil))
        let loaded = WeakEngine()
        let wasFreed = NIOLockedValueBox<Bool?>(nil)
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in },
            clearMLXCache: { wasFreed.withLockedValue { $0 = loaded.engine == nil } }, releaseWiredBuffers: {},
            engineLoader: { _, _, _ in
                let engine = FakeHostedEngine(persistGate: mayPersist, sizeChangeGate: mayChange)
                loaded.engine = engine
                sizeChangeStarted.withLockedValue { $0 = engine.sizeChangeStarted }
                return engine
            })
        _ = try await host.loadHosted(for: try ModelCatalog(configuration).models[0])
        let unload = Task { await host.unload() }
        while loaded.engine?.persistCount.withLockedValue({ $0 }) == 0 { try await Task.sleep(for: .milliseconds(5)) }

        configuration.memoryCache = .gigabytes(2)
        let catalog = try ModelCatalog(configuration)
        let change = Task { await host.applyCacheSizes(of: catalog) }
        try await sizeChangeStarted.withLockedValue { $0 }?.wait()
        mayPersist.open()
        // The unload has let go of the model and now only waits for the change.
        while await host.loadedModel != nil { try await Task.sleep(for: .milliseconds(5)) }
        mayChange.open()
        await change.value
        #expect(await unload.value != nil)
        #expect(wasFreed.withLockedValue { $0 } == true)
    }

    /// A reload leaves the running request alone. Of two reloads that wait for it, the last one decides.
    @Test func reloadWaitsForTheRunningRequestAndTheLastOneDecides() async throws {
        let daemon = try await Daemon()
        defer { daemon.cleanUp() }
        let (hasStarted, mayFinish) = (Gate(), Gate())
        let prompt = RenderedPrompt(tokens: Array(0..<8), primedReasoning: false, snapshotPoints: [4])
        let request = try ChatRequest.parse(
            Data(#"{"model":"test","messages":[{"role":"user","content":"hi"}],"temperature":0}"#.utf8))
        let answer = Task {
            try await daemon.engine.generate(prompt: prompt, request: request, maxTokens: 4) { _ in
                hasStarted.open()
                try? await mayFinish.wait()
            }
        }
        try await hasStarted.wait()
        let first = Task { try await daemon.reload(memory: "64MB", disk: "2GB") }
        try await daemon.waitForWaitingTurns(1)
        #expect(await daemon.engine.runtime.cacheBudget == 16 * 1024 * 1024)
        #expect(!daemon.engine.hasDiskCache)

        // These are the sizes that the model was loaded with.
        let second = Task { try await daemon.reload(memory: "16MB", disk: "0") }
        while daemon.server.configuration.memoryCache.bytes != 16_000_000 {
            try await Task.sleep(for: .milliseconds(5))
        }
        mayFinish.open()
        #expect(try await answer.value.generatedTokens == 4)
        try await first.value
        try await second.value
        #expect(await daemon.engine.runtime.cacheBudget == 16_000_000)
        #expect(!daemon.engine.hasDiskCache)
    }

    /// A reload that comes during an unload leaves the old engine alone, because its limits would then count for the whole process.
    @Test func reloadDuringAnUnloadChangesNothing() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-sizes-disk-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let daemon = try await Daemon(diskSize: "2GB", disk: try Self.makeDisk(in: directory))
        defer { daemon.cleanUp() }
        let (mayFinish, hasReloaded) = (Gate(), Gate())
        let running = Task { await daemon.engine.runtime.holdTurn(until: mayFinish) }
        while await !daemon.engine.runtime.isTurnActive { try await Task.sleep(for: .milliseconds(5)) }
        let unload = Task { await daemon.host.unload() }
        try await daemon.waitForWaitingTurns(1)
        let reload = Task {
            try await daemon.reload(memory: "64MB", disk: "0")
            hasReloaded.open()
        }
        // The reload either waits behind the unload or has nothing to wait for.
        while await daemon.engine.runtime.turnWaiters.count < 2, !hasReloaded.isOpen {
            try await Task.sleep(for: .milliseconds(5))
        }
        mayFinish.open()
        await running.value
        #expect(await unload.value != nil)
        try await reload.value
        #expect(await daemon.engine.runtime.cacheBudget == 16 * 1024 * 1024)
        #expect(daemon.engine.hasDiskCache)
        #expect(await daemon.host.loadedModel == nil)
    }

    /// An unload that comes while a reload waits for the model ends that reload without a change.
    @Test func unloadEndsAReloadThatWaits() async throws {
        let daemon = try await Daemon()
        defer { daemon.cleanUp() }
        let mayFinish = Gate()
        let running = Task { await daemon.engine.runtime.holdTurn(until: mayFinish) }
        while await !daemon.engine.runtime.isTurnActive { try await Task.sleep(for: .milliseconds(5)) }
        let reload = Task { try await daemon.reload(memory: "64MB", disk: "2GB") }
        try await daemon.waitForWaitingTurns(1)
        let unload = Task { await daemon.host.unload() }
        while !daemon.engine.isUnloading { try await Task.sleep(for: .milliseconds(5)) }
        #expect(await daemon.host.loadedModel != nil)
        mayFinish.open()
        await running.value
        try await reload.value
        #expect(await unload.value != nil)
        #expect(await daemon.engine.runtime.cacheBudget == 16 * 1024 * 1024)
        #expect(!daemon.engine.hasDiskCache)
    }
}
