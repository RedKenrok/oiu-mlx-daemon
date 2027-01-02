import Foundation
import NIOConcurrencyHelpers
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// Checks that a running daemon notices changes in its models directory, and that it never mixes up two checkpoints when a name moves from one to the other.
@Suite struct NewDownloadsTests {
    /// A daemon on a folder that stands for the Hugging Face cache, with fake engines. It records the path of every checkpoint that it loads.
    private struct CacheDaemon {
        let daemon: TestDaemon
        /// The folder with the models.
        let cache: URL
        let loadedPaths: NIOLockedValueBox<[String]>

        /// Starts a daemon after `prepare` wrote the first models. `engine` gives the engine for the path of a checkpoint.
        static func start(
            engine: @escaping @Sendable (String) -> FakeHostedEngine = { _ in FakeHostedEngine() },
            settings: (inout Configuration, URL) -> Void = { $0.modelsDirectory = $1.path },
            prepare: (URL) throws -> Void
        ) async throws -> CacheDaemon {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-new-\(UUID().uuidString)")
            let cache = root.appendingPathComponent("models")
            try prepare(cache)
            var configuration = Configuration()
            settings(&configuration, cache)
            configuration.cacheDirectory = root.appendingPathComponent("cache").path
            configuration.socket = "/tmp/oiu-new-\(UUID().uuidString.prefix(8)).sock"
            let loadedPaths = NIOLockedValueBox<[String]>([])
            let host = ModelHost(
                readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
                releaseWiredBuffers: {},
                engineLoader: { model, _, _ in
                    loadedPaths.withLockedValue { $0.append(model.model) }
                    return engine(model.model)
                })
            let server = try Server(configuration: configuration, sockets: nil, readTimeout: .seconds(60), host: host)
            let running = Task { try await server.run() }
            let daemon = TestDaemon(server: server, socket: configuration.socket, root: root, running: running)
            #expect(await daemon.eventually { Server.socketAnswers(daemon.socket) })
            return CacheDaemon(daemon: daemon, cache: cache, loadedPaths: loadedPaths)
        }

        /// Sends a chat request for `model`.
        func chat(_ model: String, stream: Bool = false) async throws -> RawConnection {
            try await daemon.post(
                path: "/v1/chat/completions",
                body: #"{"model":"\#(model)","stream":\#(stream),"messages":[{"role":"user","content":"hi"}]}"#)
        }

        /// The names in `/v1/models`, and whether each model has an MTP head.
        func list() async throws -> String {
            let response = try await daemon.get(path: "/v1/models")
            #expect(await response.waitUntilClosed(seconds: 60))
            await response.close()
            return response.text
        }
    }

    /// Adds a version of a cache entry, which `refs/main` names from then on, and returns its folder.
    @discardableResult
    private static func addVersion(_ commit: String, of entry: String, in cache: URL) throws -> URL {
        let folder = cache.appendingPathComponent(entry)
        let snapshot = try LazyModelTests.makeCheckpoint(in: folder.appendingPathComponent("snapshots"), name: commit)
        try FileManager.default.createDirectory(
            at: folder.appendingPathComponent("refs"), withIntermediateDirectories: true)
        try Data(commit.utf8).write(to: folder.appendingPathComponent("refs/main"))
        return snapshot
    }

    /// A download that finishes changes only the folders of its own entry. The next request by name must find it, and the list must show it.
    @Test func aFinishedDownloadAppears() async throws {
        let started = try await CacheDaemon.start { cache in
            try Self.addVersion("aaaa", of: "models--a--First", in: cache)
            let second = try Self.addVersion("bbbb", of: "models--a--Second", in: cache)
            try FileManager.default.removeItem(at: second.appendingPathComponent("model.safetensors"))
        }
        #expect(try await !started.list().contains("Second"))
        let weights = started.cache.appendingPathComponent("models--a--Second/snapshots/bbbb/model.safetensors")
        try Data().write(to: weights)
        #expect(try await started.list().contains(#""id":"Second""#))
        let answer = try await started.chat("Second")
        #expect(await answer.waitFor("Hello."))
        await answer.close()
        await started.daemon.stop()
    }

    /// A new version has the same name and another path. The running request finishes on the old version, and the next request uses the new one. This also holds for a daemon that serves one model by its name.
    @Test(arguments: [false, true])
    func aNewVersionWaitsForTheRunningRequest(isOneModel: Bool) async throws {
        let gate = Gate()
        let started = try await CacheDaemon.start(
            engine: { path in
                path.hasSuffix("aaaa")
                    ? FakeHostedEngine(script: [.content("old version")], gate: gate)
                    : FakeHostedEngine(script: [.content("new version")])
            },
            settings: { configuration, cache in
                if isOneModel {
                    configuration.model = "a/Model"
                    configuration.searchDirectory = cache.path
                } else {
                    configuration.modelsDirectory = cache.path
                }
            },
            prepare: { try Self.addVersion("aaaa", of: "models--a--Model", in: $0) })
        let first = try await started.chat("Model")
        #expect(await started.daemon.eventually { started.loadedPaths.withLockedValue { $0.count } == 1 })
        try Self.addVersion("bbbb", of: "models--a--Model", in: started.cache)
        let second = try await started.chat("Model")
        #expect(await started.daemon.eventually { started.daemon.waiting == 1 })
        gate.open()
        #expect(await first.waitFor("old version"))
        #expect(await second.waitFor("new version"))
        let commits = started.loadedPaths.withLockedValue { $0.map { String($0.suffix(4)) } }
        #expect(commits == ["aaaa", "bbbb"])
        for connection in [first, second] { await connection.close() }
        await started.daemon.stop()
    }

    /// A second owner changes the listed name of the loaded model, which must not load its weights again. A plain folder takes over the short name, which must not reach the loaded model any more.
    @Test func aNameMovesToAnotherCheckpoint() async throws {
        let started = try await CacheDaemon.start { try Self.addVersion("aaaa", of: "models--a--Model", in: $0) }
        let daemon = started.daemon
        /// Sends a request for `name` and returns the checkpoints that were loaded so far, by the last part of their path.
        func loads(after name: String) async throws -> [String] {
            let answer = try await started.chat(name)
            #expect(await answer.waitFor("Hello."), "\(name)")
            await answer.close()
            return started.loadedPaths.withLockedValue { $0.map { URL(fileURLWithPath: $0).lastPathComponent } }
        }
        #expect(try await loads(after: "Model") == ["aaaa"])
        #expect(await daemon.server.host.loadedModel == "Model")

        try Self.addVersion("bbbb", of: "models--b--Model", in: started.cache)
        #expect(try await loads(after: "a/Model") == ["aaaa"])
        #expect(await daemon.server.host.loadedModel == "a/Model")
        let load = try await daemon.post(path: "/v1/oiu/load", body: #"{"model":"a/Model"}"#)
        #expect(await load.waitFor(#""already_loaded":true"#))
        await load.close()

        _ = try LazyModelTests.makeCheckpoint(in: started.cache, name: "Model")
        #expect(try await loads(after: "Model") == ["aaaa", "Model"])
        #expect(try await loads(after: "a/Model") == ["aaaa", "Model", "aaaa"])
        await daemon.stop()
    }

    /// The loaded embedding model and a renderer that is ready belong to a checkpoint and not to a name.
    @Test func otherModelsFollowTheCheckpointToo() async throws {
        let loadedPaths = NIOLockedValueBox<[String]>([])
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {}, releaseWiredBuffers: {},
            engineLoader: { _, _, _ in FakeHostedEngine() },
            embeddingLoader: { model in
                loadedPaths.withLockedValue { $0.append(model.model) }
                return FakeHostedEmbeddingEngine(modelName: model.resolvedModelID)
            })
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-new-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var models: [Configuration] = []
        for (folder, name) in [("first", "Name"), ("first", "Other"), ("second", "Name")] {
            var model = Configuration()
            model.model = try LazyModelTests.makeCheckpoint(in: root, name: folder).path
            model.modelID = name
            model.cacheDirectory = root.appendingPathComponent("cache").path
            models.append(model)
        }
        for (index, loads) in [(0, 1), (1, 1), (2, 2)] {
            _ = try await host.loadEmbedding(for: models[index])
            #expect(loadedPaths.withLockedValue { $0.count } == loads)
            #expect(await host.loadedEmbeddingModel == models[index].modelID)
        }
        _ = try await host.renderer(for: models[0])
        try Data("another template".utf8).write(to: root.appendingPathComponent("second/chat_template.jinja"))
        let request = try ChatRequest.parse(
            Data(#"{"model":"Name","messages":[{"role":"user","content":"hello"}]}"#.utf8))
        let prompts = [
            try await host.renderer(for: models[1]).render(request).tokens,
            try await host.renderer(for: models[2]).render(request).tokens,
        ]
        #expect(prompts[0] != prompts[1])
    }

    /// Small files can arrive after the model is complete, also in a folder that is there already.
    @Test func lateFilesAreNoticed() async throws {
        let header = Data(#"{"mtp.weight":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#.utf8)
        let started = try await CacheDaemon.start { cache in
            let snapshot = try Self.addVersion("aaaa", of: "models--a--Model", in: cache)
            try Data(#"{"model_type":"llama","mtp_file":"optiq/mtp.safetensors"}"#.utf8)
                .write(to: snapshot.appendingPathComponent("config.json"))
            try FileManager.default.createDirectory(
                at: snapshot.appendingPathComponent("optiq"), withIntermediateDirectories: true)
        }
        #expect(try await started.list().contains(#""mtp":false"#))
        let size = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
        try (size + header).write(
            to: started.cache.appendingPathComponent("models--a--Model/snapshots/aaaa/optiq/mtp.safetensors"))
        #expect(try await started.list().contains(#""mtp":true"#))
        await started.daemon.stop()
    }

    /// A new version whose weights are there before its template must not reach the clients. Without the wait, the daemon would load it and keep it.
    @Test func aVersionWithoutItsTemplateWaits() async throws {
        let started = try await CacheDaemon.start { try Self.addVersion("aaaa", of: "models--a--Model", in: $0) }
        /// Sends a request and returns the commits of the checkpoints that were loaded so far.
        func loads() async throws -> [String] {
            let answer = try await started.chat("Model")
            #expect(await answer.waitFor("Hello."))
            await answer.close()
            return started.loadedPaths.withLockedValue { $0.map { String($0.suffix(4)) } }
        }
        #expect(try await loads() == ["aaaa"])
        let next = try Self.addVersion("bbbb", of: "models--a--Model", in: started.cache)
        let template = next.appendingPathComponent("chat_template.jinja")
        let text = try Data(contentsOf: template)
        try FileManager.default.removeItem(at: template)
        for _ in 0..<2 { #expect(try await loads() == ["aaaa"]) }
        try text.write(to: template)
        #expect(try await loads() == ["aaaa", "bbbb"])
        await started.daemon.stop()
    }

    /// The last model can go away while the daemon runs. The list is then empty, a request says why it fails without a local path, and the log has the reason once. A later download appears.
    @Test(arguments: [false, true])
    func theLastModelCanGoAndComeBack(isOneModel: Bool) async throws {
        let lines = NIOLockedValueBox<[String]>([])
        let observer: @Sendable (String) -> Void = { line in lines.withLockedValue { $0.append(line) } }
        try await LogContext.$observer.withValue(observer) {
            let started = try await CacheDaemon.start(
                settings: { configuration, cache in
                    if isOneModel {
                        configuration.model = "a/Model"
                        configuration.searchDirectory = cache.path
                    } else {
                        configuration.modelsDirectory = cache.path
                    }
                },
                prepare: { try Self.addVersion("aaaa", of: "models--a--Model", in: $0) })
            #expect(try await started.list().contains(#""id":"Model""#))
            // The model is in memory when its folder goes away.
            let loaded = try await started.chat("Model")
            #expect(await loaded.waitFor("Hello."))
            await loaded.close()
            try FileManager.default.removeItem(at: started.cache.appendingPathComponent("models--a--Model"))
            #expect(try await started.list().contains(#""data":[]"#))
            for _ in 0..<2 {
                let answer = try await started.chat("Model")
                #expect(await answer.waitFor("no models to serve"))
                #expect(!answer.text.contains(started.cache.path))
                await answer.close()
            }
            let reason = " in \(started.cache.path). "
            #expect(lines.withLockedValue { $0.filter { $0.contains(reason) }.count } == 1)
            try Self.addVersion("bbbb", of: "models--a--Model", in: started.cache)
            #expect(try await started.list().contains(#""id":"Model""#))
            await started.daemon.stop()
        }
    }

    /// A disk with the models can go away for a moment. The list stays, and so does the version in use while a newer one lacks a small file.
    @Test func aFolderThatCannotBeReadKeepsTheList() async throws {
        let started = try await CacheDaemon.start { cache in
            let old = try Self.addVersion("aaaa", of: "models--a--Model", in: cache)
            try Data("{}".utf8).write(to: old.appendingPathComponent("generation_config.json"))
        }
        #expect(try await started.list().contains(#""id":"Model""#))
        try Self.addVersion("bbbb", of: "models--a--Model", in: started.cache)
        let away = started.cache.deletingLastPathComponent().appendingPathComponent("away")
        try FileManager.default.moveItem(at: started.cache, to: away)
        #expect(try await started.list().contains(#""id":"Model""#))
        try FileManager.default.moveItem(at: away, to: started.cache)
        let answer = try await started.chat("Model")
        #expect(await answer.waitFor("Hello."))
        await answer.close()
        #expect(started.loadedPaths.withLockedValue { $0.map { ($0 as NSString).lastPathComponent } } == ["aaaa"])
        await started.daemon.stop()
    }

    /// Two models with one alias give an error. The daemon says so once, keeps the old list, and scans again after the next change.
    @Test func aFailedScanIsLoggedOnce() async throws {
        let lines = NIOLockedValueBox<[String]>([])
        let observer: @Sendable (String) -> Void = { line in lines.withLockedValue { $0.append(line) } }
        try await LogContext.$observer.withValue(observer) {
            let started = try await CacheDaemon.start(
                settings: { configuration, cache in
                    configuration.modelsDirectory = cache.path
                    configuration.profiles = ["a/Model": ["model_id": "Plain"]]
                },
                prepare: { try Self.addVersion("aaaa", of: "models--a--Model", in: $0) })
            let plain = try LazyModelTests.makeCheckpoint(in: started.cache, name: "Plain")
            for name in ["Gone", "Gone", "Plain"] {
                let answer = try await started.chat(name)
                #expect(await answer.waitFor(name == "Gone" ? "model_not_found" : "Hello."))
                await answer.close()
            }
            #expect(lines.withLockedValue { $0.filter { $0.contains("ambiguous model name Plain") }.count } == 1)
            try FileManager.default.removeItem(at: plain)
            try Self.addVersion("bbbb", of: "models--a--Second", in: started.cache)
            #expect(try await started.list().contains(#""id":"Second""#))
            await started.daemon.stop()
        }
    }

    /// The state stays equal while nothing changes, because the daemon scans again after every difference.
    @Test func theStateChangesOnlyWithTheFolder() throws {
        let cache = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-state-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: cache) }
        try Self.addVersion("aaaa", of: "models--a--Model", in: cache)
        _ = try LazyModelTests.makeCheckpoint(in: cache, name: "Plain")
        var previous = ModelsDirectoryState(directory: cache.path)
        /// Whether the folder looks different from the last call.
        func hasChanged() -> Bool {
            let state = ModelsDirectoryState(directory: cache.path)
            defer { previous = state }
            return state != previous
        }
        #expect(!hasChanged())
        try Data("bbbb".utf8).write(to: cache.appendingPathComponent("models--a--Model/refs/main"))
        #expect(hasChanged())
        try Data().write(to: cache.appendingPathComponent("models--a--Model/snapshots/aaaa/new.json"))
        #expect(hasChanged())
        try Data().write(to: cache.appendingPathComponent("Plain/new.json"))
        #expect(hasChanged())
        #expect(!hasChanged())

        // A program can write into a file in its place, which leaves the date of the folder.
        for file in ["config.json", "tokenizer_config.json", "chat_template.jinja"] {
            let handle = try FileHandle(forWritingTo: cache.appendingPathComponent("Plain/\(file)"))
            try handle.seekToEnd()
            try handle.write(contentsOf: Data(" ".utf8))
            try handle.close()
            #expect(hasChanged(), "\(file)")
        }
        // Datasets and spaces share the cache, and change without a change of the models.
        for entry in ["datasets--a--Data", "spaces--a--Space"] {
            let folder = cache.appendingPathComponent(entry)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            #expect(!hasChanged(), "\(entry)")
            try Data("{}".utf8).write(to: folder.appendingPathComponent("config.json"))
            #expect(!hasChanged(), "\(entry)")
        }
        #expect(try ModelDiscovery.models(in: cache.path).map(\.name.fullName) == ["a/Model", "Plain"])
    }
}
