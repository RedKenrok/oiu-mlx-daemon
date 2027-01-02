import Foundation
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUServer

/// Checks that names with an owner work in every place that takes a model name from outside.
@Suite struct ModelNamesServerTests {
    /// Adds an entry of the Hugging Face cache with empty weights to `directory`, and returns its snapshot.
    @discardableResult
    private func addModel(_ owner: String, _ name: String, to directory: URL) throws -> URL {
        let entry = directory.appendingPathComponent("models--\(owner)--\(name)")
        let snapshot = entry.appendingPathComponent("snapshots/0123abcd")
        for folder in [snapshot, entry.appendingPathComponent("refs")] {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        }
        try Data("0123abcd".utf8).write(to: entry.appendingPathComponent("refs/main"))
        for file in ["config.json", "tokenizer.json", "model.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: snapshot.appendingPathComponent(file))
        }
        return snapshot
    }

    /// `GET /v1/models/NAME` accepts a slash as it is and as `%2F`. A short name that two owners have gives both full names.
    @Test func routesNamesWithAnOwner() async throws {
        let daemon = try await TestDaemon.start(queueSize: 1, engine: FakeHostedEngine())
        let directory = daemon.root.appendingPathComponent("models")
        for owner in ["first", "second"] { try addModel(owner, "Model", to: directory) }
        for path in ["first/Model", "first%2FModel"] {
            let response = try await daemon.get(path: "/v1/models/\(path)")
            #expect(await response.waitFor(#""id":"first/Model""#), "\(path)")
            await response.close()
        }
        let lookup = try await daemon.get(path: "/v1/models/Model")
        #expect(await lookup.waitFor("first/Model, second/Model"))
        #expect(lookup.text.contains(" 400 "))
        await lookup.close()
        let chat = try await daemon.post(
            path: "/v1/chat/completions",
            body: #"{"model":"model","messages":[{"role":"user","content":"hi"}]}"#)
        #expect(await chat.waitFor("ambiguous_model"))
        await chat.close()
        await daemon.stop()
    }

    /// The calibration and the downloaded template of a cache entry have its full name, so another owner cannot take them over.
    @Test func keepsFilesApartByOwner() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-names-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = root.appendingPathComponent("models")
        let snapshot = try addModel("first", "Model", to: directory)
        let settingsFile = root.appendingPathComponent("config.toml")
        try Data("models_directory = \"\(directory.path)\"\n".utf8).write(to: settingsFile)
        let model = try #require(try ModelCatalog(Settings(explicit: settingsFile.path).configuration).models.first)
        #expect(model.model == snapshot.path)
        let fetched = try await ChatTemplateFetcher.fetch(
            for: model, settingsFile: settingsFile, fromRepository: "org/base",
            fetcher: { url in
                let list = #"[{"type":"file","path":"chat_template.jinja","lastCommit":{"id":"0123456789abcdef"}}]"#
                return (Data((url.path.contains("/api/models/") ? list : "{{ messages }}").utf8), 200)
            })
        #expect(fetched.savedPath.hasSuffix("/templates/first--Model.jinja"))
        #expect(fetched.settingKey == "models.first/Model.chat_template")

        try Calibration.Record(contextWindow: 4096, largestPrompt: 8192, workingSetBytes: 1)
            .save(name: model.name.fullName, cacheDirectory: root.path)
        try addModel("second", "Model", to: directory)
        let models = try ModelCatalog(Settings(explicit: settingsFile.path).configuration).models
        #expect(models.map(\.chatTemplate) == [fetched.savedPath, nil])
        let records = Calibration.Record.load(cacheDirectory: root.path)
        #expect(models.map { records[$0.name.fullName]?.contextWindow } == [4096, nil])
    }
}
