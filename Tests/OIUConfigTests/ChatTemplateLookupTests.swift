import Foundation
import Testing

@testable import OIUConfig

/// Checks where oiu takes the chat template of a checkpoint from, and that the cache fingerprint follows it.
@Suite struct ChatTemplateLookupTests {
    /// Makes an empty temporary checkpoint folder.
    private func makeFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen4"}"#.utf8).write(to: folder.appendingPathComponent("config.json"))
        return folder
    }

    /// Writes `text` to a path in `folder`, and makes the folders above it.
    private func write(_ text: String, to path: String, in folder: URL) throws {
        let file = folder.appendingPathComponent(path)
        try FileManager.default.createDirectory(
            at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: file)
    }

    /// Each place wins from the ones after it.
    @Test func usesTheFirstTemplateInOrder() throws {
        let folder = try makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        /// The text and the source of the template that oiu uses now.
        func found(_ configuredPath: String? = nil) throws -> (String, ChatTemplateLookup.Source)? {
            try ChatTemplateLookup.find(in: folder, configuredPath: configuredPath).map { ($0.text, $0.source) }
        }
        #expect(try found() == nil)
        try write("compatibility", to: "tokenizer-compat/chat_template.jinja", in: folder)
        #expect(try #require(try found()) == ("compatibility", .compatibilityFile))
        try write(#"{"chat_template":"configuration"}"#, to: "tokenizer_config.json", in: folder)
        #expect(try #require(try found()) == ("configuration", .tokenizerConfiguration))
        try write("checkpoint", to: "chat_template.jinja", in: folder)
        #expect(try #require(try found()) == ("checkpoint", .checkpointFile))
        try write("setting", to: "own.jinja", in: folder)
        let own = folder.appendingPathComponent("own.jinja").path
        #expect(try #require(try found(own)) == ("setting", .setting))
    }

    /// A missing configured file must not fall back to another template, because that would silently change the prompts.
    @Test func refusesAMissingConfiguredFile() throws {
        let folder = try makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        try write("checkpoint", to: "chat_template.jinja", in: folder)
        let error = #expect(throws: ConfigurationError.self) {
            try ChatTemplateLookup.find(in: folder, configuredPath: folder.appendingPathComponent("gone").path)
        }
        #expect(error?.message.contains("Could not read chat_template") == true)
    }

    /// The template in `tokenizer-compat/` counts only when it is the one in use, and like the same file in the setting.
    @Test func fingerprintFollowsTheTemplateInUse() throws {
        let folder = try makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        /// The fingerprint of the files as they are now.
        func fingerprint(_ template: URL? = nil) throws -> String {
            try CacheDirectorySupport.checkpointFingerprint(
                modelDirectory: folder, chatTemplateFile: template, modelCode: ["all": "test"])
        }
        let path = ChatTemplateLookup.compatibilityPath
        let without = try fingerprint()
        try write("first", to: path, in: folder)
        let first = try fingerprint()
        #expect(first != without)
        #expect(try fingerprint(folder.appendingPathComponent(path)) == first)
        try write("second", to: path, in: folder)
        #expect(try fingerprint() != first)

        try write("checkpoint", to: "chat_template.jinja", in: folder)
        let own = try fingerprint()
        try write("third", to: path, in: folder)
        #expect(try fingerprint() == own)
    }

    /// `oiu settings` names the file that holds the template.
    @Test func settingsShowTheSource() throws {
        let folder = try makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appendingPathComponent("config.toml")
        try Data("model = \"\(folder.path)\"\n".utf8).write(to: file)
        /// The value and the source of the template row.
        func row() throws -> (String?, String?) {
            let key = "models.\(folder.lastPathComponent).chat_template"
            let rows = try Settings(explicit: file.path).report(key: nil, describe: false)
            let row = try #require(rows.first { $0["key"] as? String == key })
            return (row["value"] as? String, row["source"] as? String)
        }
        #expect(try row() == ("", "none"))
        try write("compatibility", to: ChatTemplateLookup.compatibilityPath, in: folder)
        let (value, source) = try row()
        #expect(value?.hasSuffix("/tokenizer-compat/chat_template.jinja") == true)
        #expect(source == "checkpoint")
    }
}
