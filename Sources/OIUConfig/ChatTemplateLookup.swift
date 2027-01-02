import Foundation

/// The chat template that oiu uses for a checkpoint, and where it comes from.
///
/// The prompts, the advertised capabilities, `oiu doctor`, `oiu settings` and the cache fingerprint all take the template from here, so that they never describe different templates.
public struct ChatTemplateLookup: Sendable {
    /// The places that can hold a template, in the order in which `find` tries them.
    public enum Source: Sendable {
        /// The file that the `chat_template` setting names.
        case setting
        /// `chat_template.jinja` in the checkpoint.
        case checkpointFile
        /// The `chat_template` field of `tokenizer_config.json`.
        case tokenizerConfiguration
        /// The template that the authors publish for programs that do not run their Python code.
        case compatibilityFile
    }

    /// Where Qwen publishes the Jinja template of models that render chats with Python code. oiu takes nothing else from that folder.
    public static let compatibilityPath = "tokenizer-compat/chat_template.jinja"

    /// Where the template comes from.
    public let source: Source
    /// The file that holds the template.
    public let file: URL
    /// The Jinja source.
    public let text: String

    /// Finds the template for the checkpoint in `directory`, or nil when it has none. `configuredPath` is the `chat_template` setting.
    ///
    /// A configured file that cannot be read is an error, because another template would silently change the prompts.
    public static func find(in directory: URL, configuredPath: String?) throws -> ChatTemplateLookup? {
        if let configuredPath, !configuredPath.isEmpty {
            let file = URL(fileURLWithPath: Configuration.expand(configuredPath))
            guard let text = try? String(contentsOf: file, encoding: .utf8) else {
                throw ConfigurationError(message: "Could not read chat_template at \(file.path).")
            }
            return ChatTemplateLookup(source: .setting, file: file, text: text)
        }
        let checkpointFile = directory.appendingPathComponent("chat_template.jinja")
        if let text = try? String(contentsOf: checkpointFile, encoding: .utf8) {
            return ChatTemplateLookup(source: .checkpointFile, file: checkpointFile, text: text)
        }
        let tokenizerConfiguration = directory.appendingPathComponent("tokenizer_config.json")
        if let data = try? Data(contentsOf: tokenizerConfiguration),
            let values = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let text = values["chat_template"] as? String, !text.isEmpty
        {
            return ChatTemplateLookup(source: .tokenizerConfiguration, file: tokenizerConfiguration, text: text)
        }
        let compatibilityFile = directory.appendingPathComponent(compatibilityPath)
        if let text = try? String(contentsOf: compatibilityFile, encoding: .utf8) {
            return ChatTemplateLookup(source: .compatibilityFile, file: compatibilityFile, text: text)
        }
        return nil
    }
}
