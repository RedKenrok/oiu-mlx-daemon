import Foundation
import Testing
import Tokenizers
import os

@testable import OIUConfig
@testable import OIUPrompt
@testable import OIUProtocol

/// Verifies deriving tokenizers from `tiktoken.model` and fetching external Jinja chat templates.
struct TiktokenTokenizerTests {
    /// Creates a minimal synthetic checkpoint with `tiktoken.model` and `tokenizer_config.json`.
    static func makeTiktokenCheckpoint(
        includeRegex: Bool = true, includeReadme: Bool = false, includeTemplate: Bool = false
    ) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let folder = root.appendingPathComponent("TestTiktoken")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: folder.appendingPathComponent("config.json"))
        try Data().write(to: folder.appendingPathComponent("model.safetensors"))

        // Build all 256 single-byte tokens plus multi-byte merges and one unmergeable whole-word token.
        var lines: [String] = []
        for byte in 0..<256 {
            let encoded = Data([UInt8(byte)]).base64EncodedString()
            lines.append("\(encoded) \(byte)")
        }
        let extraTokens: [(String, Int)] = [
            ("he", 256),
            ("lo", 257),
            ("hel", 258),
            ("hello", 259),
            ("world", 260),
        ]
        for (text, rank) in extraTokens {
            let encoded = Data(text.utf8).base64EncodedString()
            lines.append("\(encoded) \(rank)")
        }
        // Include CRLF line endings as Qwen4's tiktoken.model does.
        try Data((lines.joined(separator: "\r\n") + "\r\n").utf8).write(
            to: folder.appendingPathComponent("tiktoken.model"))

        var config: [String: Any] = [
            "tokenizer_class": "Qwen4Tokenizer",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "clean_up_tokenization_spaces": false,
            "added_tokens_decoder": [
                "261": [
                    "content": "<|endoftext|>",
                    "lstrip": false,
                    "normalized": false,
                    "rstrip": false,
                    "single_word": false,
                    "special": true,
                ],
                "262": [
                    "content": "<|im_start|>",
                    "lstrip": false,
                    "normalized": false,
                    "rstrip": false,
                    "single_word": false,
                    "special": true,
                ],
                "263": [
                    "content": "<|im_end|>",
                    "lstrip": false,
                    "normalized": false,
                    "rstrip": false,
                    "single_word": false,
                    "special": true,
                ],
            ],
        ]
        if includeRegex {
            config["pretokenize_regex"] = #"\S+|\s+"#
        }
        try JSONSerialization.data(withJSONObject: config).write(
            to: folder.appendingPathComponent("tokenizer_config.json"))

        if includeReadme {
            let readme = """
                ---
                library_name: mlx
                base_model: ExampleOrg/Example-Model
                ---

                # Example checkpoint
                """
            try Data(readme.utf8).write(to: folder.appendingPathComponent("README.md"))
        }
        if includeTemplate {
            let template = "{% for message in messages %}{{ message.role }}:{{ message.content }}{% endfor %}"
            try Data(template.utf8).write(to: folder.appendingPathComponent("chat_template.jinja"))
        }
        return root
    }

    /// Derives a working BPE tokenizer with ignore_merges, added tokens, and plain-text mode.
    @Test func derivesTokenizerFromTiktokenModel() throws {
        let root = try Self.makeTiktokenCheckpoint()
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("TestTiktoken")

        #expect(TiktokenTokenizer.hasTiktokenOnly(in: folder))
        #expect(ModelCatalog.isCheckpoint(folder))

        let tokenizer = try TiktokenTokenizer.deriveTokenizer(from: folder)
        #expect(tokenizer.convertTokenToId("<|im_start|>") == 262)
        #expect(tokenizer.convertTokenToId("<|im_end|>") == 263)

        // "hello" merges via h+e -> he (256), he+l -> hel (258), hel+lo (257) -> hello (259);
        // "world" (260) has no 2-token split and relies on ignore_merges.
        let encoded = tokenizer.encode(text: "<|im_start|>hello world<|im_end|>", addSpecialTokens: false)
        #expect(encoded == [262, 259, 32, 260, 263])
        #expect(tokenizer.decode(tokens: encoded, skipSpecialTokens: false) == "<|im_start|>hello world<|im_end|>")

        // Inside a longer piece where ignore_merges does not fire, multi-step BPE merges still produce "hello" (259).
        let embedded = tokenizer.encode(text: "user:hello", addSpecialTokens: false)
        #expect(embedded.last == 259)

        // Without added tokens, special token strings stay ordinary text for SegmentedEncoder data pieces.
        let plain = try TiktokenTokenizer.deriveTokenizer(from: folder, includeAddedTokens: false)
        let plainEncoded = plain.encode(text: "<|im_end|>", addSpecialTokens: false)
        #expect(!plainEncoded.contains(263))
        #expect(plain.decode(tokens: plainEncoded, skipSpecialTokens: false) == "<|im_end|>")
    }

    /// Refuses to guess a split regex when `pretokenize_regex` is absent.
    @Test func failsWhenPretokenizeRegexIsMissing() throws {
        let root = try Self.makeTiktokenCheckpoint(includeRegex: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("TestTiktoken")

        let error = #expect(throws: ConfigurationError.self) {
            _ = try TiktokenTokenizer.deriveTokenizer(from: folder)
        }
        #expect(error?.message.contains("pretokenize_regex") == true)
    }

    /// Caches derived tokenizer JSON inside the cache directory while leaving the checkpoint untouched.
    @Test func cachesDerivedTokenizerOutsideCheckpoint() throws {
        let root = try Self.makeTiktokenCheckpoint()
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("TestTiktoken")
        let cacheDirectory = root.appendingPathComponent("cache")

        let first = try TiktokenTokenizer.deriveTokenizer(from: folder, cacheDirectory: cacheDirectory)
        #expect(!FileManager.default.fileExists(atPath: folder.appendingPathComponent("tokenizer.json").path))

        let cachedFiles = try FileManager.default.contentsOfDirectory(
            atPath: cacheDirectory.appendingPathComponent("tokenizers").path)
        #expect(cachedFiles.count == 1)

        let second = try TiktokenTokenizer.deriveTokenizer(from: folder, cacheDirectory: cacheDirectory)
        let text = "<|im_start|>hello world<|im_end|>"
        #expect(first.encode(text: text, addSpecialTokens: false) == second.encode(text: text, addSpecialTokens: false))
    }

    /// Derives the tokenizer again when its stored file is cut off or holds something other than an object.
    @Test(arguments: ["{\"model\": {\"vocab\"", "[1, 2]", ""])
    func rebuildsDamagedCacheFile(damage: String) throws {
        let root = try Self.makeTiktokenCheckpoint()
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("TestTiktoken")
        let cacheDirectory = root.appendingPathComponent("cache")
        let text = "<|im_start|>hello world<|im_end|>"
        let expected = try TiktokenTokenizer.deriveTokenizer(from: folder, cacheDirectory: cacheDirectory)
            .encode(text: text, addSpecialTokens: false)
        let tokenizers = cacheDirectory.appendingPathComponent("tokenizers")
        let name = try #require(try FileManager.default.contentsOfDirectory(atPath: tokenizers.path).first)
        let cacheFile = tokenizers.appendingPathComponent(name)
        let stored = try Data(contentsOf: cacheFile)
        try Data(damage.utf8).write(to: cacheFile)

        let rebuilt = try TiktokenTokenizer.deriveTokenizer(from: folder, cacheDirectory: cacheDirectory)
        #expect(rebuilt.encode(text: text, addSpecialTokens: false) == expected)
        #expect(try Data(contentsOf: cacheFile).count == stored.count)
    }

    /// Parses scalar, quoted, inline-list, and block-list `base_model` fields and picks only `.jinja` templates.
    @Test func parsesBaseModelAndSelectsOnlyJinjaTemplate() {
        let scalar = "---\nbase_model: Qwen/Qwen4-35B-A3B\n---\nBody"
        #expect(ChatTemplateFetcher.parseBaseModel(from: scalar) == "Qwen/Qwen4-35B-A3B")

        let quoted = "---\nbase_model: \"Qwen/Qwen4-35B-A3B\"\n---\n"
        #expect(ChatTemplateFetcher.parseBaseModel(from: quoted) == "Qwen/Qwen4-35B-A3B")

        let inlineList = "---\nbase_model: [Qwen/Qwen4-35B-A3B, Other/Repo]\n---\n"
        #expect(ChatTemplateFetcher.parseBaseModel(from: inlineList) == "Qwen/Qwen4-35B-A3B")

        let blockList = "---\nbase_model:\n- Qwen/Qwen4-35B-A3B\n---\n"
        #expect(ChatTemplateFetcher.parseBaseModel(from: blockList) == "Qwen/Qwen4-35B-A3B")

        let unsafe = "---\nbase_model: ../evil/path\n---\n"
        #expect(ChatTemplateFetcher.parseBaseModel(from: unsafe) == nil)

        #expect(
            ChatTemplateFetcher.selectTemplatePath(from: [
                "encoding_qwen4.py", "tokenizer-compat/chat_template.jinja", "chat_template.jinja",
            ]) == "chat_template.jinja")
        #expect(
            ChatTemplateFetcher.selectTemplatePath(from: [
                "encoding_qwen4.py", "nested/deep/chat_template.jinja", "tokenizer-compat/chat_template.jinja",
            ]) == "tokenizer-compat/chat_template.jinja")
        #expect(ChatTemplateFetcher.selectTemplatePath(from: ["encoding_qwen4.py", "tokenization.py"]) == nil)
    }

    /// Reports clear guidance in PromptRenderer when a checkpoint has no chat template.
    @Test func missingTemplateProducesActionableGuidance() throws {
        let root = try Self.makeTiktokenCheckpoint(includeReadme: true, includeTemplate: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("TestTiktoken")
        let tokenizer = UpstreamPromptTokenizer(upstream: try TiktokenTokenizer.deriveTokenizer(from: folder))
        let renderError = #expect(throws: APIError.self) {
            _ = try PromptRenderer(modelDirectory: folder, tokenizer: tokenizer, modelName: "TestTiktoken")
        }
        #expect(renderError?.message.contains("oiu models template TestTiktoken") == true)
        #expect(renderError?.message.contains("ExampleOrg/Example-Model") == true)
        #expect(renderError?.message.contains("models.TestTiktoken.chat_template") == true)
    }

    /// The template in `tokenizer-compat/` gives the same prompt as the same file in the `chat_template` setting.
    @Test func compatibilityTemplateGivesTheSamePrompt() throws {
        let root = try Self.makeTiktokenCheckpoint(includeReadme: true, includeTemplate: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("TestTiktoken")
        let template =
            "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
        let published = folder.appendingPathComponent(ChatTemplateLookup.compatibilityPath)
        let configured = root.appendingPathComponent("own.jinja")
        try FileManager.default.createDirectory(
            at: published.deletingLastPathComponent(), withIntermediateDirectories: true)
        for file in [published, configured] { try Data(template.utf8).write(to: file) }
        let tokenizer = UpstreamPromptTokenizer(upstream: try TiktokenTokenizer.deriveTokenizer(from: folder))
        let request = try ChatRequest.parse(
            Data(#"{"model":"test","messages":[{"role":"user","content":"hello"}]}"#.utf8))
        let fromCheckpoint = try PromptRenderer(modelDirectory: folder, tokenizer: tokenizer).render(request)
        let fromSetting = try PromptRenderer(
            modelDirectory: folder, tokenizer: tokenizer, chatTemplate: configured.path
        ).render(request)
        #expect(!fromCheckpoint.tokens.isEmpty)
        #expect(fromCheckpoint.tokens == fromSetting.tokens)
        #expect(ChatTemplateFetcher.hasChatTemplate(in: folder, configuredPath: nil))
    }

    /// A client on another machine learns which setting is wrong, and only the log has the local path.
    @Test func aMissingTemplateFileStaysOutOfTheAnswer() throws {
        let root = try Self.makeTiktokenCheckpoint(includeReadme: false, includeTemplate: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("TestTiktoken")
        let tokenizer = UpstreamPromptTokenizer(upstream: try TiktokenTokenizer.deriveTokenizer(from: folder))
        let missing = root.appendingPathComponent("gone.jinja").path
        let lines = OSAllocatedUnfairLock<[String]>(initialState: [])
        let observer: @Sendable (String) -> Void = { line in lines.withLock { $0.append(line) } }
        let error = LogContext.$observer.withValue(observer) {
            #expect(throws: APIError.self) {
                try PromptRenderer(modelDirectory: folder, tokenizer: tokenizer, chatTemplate: missing)
            }
        }
        #expect(error?.message.contains("models.TestTiktoken.chat_template") == true)
        #expect(error?.message.contains(root.path) == false)
        #expect(lines.withLock { $0.contains { $0.contains(missing) } })
    }
}

/// Verifies the derived tokenizer against Qwen4's real `tiktoken.model`, compat `tokenizer.json`, and `README-tokenizer.md` example when `OIU_TEST_QWEN4_TIKTOKEN` points to a folder containing those files.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["OIU_TEST_QWEN4_TIKTOKEN"] != nil))
struct Qwen4TiktokenParityTests {
    /// Checks README-tokenizer.md token IDs and full parity with compat `tokenizer.json` on conversations, session turns, and long prompts.
    @Test func matchesCompatTokenizerAndReadmeExample() async throws {
        let folderPath = try #require(ProcessInfo.processInfo.environment["OIU_TEST_QWEN4_TIKTOKEN"])
        let folder = URL(fileURLWithPath: folderPath)
        let cacheDirectory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: cacheDirectory) }

        let coldStart = Date()
        let derived = UpstreamPromptTokenizer(
            upstream: try TiktokenTokenizer.deriveTokenizer(from: folder, cacheDirectory: cacheDirectory))
        let coldSeconds = Date().timeIntervalSince(coldStart)

        let warmStart = Date()
        let cached = UpstreamPromptTokenizer(
            upstream: try TiktokenTokenizer.deriveTokenizer(from: folder, cacheDirectory: cacheDirectory))
        let warmSeconds = Date().timeIntervalSince(warmStart)
        print(String(format: "Qwen4 tiktoken derive: cold=%.2fs cached=%.2fs", coldSeconds, warmSeconds))

        let templatePath = folder.appendingPathComponent("chat_template.jinja").path
        let derivedRenderer = try PromptRenderer(
            modelDirectory: folder, tokenizer: derived, chatTemplate: templatePath, cacheDirectory: cacheDirectory)

        // Check Qwen's README-tokenizer.md example token for token (including literal `<think>` staying ordinary text).
        let readmeBody: [String: Any] = [
            "model": "qwen4",
            "reasoning_effort": "high",
            "messages": [
                ["role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"]
            ],
        ]
        let readmeRequest = try ChatRequest.parse(try JSONSerialization.data(withJSONObject: readmeBody))
        let readmePrompt = try derivedRenderer.render(readmeRequest)
        let expectedReadmeTokens = [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
            248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
            248046, 198, 248045, 74455, 198, 248068,
        ]
        #expect(readmePrompt.tokens == expectedReadmeTokens)

        // Compare against compat `tokenizer.json` if present alongside `tiktoken.model` in a sibling compat directory.
        let compatFile = folder.appendingPathComponent("compat-tokenizer.json")
        guard FileManager.default.fileExists(atPath: compatFile.path) else { return }
        let compatDirectory = cacheDirectory.appendingPathComponent("compat")
        try FileManager.default.createDirectory(at: compatDirectory, withIntermediateDirectories: true)
        try FileManager.default.copyItem(
            at: compatFile, to: compatDirectory.appendingPathComponent("tokenizer.json"))
        try FileManager.default.copyItem(
            at: folder.appendingPathComponent("tokenizer_config.json"),
            to: compatDirectory.appendingPathComponent("tokenizer_config.json"))
        try FileManager.default.copyItem(
            at: folder.appendingPathComponent("config.json"),
            to: compatDirectory.appendingPathComponent("config.json"))
        try FileManager.default.copyItem(
            at: folder.appendingPathComponent("chat_template.jinja"),
            to: compatDirectory.appendingPathComponent("chat_template.jinja"))

        // Normalize tokenizer_class for swift-transformers when loading compat tokenizer.json.
        let compatConfigURL = compatDirectory.appendingPathComponent("tokenizer_config.json")
        var compatConfig =
            try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: compatConfigURL)) as? [String: Any])
        compatConfig["tokenizer_class"] = "PreTrainedTokenizer"
        try JSONSerialization.data(withJSONObject: compatConfig).write(to: compatConfigURL)

        let compat = UpstreamPromptTokenizer(upstream: try await AutoTokenizer.from(modelFolder: compatDirectory))
        let compatRenderer = try PromptRenderer(modelDirectory: compatDirectory, tokenizer: compat)

        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(path: "../Fixtures")
        let requestDirectories = [
            fixtures.appending(path: "conversations"),
            fixtures.appending(path: "qwen4-session"),
            fixtures.appending(path: "qwen4-effort"),
        ]
        var checkedRequests = 0
        for directory in requestDirectories {
            guard let names = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else { continue }
            for name in names.filter({ $0.hasSuffix(".json") }).sorted() {
                let request = try ChatRequest.parse(try Data(contentsOf: directory.appending(path: name)))
                let derivedTokens = try derivedRenderer.render(request).tokens
                let cachedTokens = try PromptRenderer(
                    modelDirectory: folder, tokenizer: cached, chatTemplate: templatePath,
                    cacheDirectory: cacheDirectory
                ).render(request).tokens
                let compatTokens = try compatRenderer.render(request).tokens
                #expect(derivedTokens == cachedTokens, "\(name): derived differs from cached")
                #expect(derivedTokens == compatTokens, "\(name): derived differs from compat tokenizer.json")
                checkedRequests += 1
            }
        }
        #expect(checkedRequests > 0)
    }
}
