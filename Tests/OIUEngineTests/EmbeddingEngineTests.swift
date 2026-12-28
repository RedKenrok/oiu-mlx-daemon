import Foundation
import MLX
import MLXEmbedders
import MLXNN
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUProtocol

/// Verifies `EmbeddingEngine` on a real synthetic tiny BERT checkpoint through `MLXEmbedders`:
/// batch-versus-single parity across unequal lengths, L2 normalization, `dimensions` truncation,
/// and `max_position_embeddings` HTTP 400 refusal.
struct EmbeddingEngineTests {
    /// Writes a tiny synthetic BERT embedding checkpoint with deterministic random weights and an offline tokenizer.
    private static func writeTinyBertCheckpoint(in root: URL, maxPositionEmbeddings: Int = 32) throws -> URL {
        let folder = root.appendingPathComponent("TinyBertEmbed")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)

        let configObject: [String: Any] = [
            "model_type": "bert",
            "architectures": ["BertModel"],
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "vocab_size": 300,
            "max_position_embeddings": maxPositionEmbeddings,
            "type_vocab_size": 2,
            "pad_token_id": 0,
            "layer_norm_eps": 1e-12,
        ]
        let configData = try JSONSerialization.data(
            withJSONObject: configObject, options: [.prettyPrinted, .sortedKeys])
        try configData.write(to: folder.appendingPathComponent("config.json"))

        let bertConfig = try JSONDecoder().decode(BertConfiguration.self, from: configData)
        MLXRandom.seed(42)
        let model = BertModel(bertConfig)
        var arrays: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            arrays[key] = value.asType(.float32)
        }
        eval(Array(arrays.values))
        try MLX.save(arrays: arrays, url: folder.appendingPathComponent("model.safetensors"))

        // Configure mean pooling and normalization as sentence-transformers checkpoints do.
        let poolingDir = folder.appendingPathComponent("1_Pooling")
        try FileManager.default.createDirectory(at: poolingDir, withIntermediateDirectories: true)
        let poolingConfig: [String: Any] = [
            "word_embedding_dimension": 32,
            "pooling_mode_cls_token": false,
            "pooling_mode_mean_tokens": true,
            "pooling_mode_max_tokens": false,
            "pooling_mode_mean_sqrt_len_tokens": false,
        ]
        try JSONSerialization.data(withJSONObject: poolingConfig).write(
            to: poolingDir.appendingPathComponent("config.json"))
        try Data(
            #"[{"idx":0,"type":"sentence_transformers.models.Transformer"},{"idx":1,"type":"sentence_transformers.models.Pooling"},{"idx":2,"type":"sentence_transformers.models.Normalize"}]"#
                .utf8
        )
        .write(to: folder.appendingPathComponent("modules.json"))

        // Minimal offline tiktoken tokenizer (vocab size <= 300) loaded by TransformersTokenizerLoader.
        var lines: [String] = []
        for byte in 0..<256 {
            lines.append("\(Data([UInt8(byte)]).base64EncodedString()) \(byte)")
        }
        try Data((lines.joined(separator: "\r\n") + "\r\n").utf8).write(
            to: folder.appendingPathComponent("tiktoken.model"))
        let tokenizerConfig: [String: Any] = [
            "tokenizer_class": "Qwen4Tokenizer",
            "eos_token": "<|endoftext|>",
            "pad_token": "<|endoftext|>",
            "clean_up_tokenization_spaces": false,
            "pretokenize_regex": #"\S+|\s+"#,
            "added_tokens_decoder": [
                "256": [
                    "content": "<|endoftext|>", "lstrip": false, "normalized": false, "rstrip": false,
                    "single_word": false, "special": true,
                ]
            ],
        ]
        try JSONSerialization.data(withJSONObject: tokenizerConfig).write(
            to: folder.appendingPathComponent("tokenizer_config.json"))
        return folder
    }

    /// A Qwen3 folder counts as an embedding checkpoint only when its tokenizer ends each input with a
    /// special token, because MLX conversions of Qwen3-Embedding look like chat checkpoints otherwise.
    @Test(arguments: [true, false])
    func qwen3DetectionFollowsTheTokenizer(appendsToken: Bool) throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-embed-detect-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data(#"{"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}"#.utf8).write(
            to: folder.appendingPathComponent("config.json"))
        let byteLevel = #"{"type": "ByteLevel"}"#
        let template =
            #"{"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A"}}, {"SpecialToken": {"id": "<|endoftext|>"}}]}"#
        let postProcessor =
            appendsToken ? #"{"type": "Sequence", "processors": [\#(byteLevel), \#(template)]}"# : byteLevel
        try Data(#"{"post_processor": \#(postProcessor)}"#.utf8).write(
            to: folder.appendingPathComponent("tokenizer.json"))
        #expect(ModelCatalog.isEmbeddingCheckpoint(folder) == appendsToken)
    }

    /// One long input must not make the short ones as expensive as itself, and every input runs once.
    @Test func groupsHoldInputsOfSimilarLength() {
        #expect(EmbeddingEngine.groups(lengths: [8000, 200, 210, 190], limit: 1024) == [[3, 1, 2], [0]])
        #expect(EmbeddingEngine.groups(lengths: [512, 512, 1], limit: 1024) == [[2, 0], [1]])
        #expect(EmbeddingEngine.groups(lengths: [3000, 2000], limit: 1024) == [[1], [0]])
        #expect(EmbeddingEngine.groups(lengths: [], limit: 1024).isEmpty)
        let lengths = (0..<500).map { ($0 * 37) % 300 + 1 }
        let groups = EmbeddingEngine.groups(lengths: lengths, limit: 1024)
        #expect(groups.flatMap { $0 }.sorted() == Array(lengths.indices))
        #expect(groups.allSatisfy { group in group.count * group.map { lengths[$0] }.max()! <= 1024 })
    }

    /// Verifies that a batched call across unequal-length inputs matches single calls, produces unit-norm
    /// vectors, supports `dimensions` truncation, and rejects inputs exceeding `max_position_embeddings`.
    @Test func batchParityNormalizationDimensionsAndLengthRefusal() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-embed-engine-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoint = try Self.writeTinyBertCheckpoint(in: root, maxPositionEmbeddings: 16)

        var configuration = Configuration()
        configuration.model = checkpoint.path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path

        #expect(ModelCatalog.isEmbeddingCheckpoint(checkpoint))
        let engine = try await EmbeddingEngine.load(configuration)

        let shortInput = EmbeddingsRequest(
            model: "TinyBertEmbed", inputs: [.tokens([10, 20, 30])], encodingFormat: .float, dimensions: nil)
        let longInput = EmbeddingsRequest(
            model: "TinyBertEmbed", inputs: [.tokens([10, 20, 30, 40, 50, 60, 70, 80])], encodingFormat: .float,
            dimensions: nil)
        let batched = EmbeddingsRequest(
            model: "TinyBertEmbed",
            inputs: [.tokens([10, 20, 30]), .tokens([10, 20, 30, 40, 50, 60, 70, 80])],
            encodingFormat: .float, dimensions: nil)

        let singleShort = try await engine.embed(shortInput)
        let singleLong = try await engine.embed(longInput)
        let batchResult = try await engine.embed(batched)

        #expect(batchResult.promptTokens == singleShort.promptTokens + singleLong.promptTokens)
        #expect(batchResult.vectors.count == 2)
        #expect(batchResult.vectors[0].count == 32)
        #expect(batchResult.vectors[1].count == 32)

        for index in 0..<32 {
            #expect(abs(batchResult.vectors[0][index] - singleShort.vectors[0][index]) < 1e-4)
            #expect(abs(batchResult.vectors[1][index] - singleLong.vectors[0][index]) < 1e-4)
        }

        // Unit L2 norm check.
        let norm0 = sqrt(batchResult.vectors[0].reduce(0) { $0 + $1 * $1 })
        let norm1 = sqrt(batchResult.vectors[1].reduce(0) { $0 + $1 * $1 })
        #expect(abs(norm0 - 1.0) < 1e-4)
        #expect(abs(norm1 - 1.0) < 1e-4)

        // Shorter dimensions truncation + re-normalization.
        let truncated = try await engine.embed(
            EmbeddingsRequest(
                model: "TinyBertEmbed", inputs: [.tokens([10, 20, 30])], encodingFormat: .float, dimensions: 12))
        #expect(truncated.vectors[0].count == 12)
        let truncatedNorm = sqrt(truncated.vectors[0].reduce(0) { $0 + $1 * $1 })
        #expect(abs(truncatedNorm - 1.0) < 1e-4)

        // Over-limit input (> max_position_embeddings = 16) gets HTTP 400.
        let tooLong = EmbeddingsRequest(
            model: "TinyBertEmbed", inputs: [.tokens(Array(1...20))], encodingFormat: .float, dimensions: nil)
        do {
            _ = try await engine.embed(tooLong)
            Issue.record("Expected HTTP 400 APIError for input longer than max_position_embeddings")
        } catch let error as APIError {
            #expect(error.status == 400)
        }
    }
}
