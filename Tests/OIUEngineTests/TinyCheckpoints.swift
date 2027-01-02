import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// Generates tiny random-weight checkpoints on disk (each a few MB) for local engine, cache,
/// SSD round-trip, and MTP tests without needing a multi-gigabyte downloaded model.
enum TinyCheckpoints {
    /// Writes a self-contained offline `tiktoken.model`, `tokenizer_config.json`, and
    /// `chat_template.jinja` into `folder` with vocabulary size `<= 512`.
    private static func writeOfflineTokenizer(
        in folder: URL, tokenizerClass: String, includeQwen4Specials: Bool = false, includeVision: Bool = false
    ) throws {
        var lines: [String] = []
        for byte in 0..<256 {
            lines.append("\(Data([UInt8(byte)]).base64EncodedString()) \(byte)")
        }
        let words = [
            "the", "and", "for", "with", "this", "that", "from", "file", "code", "list",
            "user", "system", "assistant", "tool", "hello", "world", "main", "README",
            "bash", "commands", "project", "files", "read", "change", "small", "step",
            "keep", "every", "before", "you", "are", "coding", "agent", "working",
        ]
        for (offset, word) in words.enumerated() {
            lines.append("\(Data(word.utf8).base64EncodedString()) \(256 + offset)")
        }
        // Fill remaining non-special vocabulary slots up to 506 so random-weight tiny checkpoints
        // always decode every sampled non-special token ID into valid UTF-8 text.
        let baseSpecial = 506
        for rank in (256 + words.count)..<baseSpecial {
            let filler = "w\(rank)"
            lines.append("\(Data(filler.utf8).base64EncodedString()) \(rank)")
        }
        try Data((lines.joined(separator: "\r\n") + "\r\n").utf8).write(
            to: folder.appendingPathComponent("tiktoken.model"))

        var addedDecoder: [String: Any] = [
            "\(baseSpecial)": [
                "content": "<|endoftext|>", "lstrip": false, "normalized": false, "rstrip": false,
                "single_word": false, "special": true,
            ],
            "\(baseSpecial + 1)": [
                "content": "<|im_start|>", "lstrip": false, "normalized": false, "rstrip": false,
                "single_word": false, "special": true,
            ],
            "\(baseSpecial + 2)": [
                "content": "<|im_end|>", "lstrip": false, "normalized": false, "rstrip": false,
                "single_word": false, "special": true,
            ],
            "\(baseSpecial + 3)": [
                "content": "<think>", "lstrip": false, "normalized": false, "rstrip": false,
                "single_word": false, "special": true,
            ],
            "\(baseSpecial + 4)": [
                "content": "</think>", "lstrip": false, "normalized": false, "rstrip": false,
                "single_word": false, "special": true,
            ],
        ]
        if includeQwen4Specials {
            addedDecoder["\(baseSpecial + 5)"] = [
                "content": "<|tool_call|>", "lstrip": false, "normalized": false, "rstrip": false,
                "single_word": false, "special": true,
            ]
        }
        if includeVision {
            for (offset, content) in visionTokens.enumerated() {
                addedDecoder["\(firstVisionToken + offset)"] = [
                    "content": content, "lstrip": false, "normalized": false, "rstrip": false,
                    "single_word": false, "special": true,
                ]
            }
        }
        let tokenizerConfig: [String: Any] = [
            "tokenizer_class": tokenizerClass,
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "clean_up_tokenization_spaces": false,
            "pretokenize_regex": #"\S+|\s+"#,
            "added_tokens_decoder": addedDecoder,
        ]
        try JSONSerialization.data(withJSONObject: tokenizerConfig, options: [.prettyPrinted, .sortedKeys])
            .write(to: folder.appendingPathComponent("tokenizer_config.json"))

        // Only the vision checkpoint writes image placeholders, so the text checkpoints keep the plain template.
        let content =
            includeVision
            ? "{%- if message.content is string -%}{{ message.content }}{%- else -%}{%- for part in message.content or [] -%}"
                + "{%- if part.type == 'image' -%}<|vision_start|><|image_pad|><|vision_end|>{%- else -%}{{ part.text }}{%- endif -%}"
                + "{%- endfor -%}{%- endif -%}"
            : "{{ message.content or '' }}"
        let template = """
            {%- if tools -%}
            <|im_start|>system
            {%- if messages and messages[0].role == 'system' %}
            {{ messages[0].content }}
            {%- endif %}
            Tools: {{ tools | tojson }}<|im_end|>
            {%- endif -%}
            {%- for message in messages -%}
            {%- if not (loop.first and message.role == 'system' and tools) -%}
            <|im_start|>{{ message.role }}
            \(content)
            {%- if message.tool_calls -%}
            {%- for tc in message.tool_calls -%}
            <tool_call>{{ tc.function.name }}:{{ tc.function.arguments | tojson }}</tool_call>
            {%- endfor -%}
            {%- endif -%}<|im_end|>
            {%- endif -%}
            {%- endfor -%}
            {%- if add_generation_prompt -%}
            <|im_start|>assistant
            {%- if enable_thinking is defined and not enable_thinking %}<think>
            </think>
            {%- endif -%}
            {%- endif -%}
            """
        try Data(template.utf8).write(to: folder.appendingPathComponent("chat_template.jinja"))
        try Data(#"{"temperature": 0.7, "top_p": 0.95}"#.utf8).write(
            to: folder.appendingPathComponent("generation_config.json"))
    }

    /// Saves a `Module`'s flattened parameters in float16 (keeping integer/bool buffers in their native dtype).
    private static func saveParameters(_ module: Module, to file: URL, extra: [String: MLXArray] = [:]) throws {
        var arrays: [String: MLXArray] = [:]
        for (key, value) in module.parameters().flattened() {
            if value.dtype.isFloatingPoint {
                arrays[key] = value.asType(.bfloat16)
            } else {
                arrays[key] = value
            }
        }
        for (key, value) in extra {
            arrays[key] = value
        }
        eval(Array(arrays.values))
        try MLX.save(arrays: arrays, metadata: ["format": "mlx"], url: file)
    }

    /// Creates a tiny Qwen3.5 text checkpoint (3 Gated DeltaNet + 1 full attention + MTP head in `optiq/mtp.safetensors`).
    static func writeTinyQwen35(into root: URL) throws -> URL {
        MLXRandom.seed(35)
        let folder = root.appendingPathComponent("tiny-qwen35")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let configJSON = """
            {
              "model_type": "qwen3_5_text",
              "hidden_size": 64,
              "num_hidden_layers": 4,
              "intermediate_size": 128,
              "num_attention_heads": 4,
              "num_key_value_heads": 2,
              "head_dim": 32,
              "linear_num_key_heads": 2,
              "linear_num_value_heads": 4,
              "linear_key_head_dim": 16,
              "linear_value_head_dim": 16,
              "linear_conv_kernel_dim": 4,
              "rms_norm_eps": 1e-6,
              "vocab_size": 512,
              "max_position_embeddings": 2048,
              "full_attention_interval": 4,
              "tie_word_embeddings": true,
              "mtp_num_hidden_layers": 1,
              "rope_parameters": {
                "type": "default",
                "mrope_section": [2, 2, 0],
                "rope_theta": 100000.0,
                "partial_rotary_factor": 0.25
              }
            }
            """
        let configData = Data(configJSON.utf8)
        try configData.write(to: folder.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(MLXLLM.Qwen35TextConfiguration.self, from: configData)
        let model = MLXLLM.Qwen35TextModel(config)
        let drafter = MLXLLM.Qwen35MTPDraftModel(config, preconvertedNorms: true)

        try saveParameters(model, to: folder.appendingPathComponent("model.safetensors"))
        let optiqDir = folder.appendingPathComponent("optiq")
        try FileManager.default.createDirectory(at: optiqDir, withIntermediateDirectories: true)
        try saveParameters(drafter, to: optiqDir.appendingPathComponent("mtp.safetensors"))
        try writeOfflineTokenizer(in: folder, tokenizerClass: "Qwen2Tokenizer")
        return folder
    }

    /// The image tokens of the vision checkpoint, in the order of their token IDs.
    private static let visionTokens = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    /// The ID of the first image token, right after the special tokens that every tiny checkpoint has.
    private static let firstVisionToken = 511

    /// Creates a tiny Qwen3.5 checkpoint with a one-layer vision tower and an MTP head, so the image
    /// tests run on the `MLXVLM` classes that the published Qwen3.5 checkpoints use.
    static func writeTinyQwen35Vision(into root: URL) throws -> URL {
        MLXRandom.seed(36)
        let folder = root.appendingPathComponent("tiny-qwen35-vision")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let configJSON = """
            {
              "model_type": "qwen3_5",
              "vision_start_token_id": \(firstVisionToken),
              "vision_end_token_id": \(firstVisionToken + 1),
              "image_token_id": \(firstVisionToken + 2),
              "video_token_id": \(firstVisionToken + 3),
              "tie_word_embeddings": true,
              "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "rms_norm_eps": 1e-6,
                "vocab_size": \(firstVisionToken + visionTokens.count),
                "max_position_embeddings": 2048,
                "full_attention_interval": 4,
                "tie_word_embeddings": true,
                "mtp_num_hidden_layers": 1,
                "rope_parameters": {
                  "type": "default",
                  "mrope_section": [2, 1, 1],
                  "rope_theta": 100000.0,
                  "partial_rotary_factor": 0.25
                }
              },
              "vision_config": {
                "model_type": "qwen3_5",
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "out_hidden_size": 64,
                "num_heads": 2,
                "in_channels": 3,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": []
              }
            }
            """
        let configData = Data(configJSON.utf8)
        try configData.write(to: folder.appendingPathComponent("config.json"))
        let processorJSON = """
            {
              "processor_class": "Qwen3VLProcessor",
              "image_processor_type": "Qwen2VLImageProcessorFast",
              "size": {"shortest_edge": 1024, "longest_edge": 65536},
              "patch_size": 16,
              "temporal_patch_size": 2,
              "merge_size": 2,
              "image_mean": [0.5, 0.5, 0.5],
              "image_std": [0.5, 0.5, 0.5]
            }
            """
        try Data(processorJSON.utf8).write(to: folder.appendingPathComponent("preprocessor_config.json"))
        let config = try JSONDecoder().decode(MLXVLM.Qwen35Configuration.self, from: configData)
        let model = MLXVLM.Qwen35(config)
        let drafter = MLXVLM.Qwen35VLMNextNDraftModel(config)

        try saveParameters(model, to: folder.appendingPathComponent("model.safetensors"))
        let optiqDir = folder.appendingPathComponent("optiq")
        try FileManager.default.createDirectory(at: optiqDir, withIntermediateDirectories: true)
        try saveParameters(drafter, to: optiqDir.appendingPathComponent("mtp.safetensors"))
        try writeOfflineTokenizer(in: folder, tokenizerClass: "Qwen2Tokenizer", includeVision: true)
        return folder
    }

    /// Creates a tiny Qwen4 text checkpoint (CacheList + indexer + sharded PLE n-gram tables + embedded MTP head).
    static func writeTinyQwen4(into root: URL) throws -> URL {
        MLXRandom.seed(40)
        let folder = root.appendingPathComponent("tiny-qwen4")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let configJSON = """
            {
              "model_type": "qwen4_exp",
              "text_config": {
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 512,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 2048,
                "full_attention_interval": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "hc_count": 4,
                "hc_lowrank": 16,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 101,
                "ple_embed_dim": 64,
                "ple_layer_ids": [1, 2],
                "split_ngram_parts": 2,
                "mtp_num_hidden_layers": 1,
                "eos_token_id": [292],
                "rope_parameters": {
                  "rope_theta": 10000000,
                  "partial_rotary_factor": 0.25
                }
              }
            }
            """
        let configData = Data(configJSON.utf8)
        try configData.write(to: folder.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(MLXLLM.Qwen4ExpConfiguration.self, from: configData)
        let model = MLXLLM.Qwen4ExpModel(config)
        let drafter = MLXLLM.Qwen4ExpMTPDraftModel(config, normsConverted: true)

        var weights: [String: MLXArray] = [:]
        for (rawKey, value) in model.parameters().flattened() {
            // Qwen4ExpModel with split_ngram_parts expects sharded tables on disk under `.ngram_embedding.shards.<i>.`.
            let key = rawKey.replacingOccurrences(
                of: #"\.ngram_embedding\.(\d+)\."#, with: ".ngram_embedding.shards.$1.", options: .regularExpression)
            weights[key] = value.dtype.isFloatingPoint ? value.asType(.bfloat16) : value
        }
        for (key, value) in drafter.parameters().flattened() {
            let mtpKey = key.hasPrefix("mtp.") ? key : "mtp.\(key)"
            weights[mtpKey] = value.dtype.isFloatingPoint ? value.asType(.bfloat16) : value
        }
        eval(Array(weights.values))
        try MLX.save(
            arrays: weights, metadata: ["format": "mlx"], url: folder.appendingPathComponent("model.safetensors"))
        try writeOfflineTokenizer(in: folder, tokenizerClass: "Qwen4Tokenizer", includeQwen4Specials: true)
        return folder
    }

    /// Creates a tiny Mistral 5 checkpoint (recurrent layers, sparse attention, experts and an MTP head).
    ///
    /// The attention has the shape of Mistral 5 Nano, because its kernels take only that shape. It picks 32 tokens, so most prompts of the tests are long enough for the sparse path.
    static func writeTinyMistral5(into root: URL) async throws -> URL {
        MLXRandom.seed(51)
        let folder = root.appendingPathComponent("tiny-mistral5")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let configJSON = """
            {
              "model_type": "mistral_large5",
              "image_token_index": 500,
              "image_break_token_id": 501,
              "image_end_token_id": 502,
              "spatial_merge_size": 2,
              "adapter_bias": false,
              "add_pre_mm_projector_layer_norm": true,
              "projector_gelu_tanh_approximate": true,
              "vision_config": {
                "model_type": "pixtral",
                "num_hidden_layers": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_attention_heads": 2,
                "patch_size": 14,
                "image_size": 112
              },
              "text_config": {
                "hidden_size": 64,
                "intermediate_size": 128,
                "vocab_size": 512,
                "num_hidden_layers": 4,
                "hybrid_layer_pattern": "M-*EME*E",
                "rms_norm_eps": 0.00001,
                "num_attention_heads": 16,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "v_head_dim": 256,
                "num_residual_streams": 3,
                "wide_residual_max_forget": 0.1,
                "activation_tanh_clamp_scale": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "linear_num_householder": 3,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
                "moe_intermediate_size": 64,
                "moe_latent_size": 32,
                "router_bias_space": "score",
                "routed_scaling_factor": 3.16,
                "scoring_func": "sigmoid",
                "norm_topk_prob": true,
                "index_topk": 32,
                "index_n_heads": 4,
                "index_head_dim": 128,
                "indexer_norm_eps": 0.000001,
                "mtp_config": {
                  "depth": 1,
                  "n_layers": 1,
                  "shortcut_moe": true,
                  "is_moe": true,
                  "nope": "nope",
                  "target_activation_layers": "-1",
                  "norm_strategy": "megatron",
                  "dsa": {"topk": 32, "head_dim": 128, "n_heads": 4, "norm_eps": 0.000001}
                }
              }
            }
            """
        let configData = Data(configJSON.utf8)
        try configData.write(to: folder.appendingPathComponent("config.json"))
        try Data(#"{"processor_class": "NemoChonkProcessor"}"#.utf8).write(
            to: folder.appendingPathComponent("processor_config.json"))
        // The model and its head are internal to MLXVLM, so the registries of the loader make them.
        let model = try await VLMTypeRegistry.shared.createModel(configuration: configData, modelType: "mistral_large5")
        let drafter = try await MTPDrafterTypeRegistry.visionLanguage.createModel(
            configuration: configData, modelType: "mistral_large5")
        var head: [String: MLXArray] = [:]
        for (key, value) in drafter.parameters().flattened() {
            head["language_model.\(key)"] = value.dtype.isFloatingPoint ? value.asType(.bfloat16) : value
        }
        try saveParameters(model, to: folder.appendingPathComponent("model.safetensors"), extra: head)
        try writeOfflineTokenizer(in: folder, tokenizerClass: "Qwen2Tokenizer")
        return folder
    }

    /// Creates a tiny Gemma3 text checkpoint mixing full attention (`KVCacheSimple`) and sliding-window (`RotatingKVCache`).
    static func writeTinyGemma3(into root: URL) throws -> URL {
        MLXRandom.seed(33)
        let folder = root.appendingPathComponent("tiny-gemma3")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let configJSON = """
            {
              "model_type": "gemma3_text",
              "hidden_size": 64,
              "num_hidden_layers": 4,
              "intermediate_size": 128,
              "num_attention_heads": 4,
              "num_key_value_heads": 2,
              "head_dim": 32,
              "rms_norm_eps": 1e-6,
              "vocab_size": 512,
              "rope_theta": 1000000.0,
              "rope_local_base_freq": 10000.0,
              "rope_traditional": false,
              "query_pre_attn_scalar": 32.0,
              "sliding_window": 16,
              "sliding_window_pattern": 2,
              "max_position_embeddings": 2048
            }
            """
        let configData = Data(configJSON.utf8)
        try configData.write(to: folder.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(MLXLLM.Gemma3TextConfiguration.self, from: configData)
        let model = MLXLLM.Gemma3TextModel(config)

        try saveParameters(model, to: folder.appendingPathComponent("model.safetensors"))
        try writeOfflineTokenizer(in: folder, tokenizerClass: "GemmaTokenizer")
        return folder
    }

    /// Generates every tiny checkpoint inside `root` and returns their folder URLs.
    static func writeAll(into root: URL) async throws -> [URL] {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return [
            try writeTinyQwen35(into: root), try writeTinyQwen35Vision(into: root),
            try writeTinyQwen4(into: root), try await writeTinyMistral5(into: root), try writeTinyGemma3(into: root),
        ]
    }
}

/// Optional export target triggered by `scripts/make-tiny-checkpoints.sh` and `make test-engine`.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["OIU_WRITE_TINY_CHECKPOINTS"] != nil), .serialized)
struct TinyCheckpointExportTests {
    /// Writes every tiny checkpoint into `OIU_WRITE_TINY_CHECKPOINTS`.
    @Test func writeTinyCheckpoints() async throws {
        let outputPath = try #require(ProcessInfo.processInfo.environment["OIU_WRITE_TINY_CHECKPOINTS"])
        let root = URL(fileURLWithPath: Configuration.expand(outputPath))
        for folder in try await TinyCheckpoints.writeAll(into: root) {
            #expect(ModelCatalog.isCheckpoint(folder))
        }
    }
}
