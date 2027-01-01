import Foundation

/// The values of `model_type` in `config.json` that this build can load.
///
/// Discovery runs in programs without MLX, so this is a copy of what the model registries of mlx-swift-lm hold. `LoadableModelTypesTests` compares the two.
public enum LoadableModelTypes {
    /// The types that load as a chat model, with or without an image encoder.
    public static let chat: Set<String> = {
        var types: Set<String> = [
            "acereason", "afmoe", "apertus", "baichuan_m1", "bailing_moe", "bitnet", "cohere", "deepseek_v2",
            "deepseek_v3", "diffusion_gemma", "ernie4_5", "exaone4", "falcon_h1", "fastvlm", "gemma", "gemma2",
            "gemma3", "gemma3_text", "gemma3n", "gemma4", "gemma4_text", "gemma4_unified", "glm4", "glm4_moe",
            "glm4_moe_lite", "glm_ocr", "gpt_oss", "granite", "granite_docling", "granitemoehybrid", "helium",
            "hunyuan_v1_dense", "idefics3", "inkling2", "inkling2_loop", "internlm2", "jamba", "lfm2", "lfm2-vl",
            "lfm2_moe", "lfm2_vl", "lfm3", "lfm3_vl", "lille-130m", "llama", "llava_qwen2", "mamba2", "mellum",
            "mimo", "mimo_v2_flash", "minicpm", "minimax", "mistral", "mistral3", "mixtral", "muse_glimmer",
            "nanbeige", "nanochat", "nemotron_h", "nemotron_h_puzzle", "nemotron_labs_diffusion", "olmo2", "olmo3",
            "olmoe", "openelm", "paligemma", "phi", "phi3", "phimoe", "pixtral", "prism_hadamard_qwen35", "qwen2",
            "qwen2_5_vl", "qwen2_vl", "qwen3", "qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_8", "qwen3_8_moe",
            "qwen3_8_text", "qwen3_moe", "qwen3_next", "qwen3_vl", "qwen3_vl_moe", "qwen4_exp", "qwen4_moe",
            "qwen4_moe_text", "ricursive", "smollm3", "smolvlm", "starcoder2",
        ]
        // Mistral 5 comes from one of oiu's optional patches.
        #if !OIU_REQUIRED_PATCHES_ONLY
            types.formUnion(["mistral_large5", "nemochonk"])
        #endif
        return types
    }()

    /// The types that load as an embedding model.
    public static let embedding: Set<String> = [
        "bert", "distilbert", "embedding_gemma2", "embedding_gemma2_text", "gemma3", "gemma3_text", "gemma3n",
        "lfm2", "modernbert", "nomic_bert", "qwen3", "roberta", "xlm-roberta",
    ]

    /// Why this build cannot load the checkpoint in `folder`, in a few words, or nil when it can or when `config.json` is not there yet.
    static func unsupportedReason(for folder: URL) -> String? {
        guard let data = try? Data(contentsOf: folder.appendingPathComponent("config.json")) else {
            // Image generators describe their parts in this file instead.
            let pipeline = folder.appendingPathComponent("model_index.json")
            return FileManager.default.fileExists(atPath: pipeline.path) ? "unsupported model type" : nil
        }
        guard let values = try? JSONSerialization.jsonObject(with: data, options: .json5Allowed) as? [String: Any]
        else { return "unreadable config.json" }
        guard let type = values["model_type"] as? String else { return "no model_type in config.json" }
        let loadable = ModelCatalog.isEmbeddingCheckpoint(folder) ? embedding : chat
        return loadable.contains(type) ? nil : "unsupported model type \(type)"
    }
}
