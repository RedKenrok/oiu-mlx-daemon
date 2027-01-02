import MLXEmbedders
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing

@testable import OIUConfig

/// Compares the list of model types for discovery with the registries of the loader, which only targets with MLX can read.
@Suite struct LoadableModelTypesTests {
    /// The types in `registry`. It has no public list, so this reads its stored dictionary.
    private func types<Model>(in registry: ModelTypeRegistry<Model>) throws -> Set<String> {
        let creators = try #require(Mirror(reflecting: registry).descendant("creators"))
        let names = Mirror(reflecting: creators).children.compactMap { pair in
            Mirror(reflecting: pair.value).children.first?.value as? String
        }
        return Set(names)
    }

    /// A type that is missing in the list hides a model, and one too many lists a model that cannot load.
    @Test func matchTheLoader() async throws {
        let chat = try types(in: LLMTypeRegistry.shared).union(types(in: VLMTypeRegistry.shared))
        let embedding = try types(in: EmbedderTypeRegistry.shared)
        #expect(chat.contains("qwen3_5") && embedding.contains("bert"), "The registries must be readable.")
        #expect(chat.symmetricDifference(LoadableModelTypes.chat).sorted() == [])
        #expect(embedding.symmetricDifference(LoadableModelTypes.embedding).sorted() == [])
    }
}
