// The model and the states inside a step come from speed patches.
#if !OIU_REQUIRED_PATCHES_ONLY
    import Foundation
    import MLX
    import MLXLLM
    import MLXLMCommon
    import MLXNN
    import Testing

    @testable import OIUEngine
    @testable import OIUPrompt

    /// Stops in the middle of a part, as a cancelled request does.
    private final class InterruptedModel: Module, LanguageModel, StatePointModel {
        let model: NemoChonkModel
        let readTokens: Int

        init(_ model: NemoChonkModel, after readTokens: Int) {
            self.model = model
            self.readTokens = readTokens
        }

        /// Reads the first tokens, and then ends as a cancelled task does.
        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            eval(model(input.text.tokens[..<readTokens].reshaped(1, -1), cache: cache))
            throw CancellationError()
        }

        /// Passes a step on to the model.
        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { model(inputs, cache: cache) }

        /// The caches of the model.
        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            try model.newCache(parameters: parameters)
        }
    }

    /// Reads prompts of a tiny Mistral 5 with random weights, whose recurrent layers keep their state in the middle of a pass.
    @Suite(.serialized)
    struct SnapshotsInsidePartTests {
        private static let configuration = """
            {
              "model_type": "nemochonk", "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
              "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 32,
              "rms_norm_eps": 1e-05, "hybrid_layer_pattern": "M-*EME", "squared_relu_tanh_clamp_scale": 16.0,
              "gdp": {
                "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32, "v_head_dim": 32, "conv_kernel_size": 4,
                "num_householder": 3
              },
              "dsa": { "topk": 4, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-06 },
              "moe": {
                "num_experts": 8, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 64,
                "expert_latent_dim": 32, "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"
              },
              "residual": { "wide_residual": { "num_residuals": 3 } }
            }
            """
        /// GPUs with tensor units multiply float32 matrices less precisely, so a pass that is split elsewhere rounds differently.
        private static let tolerance = TensorUnits.isAvailable ? 2e-2 : 1e-3
        private static let tokens = (0..<120).map { ($0 * 37 + $0 / 9) % 251 }

        /// The model, with the same weights in every test.
        private static func model() throws -> NemoChonkModel {
            try withRandomState(MLXRandom.RandomState(seed: 6)) {
                let model = NemoChonkModel(
                    try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(configuration.utf8)))
                eval(model)
                return model
            }
        }

        /// Reads the test prompt up to the last of `points`, and returns the entry and the number of parts.
        private static func read(
            _ model: NemoChonkModel, points: [Int], interval: Int = 0, from entry: PromptCache.Entry? = nil,
            reused: Int = 0
        ) throws -> (entry: PromptCache.Entry, parts: Int) {
            let entry = try entry ?? PromptCache.Entry(layers: model.newCache(parameters: nil))
            var parts = 0
            let position = try Engine.readToSnapshots(
                RenderedPrompt(tokens: tokens, primedReasoning: false, snapshotPoints: points),
                from: .init(entry: entry, reused: reused, decision: reused == 0 ? .miss : .branch),
                model: model, stepSize: 32, snapshotInterval: interval, betweenParts: { parts += 1 })
            #expect(position == points.last)
            return (entry, parts)
        }

        /// Checks that `entry` goes on after `length` tokens as a prompt that ends there.
        private static func expectSameNextToken(
            _ model: NemoChonkModel, _ entry: PromptCache.Entry, at length: Int
        ) throws {
            let fresh = try read(model, points: [length]).entry
            let next = MLXArray([tokens[length]]).reshaped(1, 1)
            let logits = model(next, cache: entry.layers)
            let expected = model(next, cache: fresh.layers)
            #expect(allClose(logits, expected, rtol: tolerance, atol: tolerance).item(Bool.self), "length \(length)")
        }

        /// One part takes all snapshots, and the conversation continues from each of them as from a prompt that ends there.
        @Test func onePartTakesAllSnapshots() throws {
            let model = try Self.model()
            // 32 and 64 are also the ends of a prefill step.
            let points = [5, 32, 40, 64, 110]
            let (entry, parts) = try Self.read(model, points: points)
            #expect(parts == 1)
            #expect(entry.snapshots.map(\.length) == points)
            #expect(entry.snapshots.allSatisfy { $0.bytes > 0 })
            for point in points { try Self.expectSameNextToken(model, entry.branch(at: point), at: point) }
            // The next turn starts at a snapshot from inside the part.
            let next = try Self.read(model, points: points, from: entry.branch(at: 32), reused: 32)
            #expect(next.parts == 1)
            #expect(next.entry.snapshots.map(\.length) == points)
            for point in points { try Self.expectSameNextToken(model, next.entry.branch(at: point), at: point) }
        }

        /// A cancelled request keeps the snapshots that it passed, and the next one continues from the last of them.
        @Test func anInterruptedPartKeepsItsSnapshots() throws {
            let model = try Self.model()
            let entry = PromptCache.Entry(layers: try model.newCache(parameters: nil))
            #expect(throws: CancellationError.self) {
                try Engine.readToSnapshots(
                    RenderedPrompt(tokens: Self.tokens, primedReasoning: false, snapshotPoints: [5, 40, 80, 110]),
                    from: .init(entry: entry, reused: 0, decision: .miss), model: InterruptedModel(model, after: 60),
                    stepSize: 32, snapshotInterval: 0)
            }
            #expect(entry.snapshots.map(\.length) == [5, 40])
            #expect(entry.tokens == Array(Self.tokens[..<40]))
            entry.restore(to: 40)
            try Self.expectSameNextToken(model, entry, at: 40)
        }

        /// The points every `snapshotInterval` tokens still end a part, also when a message ends there, because a request frees memory only between parts.
        @Test func intervalsEndParts() throws {
            let (entry, parts) = try Self.read(try Self.model(), points: [5, 70, 110], interval: 50)
            #expect(parts == 3)
            #expect(entry.snapshots.map(\.length) == [5, 50, 70, 100, 110])
            #expect(try Self.read(try Self.model(), points: [50, 110], interval: 50).parts == 3)
        }

        /// A prompt with an image ends a part at each point.
        @Test func imagesKeepSeparateParts() throws {
            let model = try Self.model()
            let entry = PromptCache.Entry(layers: try model.newCache(parameters: nil))
            let text = RenderedPrompt(tokens: Self.tokens, primedReasoning: false, snapshotPoints: [5])
            let image = RenderedPrompt(
                tokens: Self.tokens, imageRanges: [10..<20], primedReasoning: false, snapshotPoints: [5])
            #expect(Engine.canKeepStatesInsidePart(text, entry: entry, model: model))
            #expect(!Engine.canKeepStatesInsidePart(image, entry: entry, model: model))
        }
    }
#endif
