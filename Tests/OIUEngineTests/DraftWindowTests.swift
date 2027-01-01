// The draft model comes from a speed patch.
#if !OIU_REQUIRED_PATCHES_ONLY
    import Foundation
    import MLX
    import MLXLLM
    import MLXLMCommon
    import MLXVLM
    import Testing

    @testable import OIUEngine
    @testable import OIUPrompt

    /// The draft model of a tiny Muse Glimmer with random weights, whose layers keep only a window, in the prefill, the turn cache and the disk cache.
    @Suite(.serialized)
    struct DraftWindowTests {
        private static let targetConfiguration = """
            {
              "model_type": "muse_glimmer", "image_token_id": 7, "video_token_id": 8,
              "out_hidden_size": 64, "projector_hidden_size": 32,
              "text_config": {
                "hidden_size": 32, "num_hidden_layers": 5, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 8, "intermediate_size": 64, "sliding_window": 8, "vocab_size": 64,
                "rope_parameters": { "rope_theta": 500000.0 }
              },
              "vision_config": {
                "hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2, "num_hidden_layers": 2,
                "patch_size": 14, "patch_temporal": 2, "merge_size": 2, "pos_emb_height": 32, "pos_emb_width": 32
              }
            }
            """
        private static let draftConfiguration = """
            {
              "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 32,
              "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
              "head_dim": 8, "rms_norm_eps": 1e-05,
              "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
              "vocab_size": 64, "hidden_act": "silu", "num_target_layers": 5,
              "dflash_config": {
                "block_size": 5, "mask_token_id": 63, "target_layer_ids": [1, 3], "conv_kernel_size": 2,
                "conv_group_size": 8, "selector_rank": 4, "selector_top_k": 4
              },
              "sliding_window": 7, "layer_types": ["sliding_attention", "sliding_attention"]
            }
            """
        /// The rows that a draft layer reads, one less than its sliding window.
        private static let window = 6
        /// One point below the window, one that the live cache no longer holds at the end, and one near the end.
        private static let points = [4, 100, 700]
        private static let tokens = (0..<720).map { 10 + ($0 * 7 + $0 / 50) % 50 }

        /// The target and its draft model, with the same weights in every test.
        private static func models() throws -> (target: MuseGlimmer, draft: DFlash2DraftModel) {
            try withRandomState(MLXRandom.RandomState(seed: 4)) {
                let target = MuseGlimmer(
                    try JSONDecoder().decode(MuseGlimmerConfiguration.self, from: Data(targetConfiguration.utf8)))
                let draft = try DFlash2DraftModel(modelType: "qwen3", configuration: Data(draftConfiguration.utf8))
                eval(target, draft)
                return (target, draft)
            }
        }

        /// Reads the test prompt up to the last of `points`, from `entry` after its first `reused` tokens, or from the start.
        private static func read(
            _ models: (target: MuseGlimmer, draft: DFlash2DraftModel), points: [Int],
            from entry: PromptCache.Entry? = nil, reused: Int = 0
        ) throws -> PromptCache.Entry {
            let entry = try entry ?? PromptCache.Entry(layers: models.target.newCache(parameters: nil))
            if reused == 0 { entry.drafter = .init(layers: models.draft.makeState(parameters: nil).cache) }
            let position = try Engine.readToSnapshots(
                RenderedPrompt(tokens: tokens, primedReasoning: false, snapshotPoints: points),
                from: .init(entry: entry, reused: reused, decision: reused == 0 ? .miss : .branch),
                model: models.target, stepSize: 64, snapshotInterval: 0, drafter: models.draft)
            #expect(position == points.last)
            return entry
        }

        /// Checks that both drafters end at `length` and hold the same newest rows in the same order.
        private static func expectSameWindow(
            _ drafter: PromptCache.Drafter?, _ expected: PromptCache.Drafter?, at length: Int
        ) throws {
            let drafter = try #require(drafter)
            let expected = try #require(expected)
            #expect(drafter.layers.count == 2)
            for (layer, other) in zip(drafter.layers, expected.layers) {
                #expect(layer is DFlash2ContextCache)
                #expect(layer.offset == length - 1)
                #expect(other.offset == length - 1)
                let rows = min(window, length - 1)
                #expect(layer.state.count == 2)
                for (array, reference) in zip(layer.state, other.state) {
                    #expect(array.dim(2) >= rows)
                    #expect(
                        allClose(
                            array[.ellipsis, (-rows)..., 0...], reference[.ellipsis, (-rows)..., 0...], rtol: 1e-2,
                            atol: 1e-2
                        ).item(Bool.self), "length \(length)")
                }
            }
            let boundary = try #require(drafter.boundaries[length])
            let reference = try #require(expected.boundaries[length])
            #expect(allClose(boundary, reference, rtol: 1e-2, atol: 1e-2).item(Bool.self))
        }

        /// The prefill keeps a window at each point, and a conversation that goes back to one reads on like a new one.
        @Test func goesBackToEachPointOfAPrompt() throws {
            let models = try Self.models()
            let entry = try Self.read(models, points: Self.points)
            #expect(entry.drafter?.windows.keys.sorted() == Self.points)
            // Without its copy, the live window cannot go back to the middle point.
            let withoutCopies = PromptCache.Drafter(layers: try #require(entry.drafter).layers.map { $0.copy() })
            withoutCopies.boundaries = try #require(entry.drafter).boundaries
            #expect(withoutCopies.branch(at: 100) == nil)

            for point in Self.points {
                let fresh = try Self.read(models, points: [point])
                try Self.expectSameWindow(entry.branch(at: point).drafter, fresh.drafter, at: point)
            }
            for point in Self.points.dropLast() {
                let continued = try Self.read(
                    models, points: Self.points, from: entry.branch(at: point), reused: point)
                try Self.expectSameWindow(continued.drafter, entry.drafter, at: 700)
            }
        }

        /// A conversation read from the SSD has the window of its point, also when it is shorter than the window.
        @Test func readsEachPointFromTheSSD() throws {
            let models = try Self.models()
            let entry = try Self.read(models, points: Self.points)
            let directory = try DiskCacheTests.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            /// Opens the same cache directory again.
            func open() throws -> DiskCache {
                try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30, blockSize: 64)
            }
            try open().write(entry)
            let disk = try open()
            let name = try #require(disk.records.keys.first)
            for point in Self.points {
                let loaded = try disk.load(
                    name, length: point, fresh: try models.target.newCache(parameters: nil),
                    freshDrafter: models.draft.makeState(parameters: nil).cache, snapshotLayers: entry.snapshotLayers)
                try Self.expectSameWindow(loaded.drafter, entry.branch(at: point).drafter, at: point)
                guard point < 700 else { continue }
                let continued = try Self.read(models, points: Self.points, from: loaded, reused: point)
                try Self.expectSameWindow(continued.drafter, entry.drafter, at: 700)
            }
        }

        /// The memory estimate counts one window per snapshot, also after an entry without a drafter.
        @Test func countsTheWindowWithEachSnapshot() throws {
            let models = try Self.models()
            let entry = try Self.read(models, points: Self.points)
            // Keys and values of two layers, with two heads of 8 numbers per row.
            let windowBytes = 2 * 2 * Self.window * 2 * 8 * MemoryLayout<Float>.size
            #expect(entry.drafter?.windowBytes == windowBytes)
            let snapshotBytes = try #require(entry.snapshots.last).bytes
            #expect(snapshotBytes > 0)

            let cache = PromptCache(budget: 1 << 30)
            entry.lastUse = 1
            cache.store(entry)
            #expect(cache.recurrentSnapshotBytes == snapshotBytes + windowBytes)
            #expect(cache.drafterBytesPerToken == 0)
            let plain = entry.branch(at: 700)
            plain.drafter = nil
            plain.lastUse = 2
            cache.store(plain)
            #expect(cache.recurrentSnapshotBytes == snapshotBytes + windowBytes)

            // The budget for optional snapshots pays for the window too.
            entry.keepSnapshots(mandatory: [], maxOptionalBytes: snapshotBytes + windowBytes)
            #expect(entry.snapshots.map(\.length) == [700])
            #expect(entry.drafter?.windows.keys.sorted() == [700])
            entry.keepSnapshots(mandatory: [], maxOptionalBytes: snapshotBytes + windowBytes - 1)
            #expect(entry.snapshots.isEmpty)
        }
    }
#endif
