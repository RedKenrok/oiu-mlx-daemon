import CoreGraphics
import Foundation
import ImageIO
import MLX
import MLXLMCommon
import NIOConcurrencyHelpers
import Testing
import UniformTypeIdentifiers
import os

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// What the checkpoint that OIU_TEST_MODEL names supports, read from its files without loading weights.
///
/// The tests use this in their conditions, so a test that cannot run on a checkpoint shows up as
/// skipped. An early return inside the test would count as passed.
enum TestCheckpoint {
    /// The model folder, or nil when OIU_TEST_MODEL is not set.
    static let directory: URL? = ProcessInfo.processInfo.environment["OIU_TEST_MODEL"].map {
        URL(fileURLWithPath: Configuration.expand($0))
    }

    /// The contents of the checkpoint's `config.json`.
    static var configuration: [String: Any] {
        guard let directory,
            let data = try? Data(contentsOf: directory.appendingPathComponent("config.json"))
        else { return [:] }
        return (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
    }

    /// The architecture name, such as `qwen3_5`.
    static var modelType: String { configuration["model_type"] as? String ?? "" }

    /// Whether the checkpoint reads images.
    static var hasVision: Bool { configuration["vision_config"] is [String: Any] && family?.readsImages ?? true }

    /// The model family of the checkpoint.
    static var family: (any ModelFamily)? { directory.map(ModelFamilyRegistry.detect(in:)) }

    /// The folder of a separate draft model that OIU_TEST_DRAFT_MODEL names, or nil.
    static let draftModel = ProcessInfo.processInfo.environment["OIU_TEST_DRAFT_MODEL"]

    /// Whether the checkpoint declares or ships an MTP head, or the test names a draft model.
    static var hasMTPHead: Bool {
        if draftModel != nil { return true }
        let text = configuration["text_config"] as? [String: Any]
        let layers = (text?["mtp_num_hidden_layers"] ?? configuration["mtp_num_hidden_layers"]) as? NSNumber
        return (layers?.intValue ?? 0) > 0 || directory.map(ModelCatalog.hasMTPHead) ?? false
    }

    /// Whether `kv_bits = 8` has a layer to store in 8 bits. Qwen4 and Mistral 5 pair their keys and values with a
    /// second cache, and their kernels that read 8-bit rows are part of the speed patches.
    static var hasEightBitCache: Bool {
        #if OIU_REQUIRED_PATCHES_ONLY
            return !(family?.eightBitCacheNeedsSpeedPatches ?? false)
        #else
            return true
        #endif
    }

    /// Whether experts can leave memory, which needs the speed patches.
    static var hasStreamedExperts: Bool {
        #if OIU_REQUIRED_PATCHES_ONLY
            return false
        #else
            return directory.map { ModelFamilyRegistry.detect(in: $0).streamsExperts } ?? false
        #endif
    }

    /// Whether this is a small checkpoint from `make test-engine`, whose experts always fit.
    static var isTiny: Bool { directory?.lastPathComponent.hasPrefix("tiny-") ?? false }

    /// Whether the library knows how this model marks its reasoning. Gemma 3 does not reason.
    static var hasReasoning: Bool { !modelType.hasPrefix("gemma3") }
}

/// Checks that a prompt read through the prompt cache gives the same predictions
/// as the same prompt read from scratch, as docs/technical/correctness.md describes.
///
/// The test feeds a fixed answer after each prompt (teacher forcing) and compares
/// the log-probabilities at every answer position. Two fresh reads with different
/// chunk sizes give the noise level. The cached read passes when it stays within
/// twice that noise, and when its top token agrees wherever the reference's lead is
/// larger than the noise.
///
/// It needs a model, so it only runs when OIU_TEST_MODEL names a model directory:
/// `TEST_RUNNER_OIU_TEST_MODEL=~/Code/_models/Qwen3.5-0.8B-OptiQ-4bit make test`.
/// When OIU_TEST_REQUEST also names a request body that a daemon recorded with
/// `record_requests`, the same check runs on that real, longer conversation.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["OIU_TEST_MODEL"] != nil), .serialized)
struct PromptCacheCorrectnessTests {
    static let system =
        "You are a coding agent working in a Go project. "
        + String(repeating: "Read the files before you change them, and keep every change small. ", count: 30)
    /// Returns a sample tool definition for cache correctness tests.
    static var tool: [String: Any] {
        [
            "type": "function",
            "function": [
                "name": "bash", "description": "Run shell commands",
                "parameters": [
                    "type": "object", "properties": ["commands": ["type": "array", "items": ["type": "string"]]],
                    "required": ["commands"],
                ],
            ],
        ]
    }

    /// The template prints tool keys in input order. Keep the prompt stable across test processes.
    static func request(_ messages: [[String: Any]]) throws -> ChatRequest {
        let body: [String: Any] = ["model": "m", "messages": messages, "tools": [tool], "reasoning_effort": "none"]
        return try ChatRequest.parse(try JSONSerialization.data(withJSONObject: body, options: .sortedKeys))
    }

    /// Returns the opening conversation messages.
    static var question: [[String: Any]] {
        [["role": "system", "content": system], ["role": "user", "content": "List the files in this project."]]
    }

    /// Returns a multi-turn conversation ending with a tool response.
    static var toolStep: [[String: Any]] {
        question + [
            [
                "role": "assistant", "content": "",
                "tool_calls": [
                    [
                        "id": "c1", "type": "function",
                        "function": ["name": "bash", "arguments": "{\"commands\":[\"ls\"]}"],
                    ]
                ],
            ],
            ["role": "tool", "tool_call_id": "c1", "content": "README.md\nmain.go\ngo.mod"],
        ]
    }

    /// Returns a second conversation sharing the same system prompt.
    static var otherQuestion: [[String: Any]] {
        [["role": "system", "content": system], ["role": "user", "content": "What does main.go do?"]]
    }

    /// The Jinja template that OIU_TEST_CHAT_TEMPLATE names, for a checkpoint that ships none.
    ///
    /// Qwen4 checkpoints have no Jinja template, so without it every Qwen4 test here fails to
    /// render. `oiu models template` saves the published template, and its path goes here.
    static let testChatTemplate = ProcessInfo.processInfo.environment["OIU_TEST_CHAT_TEMPLATE"]

    /// The `expert_memory` that OIU_TEST_EXPERT_MEMORY sets, to run every test with streamed experts.
    static let testExpertMemory =
        ProcessInfo.processInfo.environment["OIU_TEST_EXPERT_MEMORY"].flatMap(ExpertMemory.init) ?? .all

    /// Loads the model that OIU_TEST_MODEL names, with a renderer for its chat template.
    ///
    /// It loads as the daemon does. Qwen4 keeps its lookup tables in the checkpoint file
    /// only then, and would otherwise not fit in memory on a 32 GB Mac.
    static func load() async throws -> (ModelContainer, PromptRenderer) {
        let path = Configuration.expand(ProcessInfo.processInfo.environment["OIU_TEST_MODEL"] ?? "")
        let directory = URL(fileURLWithPath: path)
        let container = try await loadModelContainer(
            from: LocalFilesOnly(), using: TransformersTokenizerLoader(),
            configuration: Engine.modelConfiguration(
                directory: directory, expertMemoryBytes: testExpertMemory.mostBytes))
        await Engine.prepareExpertStreaming(container, requested: testExpertMemory != .all)
        let backed = try await container.memory().backed
        await MLXProcessSettings.shared.applyBackedTablesLimit(backedTableBytes: backed)
        let rawTokenizer = await container.tokenizer
        let tokenizer: any PromptTokenizer =
            (rawTokenizer as? any PromptTokenizer) ?? MLXPromptTokenizer(base: rawTokenizer)
        let renderer = try PromptRenderer(
            modelDirectory: directory, tokenizer: tokenizer, chatTemplate: testChatTemplate)
        return (container, renderer)
    }

    /// Generates a solid-colored PNG of size 64x64 for image cache correctness tests.
    static func solidPNG(red: CGFloat, green: CGFloat, blue: CGFloat) throws -> Data {
        let width = 64
        let height = 64
        let space = CGColorSpaceCreateDeviceRGB()
        guard
            let context = CGContext(
                data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: space,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { throw APIError.server("Could not allocate test CGContext.") }
        context.setFillColor(red: red, green: green, blue: blue, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        guard let image = context.makeImage() else { throw APIError.server("Could not make test CGImage.") }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil)
        else { throw APIError.server("Could not create PNG destination.") }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw APIError.server("Could not finalize test PNG.")
        }
        return data as Data
    }

    /// Verifies that an image prompt reuses its cached image KV on turn 2, while replacing only the
    /// image with a different image never reuses the old image's cache.
    @Test(.enabled(if: TestCheckpoint.hasVision, "The checkpoint reads no images."))
    func cachedImagePromptsMatchFreshAndSeparateDifferentImages() async throws {
        let (container, renderer) = try await Self.load()
        let isVLM = await container.perform { $0.processor is any ImagePromptPreparing }
        try #require(isVLM, "the checkpoint declares a vision tower, but its image processor did not load")

        let redURL = "data:image/png;base64," + (try Self.solidPNG(red: 1, green: 0, blue: 0)).base64EncodedString()
        let blueURL = "data:image/png;base64," + (try Self.solidPNG(red: 0, green: 0, blue: 1)).base64EncodedString()

        let redTurn1 = try renderer.render(
            try Self.request([
                ["role": "system", "content": Self.system],
                [
                    "role": "user",
                    "content": [
                        ["type": "image_url", "image_url": ["url": redURL]],
                        ["type": "text", "text": "What solid color is this image?"],
                    ],
                ],
            ]))
        let redTurn2 = try renderer.render(
            try Self.request([
                ["role": "system", "content": Self.system],
                [
                    "role": "user",
                    "content": [
                        ["type": "image_url", "image_url": ["url": redURL]],
                        ["type": "text", "text": "What solid color is this image?"],
                    ],
                ],
                ["role": "assistant", "content": "The image is solid red."],
                ["role": "user", "content": "Is it bright or dark?"],
            ]))
        let blueTurn1 = try renderer.render(
            try Self.request([
                ["role": "system", "content": Self.system],
                [
                    "role": "user",
                    "content": [
                        ["type": "image_url", "image_url": ["url": blueURL]],
                        ["type": "text", "text": "What solid color is this image?"],
                    ],
                ],
            ]))

        // Rendering on the preparation queue must not build MLX arrays yet; they are deferred until EngineActor.
        #expect(redTurn1.pendingImages != nil)
        // Same text with a different image must diverge at the very first image patch key.
        #expect(redTurn1.tokens == blueTurn1.tokens)
        #expect(redTurn1.cacheKeys != blueTurn1.cacheKeys)
        let firstImageStart = try #require(redTurn1.imageRanges.first?.lowerBound)
        #expect(commonPrefixLength(redTurn1.cacheKeys, blueTurn1.cacheKeys) == firstImageStart)

        let results = try await Self.compare(
            in: container, first: redTurn1, cases: [("image-hit", redTurn2, .hit), ("image-diff", blueTurn1, .branch)])
        print("image prompt cache correctness: " + results.joined(separator: "; "))
    }

    /// A request that does not fit frees the image encoder, unless it holds a new image. The next image loads the encoder again, and the answer stays the same.
    @Test(.enabled(if: TestCheckpoint.hasVision, "The checkpoint reads no images."))
    func imageEncoderLeavesMemoryForAText() async throws {
        var configuration = Configuration()
        configuration.model = Configuration.expand(ProcessInfo.processInfo.environment["OIU_TEST_MODEL"] ?? "")
        configuration.chatTemplate = Self.testChatTemplate
        configuration.expertMemory = Self.testExpertMemory
        configuration.cacheDirectory =
            FileManager.default.temporaryDirectory
            .appendingPathComponent("oiu-image-encoder-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: configuration.cacheDirectory) }
        configuration.diskCache = .zero
        configuration.keepWarm = .zero
        let engine = try await Engine.load(configuration)

        /// A request with one image of a single color.
        func imageRequest(red: CGFloat, blue: CGFloat) throws -> ChatRequest {
            let data = try Self.solidPNG(red: red, green: 0, blue: blue).base64EncodedString()
            var request = try Self.request([
                [
                    "role": "user",
                    "content": [
                        ["type": "image_url", "image_url": ["url": "data:image/png;base64," + data]],
                        ["type": "text", "text": "What solid color is this image?"],
                    ],
                ]
            ])
            request.temperature = 0
            return request
        }
        /// Whether the encoder is in memory.
        func isLoaded() async throws -> Bool {
            try await engine.performForTesting { context, _, _ in
                (context.model as? any ModelComponentsProviding)?.onDemandComponents.contains { $0.isLoaded } ?? false
            }
        }
        /// Checks a request while no memory is free.
        func check(_ request: ChatRequest) async throws -> MemoryFacts {
            let (error, facts) = await engine.runtime.checkSystemHeadroom(
                for: try engine.renderer.render(request), key: nil, availableBytes: { 0 }, stopPendingWrites: { false })
            #expect(error != nil)
            return facts
        }
        /// The events of an answer as text.
        func answer(_ request: ChatRequest) async throws -> String {
            let text = NIOLockedValueBox("")
            _ = try await engine.generate(
                prompt: try engine.renderer.render(request), request: request, maxTokens: 8
            ) { event in
                text.withLockedValue { $0 += "\(event)" }
            }
            return text.withLockedValue { $0 }
        }

        let red = try imageRequest(red: 1, blue: 0)
        let first = try await answer(red)
        #expect(try await isLoaded())

        // macOS counts freed memory late. When the encoder was enough, every conversation stays.
        _ = try await answer(Self.request(Self.question))
        let conversations = try await engine.performForTesting { _, cache, _ in cache.entries.count }
        #expect(conversations == 2)
        let started: ContinuousClock.Instant = .now
        let (error, facts) = await engine.runtime.checkSystemHeadroom(
            for: try engine.renderer.render(Self.request(Self.otherQuestion)), key: nil,
            availableBytes: { started.duration(to: .now) < .milliseconds(300) ? 0 : 1 << 40 },
            stopPendingWrites: { false })
        #expect(error == nil)
        #expect(!facts.holdsImageEncoder)
        #expect(try await isLoaded() == false)
        #expect(try await engine.performForTesting { _, cache, _ in cache.entries.count } == conversations)

        // A new image needs the encoder, so it stays.
        await engine.releaseCaches()
        #expect(try await answer(red) == first)
        #expect(try await check(imageRequest(red: 0, blue: 1)).holdsImageEncoder)
        #expect(try await isLoaded())
        #expect(try await check(Self.request(Self.question)).holdsImageEncoder == false)
        #expect(try await isLoaded() == false)
        await engine.releaseCaches()
        #expect(try await answer(red) == first)
        #expect(try await isLoaded())
    }

    @Test func cachedPromptsMatchFreshPrompts() async throws {
        let (container, renderer) = try await Self.load()
        let first = try renderer.render(Self.request(Self.question))
        let second = try renderer.render(Self.request(Self.toolStep))
        let other = try renderer.render(Self.request(Self.otherQuestion))
        let results = try await Self.compare(
            in: container, first: first, cases: [("hit", second, .hit), ("branch", other, .branch)])
        // The daemon turns the disk cache off for models whose cache layers it cannot store, so the
        // disk path only runs where the daemon would use it.
        let (diskSupported, modelType) = try await container.perform { context in
            let layers = try context.model.newCache(parameters: nil)
            let supported = DiskCache.supports(layers, snapshotLayers: PromptCache.Entry(layers: layers).snapshotLayers)
            let configData = try? Data(
                contentsOf: URL(
                    fileURLWithPath: Configuration.expand(
                        ProcessInfo.processInfo.environment["OIU_TEST_MODEL"] ?? "")
                ).appendingPathComponent("config.json"))
            let raw = configData.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            return (supported, raw?["model_type"] as? String ?? "")
        }
        // Qwen3.5, Qwen4, and Gemma3 checkpoints must support disk cache persistence.
        let expectsDisk =
            modelType.hasPrefix("qwen3_5") || modelType.hasPrefix("qwen4") || modelType.hasPrefix("gemma3")
        if expectsDisk {
            #expect(diskSupported, "expected disk cache support for model_type \(modelType)")
        }
        var diskResults = ["disk: not run (the disk cache cannot store this model's cache layers)"]
        if diskSupported {
            diskResults = try await Self.compare(
                in: container, first: first, cases: [("disk", second, .disk)], throughDisk: true)
        }
        print("prompt cache correctness: " + (results + diskResults).joined(separator: "; "))
    }

    /// Reads `prompt` through the cache that the engine holds and from scratch, and returns the largest difference with the rounding noise of reads with other chunk sizes.
    static func followUpDifference(of prompt: RenderedPrompt, on engine: Engine) async throws -> (Float, Float) {
        try await engine.performForTesting { context, cache, _ -> (Float, Float) in
            let answer = context.tokenizer.encode(text: "README.md main.go", addSpecialTokens: false)
            let reference = try Self.answerLogProbabilities(
                model: context.model, cache: try context.model.newCache(parameters: nil), state: nil, from: 0,
                prompt: prompt, answer: answer, stepSize: 512)
            let alt64 = try Self.answerLogProbabilities(
                model: context.model, cache: try context.model.newCache(parameters: nil), state: nil, from: 0,
                prompt: prompt, answer: answer, stepSize: 64)
            // Also measure with a prime chunk size so non-tile-aligned bfloat16 chunking noise is captured.
            let alt7 = try Self.answerLogProbabilities(
                model: context.model, cache: try context.model.newCache(parameters: nil), state: nil, from: 0,
                prompt: prompt, answer: answer, stepSize: 7)
            let noise = max(Self.difference(reference, alt64), Self.difference(reference, alt7))
            let lease = try cache.lease(tokens: prompt.cacheKeys, key: nil) {
                try context.model.newCache(parameters: nil)
            }
            let pos = try Engine.readToSnapshots(
                prompt, from: lease, model: context.model, stepSize: 512, snapshotInterval: 0)
            let state = pos > 0 ? lease.entry.states[pos] : nil
            let cached = try Self.answerLogProbabilities(
                model: context.model, cache: lease.entry.layers, state: state, from: pos,
                prompt: prompt, answer: answer, stepSize: 512)
            #expect(lease.reused > 0, "the follow-up did not continue the cache")
            cache.discard(lease)
            return (Self.difference(reference, cached), noise)
        }
    }

    #if !OIU_REQUIRED_PATCHES_ONLY
        /// Without a head, copies from the conversation keep the answer, and the next turn that continues the cache matches a fresh read.
        @Test func copiesWithoutAHeadKeepTheAnswerAndTheCache() async throws {
            let directory = try #require(TestCheckpoint.directory)
            let (container, renderer) = try await Self.load()
            let engine = Engine(
                container: container, renderer: renderer, sampling: SamplingDefaults(modelDirectory: directory),
                prefillStepSize: 512, cacheBudget: 1 << 28, snapshotInterval: 0)
            let prompt = try renderer.render(try Self.request(Self.question))
            let (expected, copied, accepted) = try await engine.performForTesting {
                context, cache, _ -> ([Int], [Int], Int) in
                let parameters = GenerateParameters(maxTokens: 40, temperature: 0)
                /// Answers the prompt with copies from `copyContext`, or without copies when it is nil.
                func answer(copyContext: [Int]?) throws -> (tokens: [Int], lease: PromptCache.Lease) {
                    let lease = try cache.lease(tokens: prompt.cacheKeys, key: nil) {
                        try context.model.newCache(parameters: nil)
                    }
                    let position = try Engine.readToSnapshots(
                        prompt, from: lease, model: context.model, stepSize: 512, snapshotInterval: 0)
                    let state = position > 0 ? lease.entry.states[position] : nil
                    let input = LMInput(tokens: MLXArray(Array(prompt.tokens[position...])))
                    var tokens: [Int] = []
                    if let copyContext {
                        var iterator = try Engine.copyIterator(
                            input: input, entry: lease.entry, targetState: state, model: context.model,
                            promptTokens: prompt.tokens, copyContext: copyContext, parameters: parameters,
                            reasoningConfig: nil, tokenizer: context.tokenizer, thinkingBudgetTokens: nil,
                            constraintRequest: nil, constraintPrompt: nil, constraintFamily: nil, vocabularyTable: nil)
                        while let token = iterator.next() { tokens.append(token) }
                        iterator.finish()
                    } else {
                        var iterator = try TokenIterator(
                            input: input, model: context.model, cache: lease.entry.layers, state: state,
                            parameters: parameters)
                        while let token = iterator.next() { tokens.append(token) }
                    }
                    return (tokens, lease)
                }
                let plain = try answer(copyContext: nil)
                cache.discard(plain.lease)
                // The conversation holds the answer already, with one token changed, so the model can also reject a part of a copy.
                var earlier = plain.tokens
                earlier[20] = earlier[20] == 5 ? 6 : 5
                let copies = try answer(copyContext: prompt.tokens.suffix(8) + earlier + prompt.tokens)
                copies.lease.entry.tokens = prompt.cacheKeys
                let accepted = copies.lease.entry.copyProposer?.acceptedCount ?? 0
                copies.lease.entry.copyProposer = nil
                cache.store(copies.lease.entry)
                return (plain.tokens, copies.tokens, accepted)
            }
            #expect(accepted > 0)
            let next = try renderer.render(try Self.request(Self.toolStep))
            let (difference, noise) = try await Self.followUpDifference(of: next, on: engine)
            #expect(difference <= 2 * max(noise, 1e-3), "difference \(difference), noise \(noise)")
            // The rounding of a wider step can change a token, but only when two tokens are almost equally likely.
            if let changed = zip(copied, expected).enumerated().first(where: { $1.0 != $1.1 }) {
                let (position, tokens) = changed
                let gap = try await engine.performForTesting { context, _, _ -> Float in
                    let reference = try Self.answerLogProbabilities(
                        model: context.model, cache: try context.model.newCache(parameters: nil), state: nil, from: 0,
                        prompt: prompt, answer: Array(expected[...position]), stepSize: 512)
                    return (reference[position, tokens.1] - reference[position, tokens.0]).item(Float.self)
                }
                #expect(
                    abs(gap) <= 2 * max(noise, 1e-3), "token \(position) changed over a gap of \(gap), noise \(noise)")
            }
            print("copies without a head: accepted=\(accepted) difference=\(difference) noise=\(noise)")
        }
    #endif

    /// A disk cache that a reload turns on belongs to the files that the model was loaded from, also when the folder changed after that. Otherwise a later load of the new files continues from the state of the old ones.
    @Test func diskCacheOfAReloadBelongsToTheLoadedFiles() async throws {
        let checkpoint = try #require(TestCheckpoint.directory)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-changed-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent(checkpoint.lastPathComponent)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for name in try FileManager.default.contentsOfDirectory(atPath: checkpoint.path) {
            try FileManager.default.createSymbolicLink(
                at: folder.appendingPathComponent(name), withDestinationURL: checkpoint.appendingPathComponent(name))
        }
        var configuration = Configuration()
        configuration.model = folder.path
        configuration.chatTemplate = Self.testChatTemplate
        configuration.expertMemory = Self.testExpertMemory
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.diskCache = .zero
        configuration.drafting = ["copy"]
        configuration.prefillBits = 16
        configuration.keepWarm = .zero
        let engine = try await Engine.load(configuration)
        let template = Self.testChatTemplate.map { URL(fileURLWithPath: Configuration.expand($0)) }
        let loaded = try DiskCache.fingerprint(
            modelDirectory: folder, chatTemplateFile: template, kvBits: engine.kvBits)

        let changedFile = folder.appendingPathComponent("config.json")
        let changed = try Data(contentsOf: changedFile) + Data("\n".utf8)
        try FileManager.default.removeItem(at: changedFile)
        try changed.write(to: changedFile)
        #expect(
            try DiskCache.fingerprint(modelDirectory: folder, chatTemplateFile: template, kvBits: engine.kvBits)
                != loaded)

        configuration.diskCache = Configuration().diskCache
        _ = await engine.applyCacheSizes(of: configuration)
        let used = try await engine.performForTesting { _, cache, _ in cache.disk?.fingerprint }
        #expect(used == loaded)
    }

    /// The same files in the layout of the Hugging Face cache, where every file is a link to a blob without an extension, must give the same model: the weights, the tables that stay in the file, the streamed experts and the MTP head.
    @Test(.enabled(if: TestCheckpoint.isTiny, "Only the small checkpoints are quick to load twice."))
    func aCacheEntryGivesTheSameAnswers() async throws {
        let checkpoint = try #require(TestCheckpoint.directory)
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appendingPathComponent("oiu-layout-\(UUID().uuidString)")
        defer { try? manager.removeItem(at: root) }
        let entry = root.appendingPathComponent("models--owner--Tiny")
        let snapshot = entry.appendingPathComponent("snapshots/0123abcd")
        for folder in ["blobs", "refs", "snapshots/0123abcd"] {
            try manager.createDirectory(at: entry.appendingPathComponent(folder), withIntermediateDirectories: true)
        }
        try Data("0123abcd".utf8).write(to: entry.appendingPathComponent("refs/main"))
        for path in try manager.subpathsOfDirectory(atPath: checkpoint.path) {
            let source = checkpoint.appendingPathComponent(path).resolvingSymlinksInPath()
            let link = snapshot.appendingPathComponent(path)
            if try source.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true {
                try manager.createDirectory(at: link, withIntermediateDirectories: true)
                continue
            }
            let blob = entry.appendingPathComponent("blobs/\(UUID().uuidString)")
            try manager.copyItem(at: source, to: blob)
            try manager.createSymbolicLink(at: link, withDestinationURL: blob)
        }

        var base = Configuration()
        base.chatTemplate = Self.testChatTemplate
        base.cacheDirectory = root.appendingPathComponent("cache").path
        base.diskCache = .zero
        base.keepWarm = .zero
        base.embeddingStorage = .file
        base.expertMemory = TestCheckpoint.hasStreamedExperts ? .automatic : .all
        // A model that leaves its head off by default must load it here too, because the head comes from the same links.
        base.sources["drafting"] = "file"
        var directory = base
        directory.modelsDirectory = root.path
        let found = try #require(try ModelCatalog(directory).models.first)
        #expect(found.name.fullName == "owner/Tiny")
        base.model = checkpoint.path
        let plain = try #require(try ModelCatalog(base).models.first)

        #expect(
            try CacheDirectorySupport.checkpointFingerprint(modelDirectory: URL(fileURLWithPath: found.model))
                == CacheDirectorySupport.checkpointFingerprint(modelDirectory: checkpoint))
        #expect(ModelCatalog.auxiliaryMTPFile(in: snapshot) == ModelCatalog.auxiliaryMTPFile(in: checkpoint))
        var request = try Self.request(Self.question)
        request.temperature = 0
        var answers: [String] = []
        for model in [plain, found] {
            // With the fewest experts in memory, most of them come from the file during the prompt.
            let engine = try await Engine.load(model, keepsFewestExperts: TestCheckpoint.hasStreamedExperts)
            #expect(engine.hasDrafter == TestCheckpoint.hasMTPHead)
            let prompt = try engine.renderer.render(request)
            let answer = try await Self.generate(request, prompt: prompt, on: engine)
            #expect(answer.summary.generatedTokens > 0)
            answers.append("\(answer.reasoning)|\(answer.content)")
        }
        #expect(answers[0] == answers[1])
    }

    /// Exercises MTP drafting (zero, partial, and full acceptance across rewind steps) and checks
    /// that the next cached turn still matches a fresh read, plus checks that 10 MTP-rewind turns
    /// do not leak GPU active memory after the second turn.
    @Test(.enabled(if: TestCheckpoint.hasMTPHead, "The checkpoint has no MTP head."))
    func mtpDraftsAndRetainedMemoryMatchFresh() async throws {
        let modelPath = Configuration.expand(ProcessInfo.processInfo.environment["OIU_TEST_MODEL"] ?? "")

        var configuration = Configuration()
        configuration.model = modelPath
        configuration.chatTemplate = Self.testChatTemplate
        configuration.expertMemory = Self.testExpertMemory
        configuration.cacheDirectory =
            FileManager.default.temporaryDirectory
            .appendingPathComponent("oiu-mtp-correct-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: configuration.cacheDirectory) }
        configuration.diskCache = .zero
        configuration.draftModel = TestCheckpoint.draftModel
        // A draft model that writes a whole block also shows that a wide step can be taken back.
        configuration.mtpDrafts = TestCheckpoint.draftModel == nil ? 2 : 15
        configuration.keepWarm = .zero

        let engine = try await Engine.load(configuration)
        try #require(engine.hasDrafter, "the checkpoint has an MTP head or a draft model, but the drafter did not load")

        // Run turn 1 with MTP enabled, then turn 2 reusing turn 1's cache, and verify logits match fresh.
        // Without a temperature of 0, the first sampled token is the end token once in a few hundred runs, and the answer is then empty.
        var req1 = try Self.request(Self.question)
        req1.temperature = 0
        let req2 = try Self.request(Self.toolStep)
        let prompt1 = try engine.renderer.render(req1)
        let prompt2 = try engine.renderer.render(req2)

        let summary1 = try await engine.generate(prompt: prompt1, request: req1, maxTokens: 8) { _ in }
        #expect(summary1.generatedTokens > 0)

        let (diff, noise) = try await Self.followUpDifference(of: prompt2, on: engine)
        #expect(diff <= 2 * max(noise, 1e-3), "post-MTP cached diff \(diff) exceeded noise \(noise)")

        // Retained memory: 10 short turns ending after MTP verification/rewind; active memory must not grow after turn 2.
        var activeSamples: [Int] = []
        for turnIndex in 0..<10 {
            let prompt = try engine.renderer.render(
                try Self.request([
                    ["role": "system", "content": Self.system],
                    ["role": "user", "content": "Turn \(turnIndex): list files."],
                ]))
            _ = try await engine.generate(prompt: prompt, request: req1, maxTokens: 4) { _ in }
            await engine.releaseCaches()
            Stream.gpu.synchronize()
            Memory.clearCache()
            activeSamples.append(Memory.activeMemory)
        }
        let baselineAfterTurn2 = activeSamples[2]
        let peakAfterTurn2 = activeSamples[3...].max() ?? baselineAfterTurn2
        // Allow up to 8 MiB jitter for allocator rounding, catching unbounded per-turn retention.
        #expect(
            peakAfterTurn2 - baselineAfterTurn2 <= 8 * 1024 * 1024,
            "active memory grew across 10 MTP turns: samples=\(activeSamples)")
        print(
            "mtp drafts and retained memory: diff=\(diff) noise=\(noise) activeAfterTurn2=\(baselineAfterTurn2) peak=\(peakAfterTurn2)"
        )
    }

    /// Verifies that a failed switch to a broken model B leaves a subsequent reload of model A
    /// producing the same predictions as a fresh load of model A, and that process warm-up does
    /// not alter prompt predictions.
    @Test func failedSwitchAndProcessHistoryMatchFresh() async throws {
        let modelPath = Configuration.expand(ProcessInfo.processInfo.environment["OIU_TEST_MODEL"] ?? "")
        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-switch-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempRoot) }
        let brokenDir = tempRoot.appendingPathComponent("BrokenB")
        try FileManager.default.createDirectory(at: brokenDir, withIntermediateDirectories: true)
        try Data("{\"model_type\":\"nonexistent_arch\"}".utf8).write(
            to: brokenDir.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: brokenDir.appendingPathComponent("tokenizer.json"))
        try Data().write(to: brokenDir.appendingPathComponent("weights.safetensors"))

        var configA = Configuration()
        configA.model = modelPath
        configA.chatTemplate = Self.testChatTemplate
        configA.expertMemory = Self.testExpertMemory
        configA.cacheDirectory = tempRoot.appendingPathComponent("cache").path
        configA.diskCache = .zero
        configA.keepWarm = .zero

        var configB = configA
        configB.model = brokenDir.path

        let host = ModelHost()
        let prompt: RenderedPrompt
        let answer: [Int]
        let freshValues: [Float]
        let freshShape: [Int]
        let noise: Float
        let warmUpDiff: Float
        let emptyVerifyDiff: Float
        // The first engine lives only in this block. A reference that outlives it keeps the
        // model's weights alive, so the reload below would hold two copies, and two copies of
        // Qwen4 do not fit in the GPU working set of a 32 GB Mac.
        do {
            let engineA1 = try #require(try await host.loadHosted(for: configA) as? Engine)
            prompt = try engineA1.renderer.render(Self.request(Self.question))
            (answer, freshValues, freshShape, noise) = try await engineA1.performForTesting {
                context, _, _ -> ([Int], [Float], [Int], Float) in
                let answer = context.tokenizer.encode(text: "README.md main.go", addSpecialTokens: false)
                let freshLogits = try Self.answerLogProbabilities(
                    model: context.model, cache: try context.model.newCache(parameters: nil), state: nil, from: 0,
                    prompt: prompt, answer: answer, stepSize: 512)
                let alt = try Self.answerLogProbabilities(
                    model: context.model, cache: try context.model.newCache(parameters: nil), state: nil, from: 0,
                    prompt: prompt, answer: answer, stepSize: 64)
                eval(freshLogits)
                return (answer, freshLogits.asArray(Float.self), freshLogits.shape, Self.difference(freshLogits, alt))
            }

            // Process history: another warm-up must not drift the first prompt's predictions.
            try await engineA1.warmUp()
            warmUpDiff = try await engineA1.performForTesting { context, _, _ -> Float in
                let afterWarmUp = try Self.answerLogProbabilities(
                    model: context.model, cache: try context.model.newCache(parameters: nil), state: nil, from: 0,
                    prompt: prompt, answer: answer, stepSize: 512)
                let reference = MLXArray(freshValues, freshShape)
                return Self.difference(reference, afterWarmUp)
            }
            #expect(warmUpDiff <= 2 * max(noise, 1e-3), "process history warmUp diff \(warmUpDiff) > noise \(noise)")

            // Process history: an empty multi-token verification call must not drift later predictions.
            emptyVerifyDiff = try await engineA1.performForTesting { context, _, drafter -> Float in
                let emptyCache = try context.model.newCache(parameters: nil)
                let verifyTokens = MLXArray([Int32(1), Int32(2), Int32(3)]).reshaped(1, -1)
                var verifyState = LMOutput.State()
                if let drafter {
                    verifyState[mtpEmitFlagKey] = true
                    verifyState[mtpTargetLayerIdsKey] = drafter.targetLayerIds
                    verifyState[mtpCacheCheckpointIndexKey] = 1
                }
                eval(context.model(LMInput.Text(tokens: verifyTokens), cache: emptyCache, state: verifyState).logits)
                let afterEmptyVerify = try Self.answerLogProbabilities(
                    model: context.model, cache: try context.model.newCache(parameters: nil), state: nil, from: 0,
                    prompt: prompt, answer: answer, stepSize: 512)
                let reference = MLXArray(freshValues, freshShape)
                return Self.difference(reference, afterEmptyVerify)
            }
            #expect(
                emptyVerifyDiff <= 2 * max(noise, 1e-3),
                "process history empty-verify diff \(emptyVerifyDiff) > noise \(noise)")
        }

        // Failed switch to broken model B, then reload model A and compare with freshLogits.
        await #expect(throws: Error.self) {
            _ = try await host.loadHosted(for: configB)
        }
        #expect(await host.loadedModel == nil)
        let engineA2 = try #require(try await host.loadHosted(for: configA) as? Engine)
        let switchDiff = try await engineA2.performForTesting { context, _, _ -> Float in
            let afterFailedSwitch = try Self.answerLogProbabilities(
                model: context.model, cache: try context.model.newCache(parameters: nil), state: nil, from: 0,
                prompt: prompt, answer: answer, stepSize: 512)
            let reference = MLXArray(freshValues, freshShape)
            return Self.difference(reference, afterFailedSwitch)
        }
        #expect(switchDiff <= 2 * max(noise, 1e-3), "post-failed-switch diff \(switchDiff) > noise \(noise)")
        print(
            "failed switch and process history: warmUpDiff=\(warmUpDiff) emptyVerifyDiff=\(emptyVerifyDiff) switchDiff=\(switchDiff) noise=\(noise)"
        )
    }

    /// Generates up to 12 tokens and returns the answer text, the reasoning text and the summary.
    static func generate(
        _ request: ChatRequest, prompt: RenderedPrompt, on engine: Engine
    ) async throws -> (content: String, reasoning: String, summary: GenerationSummary) {
        let contentBox = OSAllocatedUnfairLock(initialState: "")
        let reasoningBox = OSAllocatedUnfairLock(initialState: "")
        let summary = try await engine.generate(prompt: prompt, request: request, maxTokens: 12) { event in
            switch event {
            case .content(let text), .contentWithLogprobs(let text, _): contentBox.withLock { $0 += text }
            case .reasoning(let text): reasoningBox.withLock { $0 += text }
            case .toolCall, .toolCallStart, .toolCallArgumentsDelta, .toolCallFinish: break
            }
        }
        return (contentBox.withLock { $0 }, reasoningBox.withLock { $0 }, summary)
    }

    /// Verifies that `seed` reproduces identical sampled output on the same model and cache state.
    @Test func seedReproducesSampledOutput() async throws {
        let modelPath = Configuration.expand(ProcessInfo.processInfo.environment["OIU_TEST_MODEL"] ?? "")
        var configuration = Configuration()
        configuration.model = modelPath
        configuration.chatTemplate = Self.testChatTemplate
        configuration.expertMemory = Self.testExpertMemory
        configuration.cacheDirectory =
            FileManager.default.temporaryDirectory
            .appendingPathComponent("oiu-seed-\(UUID().uuidString)").path
        configuration.diskCache = .zero
        defer { try? FileManager.default.removeItem(atPath: configuration.cacheDirectory) }
        let engine = try await Engine.load(configuration)

        var seededRequest = try ChatRequest.parse(
            Data(
                #"{"model":"test","temperature":0.8,"seed":4242,"messages":[{"role":"user","content":"Hello"}]}"#.utf8))
        seededRequest.maxTokens = 12
        let seededPrompt = try engine.renderer.render(seededRequest)
        await engine.releaseCaches()
        let first = try await Self.generate(seededRequest, prompt: seededPrompt, on: engine)
        await engine.releaseCaches()
        let second = try await Self.generate(seededRequest, prompt: seededPrompt, on: engine)
        #expect(first.content == second.content)
        #expect(first.reasoning == second.reasoning)
    }

    /// Experts that leave memory and come back between requests do not change an answer, and their memory becomes free.
    @Test(.enabled(if: TestCheckpoint.hasStreamedExperts, "The experts of this model stay in memory."))
    func resizedExpertsKeepTheAnswer() async throws {
        let directory = try #require(TestCheckpoint.directory)
        var configuration = Configuration()
        configuration.model = directory.path
        configuration.chatTemplate = Self.testChatTemplate
        configuration.expertMemory = .automatic
        // The free memory of the Mac must not change the sizes that this test sets.
        configuration.memoryGuard = .off
        // Another length of the prompt steps would round differently.
        configuration.sources["prefill_step_size"] = "test"
        configuration.keepWarm = .zero
        configuration.diskCache = .zero
        configuration.cacheDirectory =
            FileManager.default.temporaryDirectory
            .appendingPathComponent("oiu-experts-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: configuration.cacheDirectory) }
        let engine = try await Engine.load(configuration)
        let plan = try #require(await engine.runtime.expertPlan)
        try #require(plan.current > plan.smallest)
        // All experts of a model that is larger than the GPU working set cannot be in memory.
        let workingSet = try #require(GPU.maxRecommendedWorkingSetBytes())
        let most =
            plan.expertsPerLayer * plan.bytesPerSlot < workingSet / 4 * 3 ? plan.expertsPerLayer : plan.current

        var request = try Self.request(Self.question)
        request.maxTokens = 12
        request.temperature = 0
        let prompt = try engine.renderer.render(request)
        var expected: String?
        var activeBeside: Int?
        for slots in [plan.smallest, most, plan.smallest + 1, plan.smallest] {
            await engine.runtime.resizeExperts(to: slots, because: "for a test")
            await engine.releaseCaches()
            Memory.clearCache()
            let answer = try await Self.generate(request, prompt: prompt, on: engine)
            let text = "\(answer.reasoning)|\(answer.content)"
            #expect(expected == nil || text == expected, "\(slots) experts")
            expected = text
            #expect(engine.memoryFacts.withLockedValue { $0.expertMemory?.expertsInMemory } == slots)

            await engine.releaseCaches()
            let active = Memory.activeMemory - slots * plan.bytesPerSlot
            // What is in memory next to the experts stays the same.
            if let activeBeside {
                #expect(abs(active - activeBeside) < max(plan.bytesPerSlot, 1 << 24), "\(slots) experts")
            }
            activeBeside = activeBeside ?? active
        }
    }

    #if !OIU_REQUIRED_PATCHES_ONLY
        /// Two turns give the same answers, drafts and head caches with the experts of the MTP head streamed and in memory, and the plan, the counts and a failed read cover the head.
        @Test(
            .enabled(
                if: TestCheckpoint.hasStreamedExperts && TestCheckpoint.hasMTPHead && TestCheckpoint.isTiny,
                "Needs a small model with experts and an MTP head."))
        func headExpertsKeepTheAnswers() async throws {
            let directory = try #require(TestCheckpoint.directory)
            /// What a run leaves behind: the text, the drafts, and the numbers of the caches of the head.
            struct Run {
                var texts: [String] = []
                var drafts: [Int] = []
                var caches: [[Float]] = []
            }
            /// Loads the model and answers two turns with the fewest experts, and then with other numbers.
            func run(streamingHead: Bool) async throws -> (Run, used: Int, plan: ExpertPlan) {
                var configuration = Configuration()
                configuration.model = directory.path
                configuration.chatTemplate = Self.testChatTemplate
                configuration.expertMemory = .automatic
                configuration.mtpExpertStreaming = streamingHead
                configuration.drafting = ["mtp"]
                // With more drafts, the engine picks their number from the time of each step, so two runs can differ.
                configuration.mtpDrafts = 1
                configuration.memoryGuard = .off
                configuration.sources["prefill_step_size"] = "test"
                configuration.keepWarm = .zero
                configuration.diskCache = .zero
                configuration.cacheDirectory =
                    FileManager.default.temporaryDirectory
                    .appendingPathComponent("oiu-head-experts-\(UUID().uuidString)").path
                defer { try? FileManager.default.removeItem(atPath: configuration.cacheDirectory) }
                let engine = try await Engine.load(configuration)
                try #require(engine.hasDrafter)
                let plan = try #require(await engine.runtime.expertPlan)
                /// The experts per layer of the head that are in memory, or nil when they never leave it.
                func headSlots() async throws -> Int? {
                    try await engine.performForTesting { _, _, drafter in
                        drafter.flatMap { expertStreaming(of: $0) }?.slotsPerLayer
                    }
                }
                #expect(try await headSlots() == (streamingHead ? plan.current : nil))
                // A change that stops halfway leaves both as they were.
                let checks = OSAllocatedUnfairLock(initialState: 0)
                let hasChanged = await engine.runtime.resizeExperts(to: plan.smallest, because: "for a test") {
                    checks.withLock { count in
                        count += 1
                        return count > 2
                    }
                }
                #expect(!hasChanged)
                #expect(try await headSlots() == (streamingHead ? plan.current : nil))

                var result = Run()
                var used = 0
                // A token uses two experts, so two is the fewest.
                for (first, second) in [(2, 2), (3, plan.expertsPerLayer), (plan.expertsPerLayer, 2)] {
                    await engine.releaseCaches()
                    for (slots, messages) in [(first, Self.question), (second, Self.toolStep)] {
                        await engine.runtime.resizeExperts(to: slots, because: "for a test")
                        #expect(try await headSlots() == (streamingHead ? slots : nil))
                        var request = try Self.request(messages)
                        request.temperature = 0
                        let answer = try await Self.generate(
                            request, prompt: try engine.renderer.render(request), on: engine)
                        #expect(answer.summary.draftedTokens > 0)
                        #expect((answer.summary.reusedTokens > 0) == (messages.count > 2))
                        #expect((answer.summary.readExperts > 0) == (slots < plan.expertsPerLayer))
                        used += answer.summary.usedExperts
                        result.texts.append("\(answer.reasoning)|\(answer.content)")
                        result.drafts += [answer.summary.draftedTokens, answer.summary.acceptedDraftTokens]
                        result.caches += try await engine.performForTesting { _, cache, _ in
                            let layers = cache.entries.compactMap(\.drafter).flatMap(\.layers)
                            return layers.flatMap(\.state).map { $0.asType(.float32).asArray(Float.self) }
                        }
                    }
                }
                // Only the head reports a failure here, and it must reach the handler of the request.
                if streamingHead {
                    try await engine.performForTesting { context, _, drafter in
                        let streaming = try #require(StreamedExperts(model: context.model, drafter: drafter))
                        let messages = OSAllocatedUnfairLock(initialState: [String]())
                        streaming.onReadFailure = { message in messages.withLock { $0.append(message) } }
                        let head = try #require(drafter.flatMap { expertStreaming(of: $0) })
                        head.onReadFailure?("the head")
                        #expect(messages.withLock { $0 } == ["the head"])
                        streaming.onReadFailure = nil
                    }
                }
                return (result, used, plan)
            }

            let resident = try await run(streamingHead: false)
            Memory.clearCache()
            let streamed = try await run(streamingHead: true)
            #expect(streamed.0.texts == resident.0.texts)
            #expect(streamed.0.drafts == resident.0.drafts)
            // A failed comparison would print all numbers of the caches.
            #expect((streamed.0.caches == resident.0.caches) == true, "the caches of the head differ")
            #expect(!resident.0.caches.isEmpty)
            #expect(streamed.used > resident.used)
            // The head adds the experts of one layer to the plan.
            let headBytes = streamed.plan.bytesPerSlot - resident.plan.bytesPerSlot
            #expect(headBytes > 0 && headBytes < resident.plan.bytesPerSlot)
        }
    #endif

    /// Experts that leave between two parts of a prompt or two tokens of an answer change no token, with and without the MTP head.
    @Test(.enabled(if: TestCheckpoint.hasStreamedExperts, "Needs a model with experts."), arguments: [false, true])
    func expertsShrinkDuringARequest(mtp: Bool) async throws {
        let directory = try #require(TestCheckpoint.directory)
        var configuration = Configuration()
        configuration.model = directory.path
        configuration.chatTemplate = Self.testChatTemplate
        configuration.expertMemory = .automatic
        configuration.memoryGuard = .off
        configuration.sources["prefill_step_size"] = "test"
        configuration.drafting = mtp ? ["mtp", "copy"] : ["copy"]
        configuration.keepWarm = .zero
        configuration.diskCache = .zero
        // Several parts of the prompt give the experts a moment to leave before the answer.
        configuration.snapshotInterval = 16
        configuration.cacheDirectory =
            FileManager.default.temporaryDirectory
            .appendingPathComponent("oiu-shrink-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: configuration.cacheDirectory) }
        let engine = try await Engine.load(configuration)
        let plan = try #require(await engine.runtime.expertPlan)
        try #require(plan.current > plan.smallest)

        var request = try Self.request(Self.question)
        request.temperature = 0
        let answerTokens = 48
        request.maxTokens = answerTokens
        let prompt = try engine.renderer.render(request)

        /// Answers with all experts at first. Memory is asked for at the given checks, which come between the parts of the prompt and before each token.
        /// A read of the head fails at the check `failingCheck`.
        func answer(
            shrinkingAt checks: Set<Int>, failingAt failingCheck: Int? = nil
        ) async throws -> (text: String, checks: Int, shrinks: [Int], accepted: Int, headCaches: [Float]) {
            await engine.runtime.resizeExperts(to: plan.current, because: "for a test")
            await engine.releaseCaches()
            let failure = MLXFailure()
            let text = OSAllocatedUnfairLock(initialState: "")
            let count = OSAllocatedUnfairLock(initialState: 0)
            let shrinks = OSAllocatedUnfairLock(initialState: [Int]())
            #if OIU_REQUIRED_PATCHES_ONLY
                let failHead: @Sendable () -> Void = {}
            #else
                // The hooks run on the thread of the request, so nothing else uses the head then.
                let head = try await engine.performForTesting { _, _, drafter in
                    NonSendableHead(streaming: drafter.flatMap { expertStreaming(of: $0) })
                }
                let failHead: @Sendable () -> Void = { head.streaming?.onReadFailure?("the head") }
            #endif
            let hooks = EngineStopHooks(
                isStopRequested: { false }, stopAPIError: { nil }, registerPrefillCancel: { _ in false },
                clearPrefillCancel: {},
                takeReliefRequest: {
                    count.withLock { count in
                        defer { count += 1 }
                        if count == failingCheck { failHead() }
                        return checks.contains(count)
                    }
                })
            let summary = try await engine.runtime.generate(
                prompt: prompt, request: request, maxTokens: answerTokens,
                parameters: engine.sampling.parameters(
                    for: request, maxTokens: answerTokens, prefillStepSize: engine.prefillStepSize,
                    kvBits: engine.kvBits),
                tools: nil, failure: failure, stopChecks: hooks, onFactsUpdated: { _ in },
                onExpertsChanged: { facts in
                    shrinks.withLock { $0.append(facts.expertMemory?.expertsInMemory ?? -1) }
                },
                onEvent: { event in
                    switch event {
                    case .content(let piece), .reasoning(let piece): text.withLock { $0 += piece }
                    default: break
                    }
                })
            #expect(failure.message == nil)
            let headCaches = try await engine.performForTesting { _, cache, _ in
                let layers = cache.entries.compactMap(\.drafter).flatMap(\.layers)
                return layers.flatMap(\.state).flatMap { $0.asType(.float32).asArray(Float.self) }
            }
            return (
                text.withLock { $0 }, count.withLock { $0 }, shrinks.withLock { $0 }, summary.acceptedDraftTokens,
                headCaches
            )
        }

        let expected = try await answer(shrinkingAt: [])
        #expect(expected.shrinks.isEmpty)
        #expect(expected.headCaches.isEmpty == !engine.hasDrafter)
        let last = expected.checks - 1
        try #require(last > 4)
        for checks in [[0], [last / 2], [last], [1, 2, last / 2], Array(0...last)] {
            let shrunk = try await answer(shrinkingAt: Set(checks))
            #expect(shrunk.text == expected.text, "asked at \(checks)")
            #expect(shrunk.checks == expected.checks)
            // A wrong draft never changes the text, so the head needs checks of its own.
            #expect(shrunk.accepted == expected.accepted)
            #expect((shrunk.headCaches == expected.headCaches) == true, "the caches of the head differ")
            #expect(!shrunk.shrinks.isEmpty)
            #expect(shrunk.shrinks == shrunk.shrinks.sorted(by: >))
            #expect(await engine.runtime.expertPlan?.current == shrunk.shrinks.last)
        }
        // The last round asked at every check, which leaves the smallest number.
        #expect(await engine.runtime.expertPlan?.current == plan.smallest)

        #if !OIU_REQUIRED_PATCHES_ONLY
            guard mtp, engine.hasDrafter else { return }
            // A read of the head that fails ends the request, and leaves nothing for the next one.
            await #expect(throws: (any Error).self) { try await answer(shrinkingAt: [], failingAt: last / 2) }
            #expect(try await engine.performForTesting { _, cache, _ in cache.entries.isEmpty })
            let next = try await answer(shrinkingAt: [])
            #expect(next.text == expected.text)
            #expect((next.headCaches == expected.headCaches) == true, "the caches of the head differ")
        #endif
    }

    #if !OIU_REQUIRED_PATCHES_ONLY
        /// Carries the experts of the head out of the engine.
        private struct NonSendableHead: @unchecked Sendable {
            let streaming: ExpertStreaming?
        }
    #endif

    /// Experts grow after a pause, a cancelled growth changes nothing, and memory pressure makes them shrink.
    @Test(.enabled(if: TestCheckpoint.hasStreamedExperts && TestCheckpoint.isTiny, "Needs a small model with experts."))
    func expertsGrowAfterAPause() async throws {
        let directory = try #require(TestCheckpoint.directory)
        var configuration = Configuration()
        configuration.model = directory.path
        configuration.expertMemory = .automatic
        configuration.memoryGuard = .off
        configuration.keepWarm = .zero
        configuration.diskCache = .zero
        configuration.cacheDirectory =
            FileManager.default.temporaryDirectory
            .appendingPathComponent("oiu-growth-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: configuration.cacheDirectory) }
        let engine = try await Engine.load(configuration)
        let plan = try #require(await engine.runtime.expertPlan)
        #expect(plan.current == plan.expertsPerLayer)
        let reported = OSAllocatedUnfairLock(initialState: [Int]())
        engine.observeExpertMemory { status in reported.withLock { $0.append(status?.expertsInMemory ?? -1) } }

        // Nobody asked for memory yet.
        await engine.shrinkExperts()
        #expect(await engine.runtime.expertPlan?.current == plan.expertsPerLayer)
        engine.requestRelief()
        await engine.shrinkExperts()
        let shrunk = try #require(await engine.runtime.expertPlan?.current)
        #expect(shrunk < plan.expertsPerLayer)
        #expect(engine.memoryFacts.withLockedValue { $0.expertsCanGrow })

        engine.scheduleExpertGrowth(after: .seconds(30))
        await engine.cancelExpertGrowth()?.value
        #expect(await engine.runtime.expertPlan?.current == shrunk)

        engine.scheduleExpertGrowth(after: .milliseconds(20))
        await engine.expertGrowthTask.withLockedValue { $0 }?.value
        #expect(await engine.runtime.expertPlan?.current == plan.expertsPerLayer)
        #expect(reported.withLock { $0 } == [plan.expertsPerLayer, shrunk, plan.expertsPerLayer])

        // Experts that left for long prompt steps come back right after the answer, and others wait for the usual pause.
        for leftForLongSteps in [false, true] {
            engine.requestRelief()
            await engine.shrinkExperts()
            engine.expertGrowthPause.withLockedValue { $0 = nil }
            engine.memoryFacts.withLockedValue { $0.expertsLeftForLongSteps = leftForLongSteps }
            engine.scheduleExpertGrowth(hasAnswered: true)
            if leftForLongSteps {
                await engine.expertGrowthTask.withLockedValue { $0 }?.value
            } else {
                await engine.cancelExpertGrowth()?.value
            }
            #expect(await engine.runtime.expertPlan?.current == (leftForLongSteps ? plan.expertsPerLayer : shrunk))
        }

        // A growth that stops leaves the number of experts as it was, and the next answer brings them back.
        _ = engine.takeReliefRequest()
        engine.requestRelief()
        await engine.shrinkExperts()
        let facts = try #require(await engine.runtime.growExpertsWhenIdle(isStopped: { true }))
        #expect(facts.expertMemory?.expertsInMemory == shrunk)
        #expect(facts.expertsCanGrow)
    }

    /// A raw prompt with the text of the chat template gives the same tokens and answer as the chat request, and a changed last line reuses the lines before it.
    @Test func rawPromptMatchesChatPrompt() async throws {
        let directory = try #require(TestCheckpoint.directory)
        let (container, renderer) = try await Self.load()
        let engine = Engine(
            container: container, renderer: renderer, sampling: SamplingDefaults(modelDirectory: directory),
            prefillStepSize: 512, cacheBudget: 1 << 28, snapshotInterval: 0)
        // The space keeps the message apart from the text before it. Otherwise a token can span both in the raw text, but not in a chat message, which is encoded on its own.
        var chat = try ChatRequest.parse(
            Data(
                #"{"model":"m","temperature":0,"reasoning_effort":"none","messages":[{"role":"user","content":" Hello"}]}"#
                    .utf8))
        chat.maxTokens = 12
        var raw = chat
        raw.messages = []
        raw.rawPrompt = try renderer.renderText(chat)
        let chatPrompt = try renderer.render(chat)
        var rawPrompt = try renderer.render(raw)
        #expect(rawPrompt.tokens == chatPrompt.tokens)
        // The two store the cache at other places, which splits the prompt into other chunks. On a real model, the rounding of those can change the answer.
        rawPrompt.snapshotPoints = chatPrompt.snapshotPoints
        rawPrompt.resumeLength = chatPrompt.resumeLength
        let chatAnswer = try await Self.generate(chat, prompt: chatPrompt, on: engine)
        await engine.releaseCaches()
        let rawAnswer = try await Self.generate(raw, prompt: rawPrompt, on: engine)
        #expect(rawAnswer.reasoning.isEmpty)
        #expect(rawAnswer.summary.generatedTokens == chatAnswer.summary.generatedTokens)
        if chatAnswer.reasoning.isEmpty { #expect(rawAnswer.content == chatAnswer.content) }

        let lines = String(repeating: "let value = 1\n", count: 20)
        raw.rawPrompt = lines + "let other"
        _ = try await Self.generate(raw, prompt: try renderer.render(raw), on: engine)
        raw.rawPrompt = lines + "var changed"
        let changed = try renderer.render(raw)
        let again = try await Self.generate(raw, prompt: changed, on: engine)
        #expect(again.summary.reusedTokens >= (try #require(changed.snapshotPoints.first)))
    }

    /// Verifies that Anthropic `thinking.budget_tokens` enforces the reasoning token cap via the
    /// forced end-of-thinking transition.
    @Test(.enabled(if: TestCheckpoint.hasReasoning, "The model does not reason."))
    func thinkingBudgetCapsReasoning() async throws {
        let modelPath = Configuration.expand(ProcessInfo.processInfo.environment["OIU_TEST_MODEL"] ?? "")
        var configuration = Configuration()
        configuration.model = modelPath
        configuration.chatTemplate = Self.testChatTemplate
        configuration.expertMemory = Self.testExpertMemory
        configuration.cacheDirectory =
            FileManager.default.temporaryDirectory
            .appendingPathComponent("oiu-budget-\(UUID().uuidString)").path
        configuration.diskCache = .zero
        defer { try? FileManager.default.removeItem(atPath: configuration.cacheDirectory) }
        let engine = try await Engine.load(configuration)
        let hasReasoningConfig = try await engine.performForTesting { context, _, _ in
            context.configuration.reasoningConfig != nil
        }
        try #require(hasReasoningConfig, "the library does not know how this model marks its reasoning")
        let budgetBody = #"""
            {
              "model": "test",
              "max_tokens": 16,
              "temperature": 0.0,
              "thinking": {"type": "enabled", "budget_tokens": 3},
              "messages": [{"role": "user", "content": "Think carefully about 2 + 2."}]
            }
            """#
        let budgetRequest = try AnthropicRequest.parse(Data(budgetBody.utf8))
        let budgetPrompt = try engine.renderer.render(budgetRequest)
        let budgetRun = try await Self.generate(budgetRequest, prompt: budgetPrompt, on: engine)
        // Budget of 3 plus at most 3 UTF-8 boundary completion tokens must cap reasoning tightly.
        #expect(budgetRun.summary.reasoningTokens <= 6)
        #expect(budgetRun.summary.generatedTokens > 0)
        print(
            "thinking budget check: reasoning=\(budgetRun.summary.reasoningTokens) generated=\(budgetRun.summary.generatedTokens)"
        )
    }

    /// The recorded request is the later step. The step before it is the same
    /// conversation up to its last assistant turn, as an agent sends it.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["OIU_TEST_REQUEST"] != nil))
    func cachedRecordedRequestMatchesFreshRequest() async throws {
        let path = Configuration.expand(ProcessInfo.processInfo.environment["OIU_TEST_REQUEST"] ?? "")
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        var body = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let messages = try #require(body["messages"] as? [[String: Any]])
        let lastAssistant = try #require(messages.lastIndex { $0["role"] as? String == "assistant" })
        // Both steps need the same tool order across runs to measure only the effect of cache reuse.
        let later = try ChatRequest.parse(try JSONSerialization.data(withJSONObject: body, options: .sortedKeys))
        body["messages"] = Array(messages[..<lastAssistant])
        let earlier = try ChatRequest.parse(try JSONSerialization.data(withJSONObject: body, options: .sortedKeys))

        let (container, renderer) = try await Self.load()
        let first = try renderer.render(earlier)
        let second = try renderer.render(later)
        let results = try await Self.compare(in: container, first: first, cases: [("recorded", second, .hit)])
        print("prompt cache correctness: " + results.joined(separator: "; "))
    }

    /// Verifies that `Engine.generate` with `logprobs: true` and `top_logprobs: 5` emits finite,
    /// descending per-token log-probabilities whose chosen token matches greedy teacher forcing.
    @Test func chatLogprobsMatchTeacherForcing() async throws {
        let path = Configuration.expand(ProcessInfo.processInfo.environment["OIU_TEST_MODEL"] ?? "")
        let directory = URL(fileURLWithPath: path)
        let (container, renderer) = try await Self.load()
        let engine = Engine(
            container: container, renderer: renderer, sampling: SamplingDefaults(modelDirectory: directory),
            prefillStepSize: 512, cacheBudget: 1 << 28, snapshotInterval: 0)

        let body = #"""
            {
              "model": "test",
              "max_tokens": 256,
              "temperature": 0.0,
              "reasoning_effort": "none",
              "logprobs": true,
              "top_logprobs": 5,
              "messages": [
                {"role": "system", "content": "Answer concisely."},
                {"role": "user", "content": "Say hello in three words."}
              ]
            }
            """#
        let request = try ChatRequest.parse(Data(body.utf8))
        let prompt = try engine.renderer.render(request)

        let collected = OSAllocatedUnfairLock(initialState: (text: "", logprobs: [TokenLogProbability]()))
        // Some models, such as Muse Glimmer, reason even at effort `none`, so the limit leaves room for that.
        let summary = try await engine.generate(prompt: prompt, request: request, maxTokens: 256) { event in
            switch event {
            case .content(let piece):
                collected.withLock { $0.text += piece }
            case .contentWithLogprobs(let piece, let entries):
                collected.withLock {
                    $0.text += piece
                    $0.logprobs.append(contentsOf: entries)
                }
            case .reasoning, .toolCall, .toolCallStart, .toolCallArgumentsDelta, .toolCallFinish:
                break
            }
        }

        let (text, entries) = collected.withLock { ($0.text, $0.logprobs) }
        #expect(summary.generatedTokens > 0)
        #expect(!text.isEmpty)
        let firstEntry = try #require(entries.first)
        for entry in entries {
            #expect(entry.logprob.isFinite)
            #expect(entry.logprob <= 1e-4)
            #expect(entry.topLogprobs.count == 5)
            // Top alternatives must be sorted descending and greedy chosen token must match top[0].
            for index in 1..<entry.topLogprobs.count {
                #expect(entry.topLogprobs[index - 1].logprob >= entry.topLogprobs[index].logprob - 1e-5)
            }
            #expect(abs(entry.logprob - entry.topLogprobs[0].logprob) < 1e-4)
        }
        print("chat logprobs check: tokens=\(entries.count) firstLP=\(firstEntry.logprob)")
    }

    /// Measures 8-bit affine KV cache drift, memory per token, decode speed, and disk cache round-trip
    /// parity against 16-bit KV cache on three prompt styles (agent, file edit, story).
    @Test(.enabled(if: TestCheckpoint.hasEightBitCache, "No layer of this model uses an 8-bit cache."))
    func quantizedKVCacheDriftAndDiskReuse() async throws {
        let (container, renderer) = try await Self.load()
        let isSupported = await container.perform { context in
            let layers = (try? Engine.newTargetCache(for: context.model, parameters: nil, kvBits: 8)) ?? []
            return layers.flatMap(PromptCache.Entry.parts).contains { $0 is QuantizedKVCache }
        }
        try #require(isSupported, "the model has no layer to store in 8 bits")

        let fileEditPrompt = try renderer.render(
            try Self.request([
                ["role": "system", "content": Self.system],
                [
                    "role": "user",
                    "content":
                        "Rename the variable `count` to `totalItems` in this function and return only the updated function:\n"
                        + "```swift\nfunc sum(_ values: [Int]) -> Int {\n    var count = 0\n    for value in values { count += value }\n    return count\n}\n```",
                ],
            ]))
        let storyPrompt = try renderer.render(
            try Self.request([
                ["role": "system", "content": "You write short clear stories."],
                [
                    "role": "user",
                    "content":
                        "Write three sentences about a lighthouse keeper who repairs a foghorn during a winter storm.",
                ],
            ]))
        let agentPrompt = try renderer.render(try Self.request(Self.toolStep))

        let cases: [(name: String, prompt: RenderedPrompt, answerText: String)] = [
            (
                "agent", agentPrompt,
                "The repository contains README.md, main.go, and go.mod. I will read main.go next to see how the entry point initializes the server and parses command flags."
            ),
            (
                "edit", fileEditPrompt,
                "```swift\nfunc sum(_ values: [Int]) -> Int {\n    var totalItems = 0\n    for value in values { totalItems += value }\n    return totalItems\n}\n```"
            ),
            (
                "story", storyPrompt,
                "Mara climbed the iron stairs while sleet rattled against the lantern room glass. She tightened the brass valve on the foghorn until its low note steadied across the bay. By midnight the trawlers answered from the dark water beyond the reef."
            ),
        ]

        let report: String = try await container.perform { context in
            let model = context.model
            var lines: [String] = []
            var bytesPerToken16 = 0
            var bytesPerToken8 = 0

            for item in cases {
                let answer = context.tokenizer.encode(text: item.answerText, addSpecialTokens: false)
                let cache16 = try Engine.newTargetCache(for: model, parameters: nil, kvBits: nil)
                let lp16 = try Self.answerLogProbabilities(
                    model: model, cache: cache16, state: nil, from: 0, prompt: item.prompt, answer: answer,
                    stepSize: 512)
                let cache8 = try Engine.newTargetCache(for: model, parameters: nil, kvBits: 8)
                let lp8 = try Self.answerLogProbabilities(
                    model: model, cache: cache8, state: nil, from: 0, prompt: item.prompt, answer: answer,
                    stepSize: 512)

                if bytesPerToken16 == 0 {
                    let growing16 = cache16.filter { $0.isTrimmable && $0.maxSize == nil }
                    let pos16 = growing16.map { PromptCache.Entry.heldTokens($0) }.max() ?? 1
                    bytesPerToken16 = growing16.reduce(0) { $0 + PromptCache.Entry.logicalBytes(of: $1) } / pos16
                    let growing8 = cache8.filter { $0.isTrimmable && $0.maxSize == nil }
                    let pos8 = growing8.map { PromptCache.Entry.heldTokens($0) }.max() ?? 1
                    bytesPerToken8 = growing8.reduce(0) { $0 + PromptCache.Entry.logicalBytes(of: $1) } / pos8
                }

                let top16 = argMax(lp16, axis: -1).asArray(Int32.self)
                let top8 = argMax(lp8, axis: -1).asArray(Int32.self)
                let lp16Flat = lp16.asArray(Float.self)
                let lp8Flat = lp8.asArray(Float.self)
                let vocab = lp16.dim(1)
                var probDeltaSum: Double = 0
                var worstProbDelta: Double = 0
                var logProbDeltaSum: Double = 0
                var worstLogProbDelta: Double = 0
                var flips = 0
                for position in top16.indices {
                    if top16[position] != top8[position] { flips += 1 }
                    let tokenIndex = Int(top16[position])
                    let refLP = Double(lp16Flat[position * vocab + tokenIndex])
                    let quantLP = Double(lp8Flat[position * vocab + tokenIndex])
                    let lpDelta = abs(refLP - quantLP)
                    let probDelta = abs(exp(refLP) - exp(quantLP))
                    logProbDeltaSum += lpDelta
                    worstLogProbDelta = max(worstLogProbDelta, lpDelta)
                    probDeltaSum += probDelta
                    worstProbDelta = max(worstProbDelta, probDelta)
                }
                let count = max(top16.count, 1)
                let meanProbDelta = probDeltaSum / Double(count)
                let meanLogProbDelta = logProbDeltaSum / Double(count)
                // 8-bit KV quantization should keep leading-token probability drift small.
                #expect(meanProbDelta < 0.05, "\(item.name): mean prob delta \(meanProbDelta)")
                lines.append(
                    String(
                        format: "%@(%d tok): meanΔp=%.5f maxΔp=%.5f meanΔlp=%.4f maxΔlp=%.4f flips=%d/%d",
                        item.name, count, meanProbDelta, worstProbDelta, meanLogProbDelta, worstLogProbDelta, flips,
                        count))
            }

            // Verify 8-bit KV cache SSD round-trip matches fresh 8-bit within chunking noise.
            let diskDir = FileManager.default.temporaryDirectory.appendingPathComponent(
                "oiu-kv8-disk-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: diskDir) }
            let answer = context.tokenizer.encode(
                text: "The project has three files: README.md, main.go and go.mod.", addSpecialTokens: false)
            let first = try renderer.render(try Self.request(Self.question))
            let second = agentPrompt
            let firstCache = PromptCache(budget: 1 << 30)
            let firstLease = try firstCache.lease(tokens: first.cacheKeys, key: nil) {
                try Engine.newTargetCache(for: model, parameters: nil, kvBits: 8)
            }
            let firstPos = try Engine.readToSnapshots(
                first, from: firstLease, model: model, stepSize: 512, snapshotInterval: 0)
            let firstState = firstPos > 0 ? firstLease.entry.states[firstPos] : nil
            try Engine.prefill(
                LMInput(tokens: MLXArray(Array(first.tokens[firstPos...]) + answer)),
                model: model, cache: firstLease.entry.layers, state: firstState, stepSize: 512)
            firstLease.entry.tokens = first.cacheKeys
            firstCache.store(firstLease.entry)
            let writerDisk = try DiskCache(cacheDirectory: diskDir.path, fingerprint: "kv8", limit: 1 << 30)
            try writerDisk.write(firstLease.entry)
            let diskBacked = PromptCache(
                budget: 1 << 30,
                disk: try DiskCache(cacheDirectory: diskDir.path, fingerprint: "kv8", limit: 1 << 30))
            let diskLease = try diskBacked.lease(tokens: second.cacheKeys, key: nil) {
                try Engine.newTargetCache(for: model, parameters: nil, kvBits: 8)
            }
            #expect(diskLease.decision == .disk)
            let diskPos = try Engine.readToSnapshots(
                second, from: diskLease, model: model, stepSize: 512, snapshotInterval: 0)
            let diskLP = try Self.answerLogProbabilities(
                model: model, cache: diskLease.entry.layers,
                state: diskPos > 0 ? diskLease.entry.states[diskPos] : nil,
                from: diskPos, prompt: second, answer: answer, stepSize: 512)
            let fresh8LP = try Self.answerLogProbabilities(
                model: model, cache: try Engine.newTargetCache(for: model, parameters: nil, kvBits: 8),
                state: nil, from: 0, prompt: second, answer: answer, stepSize: 512)
            let noise8 = max(
                Self.difference(
                    fresh8LP,
                    try Self.answerLogProbabilities(
                        model: model, cache: try Engine.newTargetCache(for: model, parameters: nil, kvBits: 8),
                        state: nil, from: 0, prompt: second, answer: answer, stepSize: 64)),
                Self.difference(
                    fresh8LP,
                    try Self.answerLogProbabilities(
                        model: model, cache: try Engine.newTargetCache(for: model, parameters: nil, kvBits: 8),
                        state: nil, from: 0, prompt: second, answer: answer, stepSize: 7)))
            let diskDiff = Self.difference(fresh8LP, diskLP)
            #expect(diskDiff <= 2 * max(noise8, 1e-3), "kv8 disk diff \(diskDiff), noise \(noise8)")
            #expect(Self.topTokensAgree(fresh8LP, diskLP, noise: noise8))

            // Measure 64-token greedy decode throughput for 16-bit vs 8-bit on agentPrompt.
            func measureDecode(kvBits: Int?) throws -> Double {
                let params = GenerateParameters(
                    maxTokens: 64, kvBits: kvBits, kvGroupSize: 64, quantizedKVStart: 0, temperature: 0)
                let cache = try Engine.newTargetCache(for: model, parameters: params, kvBits: kvBits)
                var iterator = try TokenIterator(
                    input: LMInput(tokens: MLXArray(agentPrompt.tokens)),
                    model: model, cache: cache, parameters: params)
                _ = iterator.next()  // Exclude prefill and first token.
                let start: ContinuousClock.Instant = .now
                var count = 0
                while iterator.next() != nil { count += 1 }
                let elapsed = start.duration(to: .now).secondsDouble
                return elapsed > 0 ? Double(count) / elapsed : 0
            }
            let tps16 = try measureDecode(kvBits: nil)
            let tps8 = try measureDecode(kvBits: 8)

            #expect(bytesPerToken8 < bytesPerToken16)
            return String(
                format:
                    "kv8 drift: bpt16=%d bpt8=%d (-%.1f%%) diskDiff=%.4f(noise=%.4f) decode16=%.1f/s decode8=%.1f/s | %@",
                bytesPerToken16, bytesPerToken8,
                (1.0 - Double(bytesPerToken8) / Double(max(bytesPerToken16, 1))) * 100.0,
                diskDiff, noise8, tps16, tps8, lines.joined(separator: "; "))
        }
        print(report)
    }

    /// Reads `first` with a generated answer into a cache, then reads each case
    /// prompt through that cache and from scratch, and checks that the predictions
    /// agree within the noise. With `throughDisk`, the first entry goes through the
    /// disk cache into an empty cache before the cases read it. Returns one line per
    /// case for the test output.
    static func compare(
        in container: ModelContainer, first: RenderedPrompt,
        cases: [(name: String, prompt: RenderedPrompt, expected: PromptCache.Decision)], throughDisk: Bool = false
    ) async throws -> [String] {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-disk-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        return try await container.perform { context in
            let model = context.model
            let answer = context.tokenizer.encode(
                text: "The project has three files: README.md, main.go and go.mod.", addSpecialTokens: false)

            func fresh(_ prompt: RenderedPrompt, imagePayload: PromptImagePayload?, stepSize: Int) throws -> MLXArray {
                try Self.answerLogProbabilities(
                    model: model, cache: try model.newCache(parameters: nil), state: nil, from: 0,
                    prompt: prompt, imagePayload: imagePayload, answer: answer, stepSize: stepSize)
            }

            // The first request reads its prompt and a generated answer, which the
            // next request must cut off again.
            let preparer = context.processor as? any ImagePromptPreparing
            let firstPayload = try PromptImagePayload.materialize(for: first, after: 0, using: preparer)
            var cache = PromptCache(budget: 1 << 30)
            let firstLease = try cache.lease(tokens: first.cacheKeys, key: nil) { try model.newCache(parameters: nil) }
            let firstPosition = try Engine.readToSnapshots(
                first, from: firstLease, model: model, stepSize: 512, snapshotInterval: 0, imagePayload: firstPayload)
            let firstState = firstPosition > 0 ? firstLease.entry.states[firstPosition] : nil
            let tailWithAnswer = Array(first.tokens[firstPosition...]) + answer
            let tailInput = LMInput(
                text: LMInput.Text(tokens: MLXArray(tailWithAnswer)),
                image: firstPayload?.slice(in: firstPosition..<first.tokens.count))
            try Engine.prefill(
                tailInput, model: model, cache: firstLease.entry.layers, state: firstState, stepSize: 512)
            firstLease.entry.tokens = first.cacheKeys
            cache.store(firstLease.entry)
            if throughDisk {
                try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30).write(
                    firstLease.entry)
                cache = PromptCache(
                    budget: 1 << 30,
                    disk: try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30))
            }

            var results: [String] = []
            for (name, prompt, expected) in cases {
                let payload = try PromptImagePayload.materialize(for: prompt, after: 0, using: preparer)
                let reference = try fresh(prompt, imagePayload: payload, stepSize: 512)
                // Compare both a medium chunk size (64) and a small chunk size (7) so noise
                // captures the difference between MLX's tiled prefill GEMM and small-M kernels
                // (which a short tail after a snapshot uses).
                let noise = max(
                    Self.difference(reference, try fresh(prompt, imagePayload: payload, stepSize: 64)),
                    Self.difference(reference, try fresh(prompt, imagePayload: payload, stepSize: 7)))

                let lease = try cache.lease(tokens: prompt.cacheKeys, key: nil) { try model.newCache(parameters: nil) }
                let position = try Engine.readToSnapshots(
                    prompt, from: lease, model: model, stepSize: 512, snapshotInterval: 0, imagePayload: payload)
                let resumedState = position > 0 ? lease.entry.states[position] : nil
                let cached = try Self.answerLogProbabilities(
                    model: model, cache: lease.entry.layers, state: resumedState, from: position, prompt: prompt,
                    imagePayload: payload, answer: answer, stepSize: 512)
                lease.entry.tokens = prompt.cacheKeys
                cache.store(lease.entry)

                let difference = Self.difference(reference, cached)
                let topAgrees = Self.topTokensAgree(reference, cached, noise: noise)
                #expect(lease.decision == expected, "\(name): decision \(lease.decision)")
                #expect(lease.reused > 0, "\(name): nothing reused")
                #expect(difference <= 2 * max(noise, 1e-3), "\(name): difference \(difference), noise \(noise)")
                #expect(topAgrees, "\(name): the top token differs")
                results.append(
                    "\(name): reused \(lease.reused) of \(prompt.tokens.count), noise \(noise), difference \(difference)"
                )
            }
            return results
        }
    }

    /// The log-probabilities at each answer position, after reading the tokens before it from `position`.
    ///
    /// The logits at one position predict the next token, so the last prompt token
    /// and all but the last answer token are read in one forward that keeps its logits.
    static func answerLogProbabilities(
        model: any LanguageModel, cache: [any KVCache], state incomingState: LMOutput.State?, from position: Int,
        prompt: RenderedPrompt, imagePayload: PromptImagePayload? = nil, answer: [Int], stepSize: Int
    ) throws -> MLXArray {
        let lastPrompt = prompt.tokens.count - 1
        var state = incomingState
        if position < lastPrompt {
            let prefixInput = Engine.makeInput(prompt: prompt, imagePayload: imagePayload, range: position..<lastPrompt)
            state = try Engine.prefill(prefixInput, model: model, cache: cache, state: state, stepSize: stepSize)
        }
        let tail = MLXArray([prompt.tokens[lastPrompt]] + Array(answer.dropLast())).reshaped([1, -1])
        let logits = model(LMInput.Text(tokens: tail), cache: cache, state: state).logits
        let scores = logits[0].asType(.float32)
        let result = scores - logSumExp(scores, axis: -1, keepDims: true)
        eval(result)
        return result
    }

    /// The largest difference in log-probability over the reference's top 5 tokens at any position.
    static func difference(_ reference: MLXArray, _ other: MLXArray) -> Float {
        let top = argSort(-reference, axis: -1)[0..., ..<5]
        let gap = abs(takeAlong(reference, top, axis: -1) - takeAlong(other, top, axis: -1))
        return gap.max().item(Float.self)
    }

    /// Whether the top token agrees at every position where the reference's lead
    /// over its second token is larger than the noise.
    static func topTokensAgree(_ reference: MLXArray, _ other: MLXArray, noise: Float) -> Bool {
        let sorted = sorted(reference, axis: -1)
        let lead = (sorted[0..., -1] - sorted[0..., -2]).asArray(Float.self)
        let referenceTop = argMax(reference, axis: -1).asArray(Int32.self)
        let otherTop = argMax(other, axis: -1).asArray(Int32.self)
        return lead.indices.allSatisfy { lead[$0] <= noise || referenceTop[$0] == otherTop[$0] }
    }
}
