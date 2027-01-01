import Foundation
import MLX
import MLXEmbedders
import MLXLMCommon
import OIUConfig
import OIUPrompt
import OIUProtocol

/// Minimal interface an embedding engine provides to `ModelHost` and `RequestCoordinator` so
/// `/v1/embeddings` and co-resident chat + embedding lifecycles can be tested with fake engines.
public protocol HostedEmbeddingEngine: AnyObject, Sendable {
    var modelName: String { get }
    var estimatedMemoryBytes: Int { get }
    func embed(_ request: EmbeddingsRequest) async throws -> (vectors: [[Float]], promptTokens: Int)
}

/// Runs embedding forward passes inside `MLXSerialExecutor` via `MLXEmbedders`, pooling and L2-normalizing
/// vectors according to the checkpoint's configuration without using any turn or disk cache.
public actor EmbeddingEngine: HostedEmbeddingEngine {
    public nonisolated var unownedExecutor: UnownedSerialExecutor {
        MLXSerialExecutor.queue.asUnownedSerialExecutor()
    }

    public nonisolated let modelName: String
    public nonisolated let estimatedMemoryBytes: Int
    private let container: EmbedderModelContainer
    private let maxInputTokens: Int
    private let shouldNormalize: Bool
    /// The most tokens of one group, with its padding. Larger groups are slower and need more memory.
    static let groupTokens = 1024

    /// Creates an embedding engine owning an `EmbedderModelContainer`.
    private init(
        modelName: String,
        estimatedMemoryBytes: Int,
        container: EmbedderModelContainer,
        maxInputTokens: Int,
        shouldNormalize: Bool
    ) {
        self.modelName = modelName
        self.estimatedMemoryBytes = estimatedMemoryBytes
        self.container = container
        self.maxInputTokens = maxInputTokens
        self.shouldNormalize = shouldNormalize
    }

    /// Loads an embedding checkpoint from local disk using `MLXEmbedders`.
    public static func load(_ configuration: Configuration) async throws -> EmbeddingEngine {
        let directory = URL(fileURLWithPath: configuration.model)
        let cacheDirectory = URL(fileURLWithPath: configuration.cacheDirectory)
        let container = try await EmbedderModelFactory.shared.loadContainer(
            from: LocalFilesOnly(),
            using: TransformersTokenizerLoader(cacheDirectory: cacheDirectory),
            configuration: ModelConfiguration(directory: directory))
        let maxTokens = ModelCatalog.declaredContextLimit(directory) ?? 512
        let shouldNormalize = Self.checkpointNormalizesEmbeddings(in: directory)
        let estimatedBytes = Self.estimateWeightBytes(in: directory)
        log("embedding model loaded: \(configuration.resolvedModelID) (max_tokens=\(maxTokens))", category: .engine)
        return EmbeddingEngine(
            modelName: configuration.resolvedModelID,
            estimatedMemoryBytes: estimatedBytes,
            container: container,
            maxInputTokens: maxTokens,
            shouldNormalize: shouldNormalize)
    }

    /// Encodes text or token inputs into embedding vectors and returns total prompt tokens.
    ///
    /// The inputs run in groups of similar length, because the model reads every input of a group as if it were as long as the longest one.
    public func embed(_ request: EmbeddingsRequest) async throws -> (vectors: [[Float]], promptTokens: Int) {
        let maxTokens = maxInputTokens
        let normalize = shouldNormalize
        return try await container.perform { context in
            let inputs = try request.inputs.map { try Self.tokens(of: $0, context: context, limit: maxTokens) }
            let promptTokens = inputs.reduce(0) { $0 + $1.count }
            let vectors = try await Engine.withMLXErrorMapping(promptTokens: promptTokens) { failure in
                var vectors = [[Float]](repeating: [], count: inputs.count)
                for group in Self.groups(lengths: inputs.map(\.count)) {
                    try Task.checkCancellation()
                    // Every group has other sizes, so MLX would keep the buffers of all of them.
                    defer { Memory.clearCache() }
                    let embedded = try Self.embed(
                        group.map { inputs[$0] }, context: context, dimensions: request.dimensions,
                        normalize: normalize, promptTokens: promptTokens, failure: failure)
                    for (index, vector) in zip(group, embedded) { vectors[index] = vector }
                }
                return vectors
            }
            return (vectors: vectors, promptTokens: promptTokens)
        }
    }

    /// The token IDs of one input, or HTTP 400 when it is empty or longer than `limit`.
    private static func tokens(of input: EmbeddingInput, context: EmbedderModelContext, limit: Int) throws -> [Int] {
        let tokens: [Int] =
            switch input {
            case .text(let text): context.tokenizer.encode(text: text, addSpecialTokens: true)
            case .tokens(let tokenIDs): tokenIDs
            }
        guard !tokens.isEmpty else {
            throw APIError.invalidRequest("Embedding input produced zero tokens.")
        }
        guard tokens.count <= limit else {
            throw APIError.invalidRequest(
                "Embedding input has \(tokens.count) tokens, which exceeds the model's \(limit)-token limit.")
        }
        return tokens
    }

    /// Splits inputs into groups of similar length. A group holds at most `limit` tokens after padding, or one longer input.
    ///
    /// - Returns: the positions of the inputs in each group, from short to long inputs.
    static func groups(lengths: [Int], limit: Int = groupTokens) -> [[Int]] {
        var groups: [[Int]] = []
        for index in lengths.indices.sorted(by: { lengths[$0] < lengths[$1] }) {
            if let group = groups.last, (group.count + 1) * lengths[index] <= limit {
                groups[groups.count - 1].append(index)
            } else {
                groups.append([index])
            }
        }
        return groups
    }

    /// Runs one group through the model and returns its vectors in the same order.
    private static func embed(
        _ inputs: [[Int]], context: EmbedderModelContext, dimensions: Int?, normalize: Bool, promptTokens: Int,
        failure: MLXFailure
    ) throws -> [[Float]] {
        let padTokenID =
            context.tokenizer.convertTokenToId("[PAD]")
            ?? context.tokenizer.convertTokenToId("<pad>")
            ?? context.tokenizer.eosTokenId
            ?? 0
        let length = inputs.map(\.count).max() ?? 1
        let padded = inputs.flatMap { tokens in
            tokens.map(Int32.init) + [Int32](repeating: Int32(padTokenID), count: length - tokens.count)
        }
        let mask = MLXArray(
            inputs.flatMap { tokens in
                [Int32](repeating: 1, count: tokens.count) + [Int32](repeating: 0, count: length - tokens.count)
            }, [inputs.count, length])
        // A mask takes a byte per pair of tokens and a slower path through the attention. Qwen3 reads from left to right, so no token sees the padding behind it. Other models need the mask even without padding: Gemma 3 would otherwise skip tokens with ID 0.
        let needsMask = !(context.model is MLXEmbedders.Qwen3Model)
        let output = context.model(
            MLXArray(padded, [inputs.count, length]), positionIds: nil, tokenTypeIds: nil,
            attentionMask: needsMask ? mask : nil)
        var pooled = context.pooling(output, mask: mask, normalize: false, applyLayerNorm: false)
        if pooled.ndim == 1 {
            pooled = pooled.expandedDimensions(axis: 0)
        }
        let fullDimension = pooled.dim(pooled.ndim - 1)
        if let dimensions {
            guard dimensions <= fullDimension else {
                throw APIError.invalidRequest(
                    "Requested \"dimensions\" (\(dimensions)) exceeds the model's \(fullDimension) embedding dimensions."
                )
            }
            pooled = pooled[0..., ..<dimensions]
        }
        // A norm summed in bfloat16 leaves vectors visibly longer or shorter than 1.
        pooled = pooled.asType(.float32)
        if normalize {
            let norm = MLX.sqrt(MLX.sum(pooled * pooled, axis: -1, keepDims: true))
            pooled = pooled / MLX.maximum(norm, MLXArray(Float(1e-12)))
        }
        eval(pooled)
        // A failed step leaves an array without data, and reading it can crash the process.
        try failure.check(promptTokens: promptTokens)
        let values = pooled.asArray(Float.self)
        let dimension = pooled.dim(1)
        return inputs.indices.map { Array(values[($0 * dimension)..<(($0 + 1) * dimension)]) }
    }

    /// Estimates on-disk weight bytes for co-residence memory checks before loading the embedder.
    public static func estimateWeightBytes(in directory: URL) -> Int {
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "safetensors" }.reduce(0) { sum, url in
            let resolved = url.resolvingSymlinksInPath()
            let size = (try? resolved.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            return sum + size
        }
    }

    /// Inspects `modules.json` to decide whether the checkpoint normalizes embeddings (default true).
    private static func checkpointNormalizesEmbeddings(in directory: URL) -> Bool {
        let modulesURL = directory.appendingPathComponent("modules.json")
        guard let data = try? Data(contentsOf: modulesURL),
            let modules = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]]
        else { return true }
        return modules.contains { ($0["type"] as? String)?.contains("Normalize") == true }
    }
}
