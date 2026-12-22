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
/// vectors according to the checkpoint's configuration without using any turn or SSD cache.
public actor EmbeddingEngine: HostedEmbeddingEngine {
    public nonisolated var unownedExecutor: UnownedSerialExecutor {
        MLXSerialExecutor.queue.asUnownedSerialExecutor()
    }

    public nonisolated let modelName: String
    public nonisolated let estimatedMemoryBytes: Int
    private let container: EmbedderModelContainer
    private let maxInputTokens: Int
    private let shouldNormalize: Bool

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

    /// Encodes a batch of text or token inputs into embedding vectors and returns total prompt tokens.
    public func embed(_ request: EmbeddingsRequest) async throws -> (vectors: [[Float]], promptTokens: Int) {
        let maxTokens = maxInputTokens
        let normalize = shouldNormalize
        let requestedDimensions = request.dimensions
        let inputs = request.inputs
        return try await container.perform { context in
            var encodedBatches: [[Int]] = []
            encodedBatches.reserveCapacity(inputs.count)
            var totalTokens = 0
            for item in inputs {
                let ids: [Int]
                switch item {
                case .text(let text):
                    ids = context.tokenizer.encode(text: text, addSpecialTokens: true)
                case .tokens(let tokenIDs):
                    ids = tokenIDs
                }
                guard !ids.isEmpty else {
                    throw APIError.invalidRequest("Embedding input produced zero tokens.")
                }
                guard ids.count <= maxTokens else {
                    throw APIError.invalidRequest(
                        "Embedding input has \(ids.count) tokens, which exceeds the model's \(maxTokens)-token limit."
                    )
                }
                encodedBatches.append(ids)
                totalTokens += ids.count
            }

            let padTokenId =
                context.tokenizer.convertTokenToId("[PAD]")
                ?? context.tokenizer.convertTokenToId("<pad>")
                ?? context.tokenizer.eosTokenId
                ?? 0
            let maxLength = encodedBatches.map(\.count).max() ?? 1
            let batchCount = encodedBatches.count

            var paddedTokens = [Int32](repeating: Int32(padTokenId), count: batchCount * maxLength)
            var maskValues = [Int32](repeating: 0, count: batchCount * maxLength)
            for (rowIndex, ids) in encodedBatches.enumerated() {
                let rowOffset = rowIndex * maxLength
                for (columnIndex, tokenID) in ids.enumerated() {
                    paddedTokens[rowOffset + columnIndex] = Int32(tokenID)
                    maskValues[rowOffset + columnIndex] = 1
                }
            }

            let inputArray = MLXArray(paddedTokens, [batchCount, maxLength])
            let attentionMask = MLXArray(maskValues, [batchCount, maxLength])
            let output = context.model(
                inputArray, positionIds: nil, tokenTypeIds: nil, attentionMask: attentionMask)
            var pooled = context.pooling(
                output, mask: attentionMask, normalize: false, applyLayerNorm: false)
            if pooled.ndim == 1 {
                pooled = pooled.expandedDimensions(axis: 0)
            }
            let fullDimension = pooled.dim(pooled.ndim - 1)
            if let requestedDimensions {
                guard requestedDimensions <= fullDimension else {
                    throw APIError.invalidRequest(
                        "Requested \"dimensions\" (\(requestedDimensions)) exceeds the model's \(fullDimension) embedding dimensions."
                    )
                }
                pooled = pooled[0..., ..<requestedDimensions]
            }
            // A norm summed in bfloat16 leaves vectors visibly longer or shorter than 1.
            pooled = pooled.asType(.float32)
            if normalize {
                let norm = MLX.sqrt(MLX.sum(pooled * pooled, axis: -1, keepDims: true))
                pooled = pooled / MLX.maximum(norm, MLXArray(Float(1e-12)))
            }
            eval(pooled)
            let flat = pooled.asArray(Float.self)
            let outputDim = pooled.dim(1)
            var vectors: [[Float]] = []
            vectors.reserveCapacity(batchCount)
            for rowIndex in 0..<batchCount {
                let start = rowIndex * outputDim
                vectors.append(Array(flat[start..<(start + outputDim)]))
            }
            return (vectors: vectors, promptTokens: totalTokens)
        }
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
