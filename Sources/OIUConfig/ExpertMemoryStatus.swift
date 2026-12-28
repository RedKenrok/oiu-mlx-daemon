/// The memory of a loaded model whose experts can leave memory, for `oiu status`.
public struct ExpertMemoryStatus: Equatable, Sendable {
    /// The experts of each layer that have a place in memory.
    public var expertsInMemory: Int
    public var expertsPerLayer: Int
    /// The memory for those experts, over all layers.
    public var expertBytes: Int
    /// The part of the model that always stays in memory, without prompt caches.
    public var otherModelBytes: Int

    /// Creates a status from the plan of the engine.
    public init(expertsInMemory: Int, expertsPerLayer: Int, expertBytes: Int, otherModelBytes: Int) {
        self.expertsInMemory = expertsInMemory
        self.expertsPerLayer = expertsPerLayer
        self.expertBytes = expertBytes
        self.otherModelBytes = otherModelBytes
    }

    /// The fields that `daemon.json` and `oiu status` show, in MB as `memory_mb` is.
    var fields: [String: Any] {
        [
            "experts_in_memory": "\(expertsInMemory) of \(expertsPerLayer) per layer",
            "expert_memory_mb": expertBytes >> 20,
            "other_model_memory_mb": otherModelBytes >> 20,
        ]
    }
}
