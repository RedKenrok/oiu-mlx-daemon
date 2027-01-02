import Foundation
import MLX
import MLXLMCommon

/// How a timed step reads the cache of a layer.
private enum CacheRoute: String, CaseIterable {
    /// MLX's fused kernel over a 16-bit cache.
    case sixteenBits = "16 bits"
    /// The route that the models take over an 8-bit cache.
    case eightBits = "8 bits"
    /// Separate products over an 8-bit cache, which write a score for every cached token.
    case separateProducts = "8 bits, separate products"
    /// MLX's fused kernel over an 8-bit cache that the step first turns into 16 bits.
    case converted = "8 bits, converted to 16"

    /// A cache of the kind that this route reads.
    func makeCache() -> any KVCache {
        self == .sixteenBits ? KVCacheSimple() : QuantizedKVCache(groupSize: 64, bits: 8)
    }

    /// Adds the keys and values of a step to `cache`, and returns the attention over all of it.
    func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, cache: any KVCache, scale: Float
    ) -> MLXArray {
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = queries.dim(2) > 1 ? .causal : .none
        guard self == .separateProducts || self == .converted, let quantized = cache as? QuantizedKVCache else {
            return attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask)
        }
        let (cachedKeys, cachedValues) = quantized.updateQuantized(keys: keys, values: values)
        if self == .converted {
            /// The 16-bit rows of a cached tensor.
            func convert(_ tensor: (MLXArray, MLXArray, MLXArray?)) -> MLXArray {
                dequantized(
                    tensor.0, scales: tensor.1, biases: tensor.2, groupSize: 64, bits: 8, mode: .affine,
                    dtype: queries.dtype)
            }
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: convert(cachedKeys), values: convert(cachedValues), scale: scale, mask: mask)
        }
        return quantizedScaledDotProductAttention(
            queries: queries, quantizedKeys: cachedKeys, quantizedValues: cachedValues, scale: scale, mask: mask,
            groupSize: 64, bits: 8)
    }
}

/// Times the attention of short steps over a long cache, without a model. The defaults have the shape of the layers of Muse Glimmer that see the whole conversation. Every layer has a cache of its own, so that no data stays in the caches of the chip from one layer to the next.
///
/// `--heads`, `--key-heads`, `--head-dim` and `--layers` set the shape. `--tokens` and `--steps` are lists with commas. The times are the median of `--runs` steps through all layers.
func cacheAttention(_ arguments: Arguments) {
    let heads = arguments.int("heads", default: 32)
    let keyHeads = arguments.int("key-heads", default: 2)
    let headDimension = arguments.int("head-dim", default: 128)
    let layers = arguments.int("layers", default: 13)
    let runs = arguments.int("runs", default: 15)
    /// Reads a list of numbers with commas.
    func list(_ name: String, default fallback: [Int]) -> [Int] {
        arguments.values[name].map { $0.split(separator: ",").compactMap { Int($0) } } ?? fallback
    }
    let scale = 1 / Float(headDimension).squareRoot()

    print("tokens\tstep\troute\tmedian ms for \(layers) layers\tleast ms\tMB above the caches")
    for tokens in list("tokens", default: [30_000, 120_000, 260_000]) {
        for route in CacheRoute.allCases {
            let caches = (0..<layers).map { layer in
                let cache = route.makeCache()
                // Random numbers in parts, because one array of all tokens would be large in 32 bits.
                for start in stride(from: 0, to: tokens, by: 10_000) {
                    let shape = [1, keyHeads, min(10_000, tokens - start), headDimension]
                    let keys = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(layer * 1_000_000 + start)))
                        .asType(.bfloat16)
                    if let quantized = cache as? QuantizedKVCache {
                        _ = quantized.updateQuantized(keys: keys, values: keys)
                    } else {
                        _ = cache.update(keys: keys, values: keys)
                    }
                    eval(cache.state)
                }
                return cache
            }
            for step in list("steps", default: [1, 2, 4, 8, 12, 16]) {
                let queries = MLXRandom.normal([1, heads, step, headDimension], key: MLXRandom.key(1))
                    .asType(.bfloat16)
                let added = MLXRandom.normal([1, keyHeads, step, headDimension], key: MLXRandom.key(2))
                    .asType(.bfloat16)
                eval(queries, added)
                var times: [Double] = []
                let before = Memory.activeMemory
                Memory.peakMemory = 0
                // The first two steps compile the kernels and grow the caches.
                for run in 0..<(runs + 2) {
                    let start = ContinuousClock.now
                    // A layer starts from the output of the one before it, as in a model.
                    var output = queries
                    for cache in caches {
                        output = route.attend(
                            queries: queries + 0 * output, keys: added, values: added, cache: cache, scale: scale)
                    }
                    eval([output] + caches.flatMap(\.state))
                    let time = milliseconds(ContinuousClock.now - start)
                    if run >= 2 { times.append(time) }
                    for cache in caches { _ = cache.trim(step) }
                }
                times.sort()
                print("\(tokens)\t\(step)\t\(route.rawValue)\t\(String(format: "%.1f\t%.1f", times[times.count / 2], times[0]))\t\((Memory.peakMemory - before) / 1_000_000)")
            }
        }
        Memory.clearCache()
    }
}
