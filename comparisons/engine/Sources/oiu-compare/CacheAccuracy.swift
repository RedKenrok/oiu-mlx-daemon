import Foundation
import MLX
import MLXLMCommon

/// How `logits` stores the keys and values of the attention layers, to measure what fewer bits do to the predictions.
struct CacheAccuracy {
    /// 8 uses the 8-bit cache of the daemon. 16 leaves the cache as it is.
    let cacheBits: Int
    /// Rounds the rows to this many bits after each step and keeps them in 16 bits, which shows the accuracy of a cache that has no kernel yet. The step that writes a row still reads it unrounded.
    let roundedBits: Int?
    /// Rotates each row before it is rounded, and gives the whole row one scale, so that single large values spread.
    let isRotated: Bool
    /// The attention layers that stay in 16 bits: "first", "last", or their numbers with commas.
    let sixteenBitLayers: String

    /// Reads `--kv-bits`, `--rounded-bits`, `--rotate yes` and `--sixteen-bit-layers`.
    init(_ arguments: Arguments) {
        cacheBits = arguments.int("kv-bits", default: 16)
        let rounded = arguments.int("rounded-bits", default: 0)
        roundedBits = rounded > 0 ? rounded : nil
        isRotated = arguments.values["rotate"] == "yes"
        sixteenBitLayers = arguments.values["sixteen-bit-layers"] ?? ""
        guard cacheBits == 16 || roundedBits == nil else { fatalError("use --kv-bits 8 or --rounded-bits, not both") }
    }

    /// The layers of `cache` whose keys and values get fewer bits.
    func reducedLayers(of cache: [any KVCache]) -> [Int] {
        let attention = cache.indices.filter { !Self.plainCaches(in: cache[$0]).isEmpty }
        let kept: [Int]
        switch sixteenBitLayers {
        case "": kept = []
        case "first": kept = Array(attention.prefix(1))
        case "last": kept = Array(attention.suffix(1))
        default:
            kept = sixteenBitLayers.split(separator: ",").map { part in
                guard let layer = Int(part), attention.contains(layer) else {
                    fatalError("--sixteen-bit-layers: \(part) is not one of the attention layers \(attention)")
                }
                return layer
            }
        }
        return attention.filter { !kept.contains($0) }
    }

    /// Gives the chosen layers of an empty cache 8 bits.
    func prepare(_ cache: inout [any KVCache], layers: [Int]) {
        guard cacheBits == 8 else { return }
        for index in layers where type(of: cache[index]) == KVCacheSimple.self {
            cache[index] = QuantizedKVCache(groupSize: 64, bits: 8)
        }
        quantizeListedKeyValueCaches(layers.map { cache[$0] })
    }

    /// Rounds the rows from token `start` on in the chosen layers.
    func round(_ cache: [any KVCache], layers: [Int], from start: Int) {
        guard let roundedBits else { return }
        for plain in layers.flatMap({ Self.plainCaches(in: cache[$0]) }) where plain.offset > start {
            plain.state = plain.state.map { rows in
                let new = rounded(rows[.ellipsis, start..., 0...], bits: roundedBits)
                return start == 0 ? new : concatenated([rows[.ellipsis, ..<start, 0...], new], axis: 2)
            }
        }
    }

    /// The values of `rows` after a trip through `bits` bits.
    private func rounded(_ rows: MLXArray, bits: Int) -> MLXArray {
        let headDimension = rows.dim(-1)
        let rotation = isRotated ? Self.rotation(headDimension) : nil
        var values = rows.asType(.float32)
        if let rotation { values = matmul(values, rotation) }
        let grouped = values.reshaped(values.shape.dropLast() + [-1, isRotated ? headDimension : min(64, headDimension)])
        let least = grouped.min(axis: -1, keepDims: true)
        let scale = maximum((grouped.max(axis: -1, keepDims: true) - least) / Float((1 << bits) - 1), 1e-7)
        values = (MLX.round((grouped - least) / scale) * scale + least).reshaped(rows.shape)
        if let rotation { values = matmul(values, rotation.transposed()) }
        return values.asType(rows.dtype)
    }

    /// A fixed random rotation.
    private static func rotation(_ size: Int) -> MLXArray {
        MLXLinalg.qr(MLXRandom.normal([size, size], key: MLXRandom.key(7)), stream: .cpu).0
    }

    /// The caches with plain 16-bit keys and values in a layer, also those inside a list.
    private static func plainCaches(in layer: any KVCache) -> [KVCacheSimple] {
        if type(of: layer) == KVCacheSimple.self { return [layer as! KVCacheSimple] }
        var found: [KVCacheSimple] = []
        (layer as? CacheList)?.mapChildren { child in
            if type(of: child) == KVCacheSimple.self { found.append(child as! KVCacheSimple) }
            return child
        }
        return found
    }
}
