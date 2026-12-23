import CoreImage
import Foundation
import OIUConfig
import OIUProtocol

/// Pure-Swift image placeholder geometry so `OIUPrompt` can compute expanded patch token ranges
/// on the preparation queue without importing MLX or building MLX arrays.
public enum ImagePlaceholderGeometry: Sendable, Equatable {
    /// Qwen3-VL / Qwen3.5 / Qwen3.8 / Qwen4 smart-resize patch grid geometry.
    case qwen3VL(rule: QwenVLImageSizeRule, imageTokenId: Int)
    /// Inkling 2 native-patch merge block geometry.
    case inkling2(rule: Inkling2ImageSizeRule, imageTokenId: Int)
    /// Muse Glimmer merged-patch geometry, with a marker token before and after each image.
    case museGlimmer(rule: MuseGlimmerImageSizeRule, imageTokenId: Int, startTokenId: Int, endTokenId: Int)
    /// Gemma 4 aspect-ratio-preserving soft-token geometry.
    case gemma4(rule: Gemma4ImageSizeRule, imageTokenId: Int)
    /// Gemma 3 fixed soft-tokens-per-image geometry (`mm_tokens_per_image`).
    case gemma3(tokensPerImage: Int, imageTokenId: Int)

    /// Reads the VLM image geometry from the checkpoint's family and processor/model configuration
    /// without loading weights, importing MLXVLM, or creating MLX arrays.
    public static func load(
        modelDirectory: URL, tokenizer: any PromptTokenizer, family: (any ModelFamily)? = nil
    ) -> ImagePlaceholderGeometry? {
        let resolvedFamily = family ?? ModelFamilyRegistry.detect(in: modelDirectory)
        let configURL = modelDirectory.appendingPathComponent("config.json")
        let modelConfig =
            (try? Data(contentsOf: configURL))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let rule = resolvedFamily.imageSizeRule(in: modelDirectory)

        if let inklingRule = rule as? Inkling2ImageSizeRule, let modelConfig {
            let imageTokenId = (modelConfig["image_token_id"] as? NSNumber)?.intValue ?? 200_054
            return .inkling2(rule: inklingRule, imageTokenId: imageTokenId)
        }

        if let museRule = rule as? MuseGlimmerImageSizeRule, modelConfig?["vision_config"] is [String: Any] {
            let imageTokenId =
                (modelConfig?["image_token_id"] as? NSNumber)?.intValue ?? tokenizer.convertTokenToId("<|patch|>")
            if let imageTokenId, let startTokenId = tokenizer.convertTokenToId("<|image_start|>"),
                let endTokenId = tokenizer.convertTokenToId("<|image_end|>")
            {
                return .museGlimmer(
                    rule: museRule, imageTokenId: imageTokenId, startTokenId: startTokenId, endTokenId: endTokenId)
            }
        }

        if let qwenRule = rule as? QwenVLImageSizeRule,
            let imagePadId = tokenizer.convertTokenToId("<|image_pad|>")
        {
            return .qwen3VL(rule: qwenRule, imageTokenId: imagePadId)
        }

        if let gemma4Rule = rule as? Gemma4ImageSizeRule {
            let imageTokenId =
                (modelConfig?["image_token_id"] as? NSNumber)?.intValue
                ?? tokenizer.convertTokenToId("<|image|>")
                ?? tokenizer.convertTokenToId("<image_soft_token>")
            if let imageTokenId {
                return .gemma4(rule: gemma4Rule, imageTokenId: imageTokenId)
            }
        }

        if let gemmaFamily = resolvedFamily as? GemmaFamily, !gemmaFamily.isGemma4,
            modelConfig?["vision_config"] is [String: Any]
        {
            let tokensPerImage = (modelConfig?["mm_tokens_per_image"] as? NSNumber)?.intValue ?? 256
            let imageTokenId =
                (modelConfig?["image_token_index"] as? NSNumber)?.intValue
                ?? tokenizer.convertTokenToId("<image_soft_token>")
            if let imageTokenId {
                return .gemma3(tokensPerImage: tokensPerImage, imageTokenId: imageTokenId)
            }
        }

        // Generic fallback for any checkpoint shipping Qwen-style `preprocessor_config.json` with `<|image_pad|>`.
        let preprocessorURL = modelDirectory.appendingPathComponent("preprocessor_config.json")
        let processorURL = modelDirectory.appendingPathComponent("processor_config.json")
        if let processorData = (try? Data(contentsOf: preprocessorURL)) ?? (try? Data(contentsOf: processorURL)),
            let raw = (try? JSONSerialization.jsonObject(with: processorData)) as? [String: Any],
            let imagePadId = tokenizer.convertTokenToId("<|image_pad|>")
        {
            let config = (raw["image_processor"] as? [String: Any]) ?? raw
            if let patchSize = (config["patch_size"] as? NSNumber)?.intValue,
                let mergeSize = (config["merge_size"] as? NSNumber)?.intValue,
                patchSize > 0, mergeSize > 0
            {
                let size = config["size"] as? [String: Any]
                let minPixels =
                    (config["min_pixels"] as? NSNumber)?.intValue
                    ?? (size?["min_pixels"] as? NSNumber)?.intValue
                    ?? (size?["shortest_edge"] as? NSNumber)?.intValue
                    ?? (4 * 28 * 28)
                let maxPixels =
                    (config["max_pixels"] as? NSNumber)?.intValue
                    ?? (size?["max_pixels"] as? NSNumber)?.intValue
                    ?? (size?["longest_edge"] as? NSNumber)?.intValue
                    ?? (16_384 * 28 * 28)
                let factor = patchSize * mergeSize
                let defaultBudget = QwenVLImageSizeRule.defaultVisionTokenBudgetPixels(
                    factor: factor, ceiling: maxPixels)
                return .qwen3VL(
                    rule: QwenVLImageSizeRule(
                        patchSize: patchSize, mergeSize: mergeSize,
                        minPixels: minPixels, maxPixels: defaultBudget),
                    imageTokenId: imagePadId)
            }
        }
        return nil
    }

    /// The placeholder token ID repeated for each vision patch token.
    public var imageTokenId: Int {
        switch self {
        case .qwen3VL(_, let id), .inkling2(_, let id), .gemma4(_, let id), .gemma3(_, let id),
            .museGlimmer(_, let id, _, _):
            return id
        }
    }

    /// The tokens that the model expects directly before and after the vision tokens of each image. The template does not write them.
    private var markers: (start: [Int], end: [Int]) {
        if case .museGlimmer(_, _, let start, let end) = self { return ([start], [end]) }
        return ([], [])
    }

    /// How many tokens `expand` adds on each side of an image, outside its range.
    public var markerTokensPerSide: Int { markers.start.count }

    /// Computes how many expanded vision tokens one image of dimensions `width` by `height` takes.
    public func tokenCount(width: Int, height: Int) throws -> Int {
        switch self {
        case .qwen3VL(let rule, _):
            let target = try rule.targetSize(width: width, height: height)
            let gridHeight = target.height / rule.patchSize
            let gridWidth = target.width / rule.patchSize
            return (gridHeight * gridWidth) / (rule.mergeSize * rule.mergeSize)
        case .inkling2(let rule, _):
            guard width > 0, height > 0 else {
                throw APIError.invalidRequest("Could not prepare image input: The image is empty.")
            }
            let block = rule.patchSize * rule.mergeSize
            let rows = (height + block - 1) / block
            let columns = (width + block - 1) / block
            return rows * columns
        case .museGlimmer(let rule, _, _, _):
            let target = try rule.targetSize(width: width, height: height)
            let block = rule.patchSize * rule.mergeSize
            return (target.height / block) * (target.width / block)
        case .gemma4(let rule, _):
            let target = try rule.targetSize(width: width, height: height)
            let patchHeight = target.height / rule.patchSize
            let patchWidth = target.width / rule.patchSize
            return (patchHeight * patchWidth) / (rule.poolingKernelSize * rule.poolingKernelSize)
        case .gemma3(let tokensPerImage, _):
            guard width > 0, height > 0 else {
                throw APIError.invalidRequest("Could not prepare image input: The image is empty.")
            }
            return tokensPerImage
        }
    }

    /// Expands each image placeholder token in `baseTokens` according to the pixel dimensions of each image,
    /// without decoding pixels or building any MLX arrays. Each range covers the vision tokens of one image, without
    /// the marker tokens around them.
    public func expand(
        dimensions: [(width: Int, height: Int)], in baseTokens: [Int]
    ) throws -> (tokens: [Int], imageRanges: [Range<Int>]) {
        let counts = try dimensions.map { try tokenCount(width: $0.width, height: $0.height) }
        var expanded: [Int] = []
        expanded.reserveCapacity(baseTokens.count + counts.reduce(0, +))
        var ranges: [Range<Int>] = []
        var imageIndex = 0
        let padId = imageTokenId
        let markers = self.markers
        for token in baseTokens {
            guard token == padId else {
                expanded.append(token)
                continue
            }
            guard imageIndex < counts.count else {
                throw APIError.invalidRequest(
                    "Could not prepare image input: The prompt has more image tokens than images.")
            }
            expanded.append(contentsOf: markers.start)
            let start = expanded.count
            expanded.append(contentsOf: repeatElement(padId, count: counts[imageIndex]))
            ranges.append(start..<expanded.count)
            expanded.append(contentsOf: markers.end)
            imageIndex += 1
        }
        guard imageIndex == counts.count else {
            throw APIError.invalidRequest(
                "Could not prepare image input: The prompt has \(imageIndex) image tokens for \(counts.count) images.")
        }
        return (expanded, ranges)
    }

    /// Expands each image placeholder token in `baseTokens` from decoded `CIImage` extents.
    public func expand(images: [CIImage], in baseTokens: [Int]) throws -> (tokens: [Int], imageRanges: [Range<Int>]) {
        let dimensions = images.map { image -> (width: Int, height: Int) in
            let extent = image.extent.size
            return (width: Int(extent.width.rounded()), height: Int(extent.height.rounded()))
        }
        return try expand(dimensions: dimensions, in: baseTokens)
    }

    /// Pure-Swift mirror of `QwenVL.targetSize(height:width:factor:minPixels:maxPixels:)`.
    public static func qwenTargetSize(height: Int, width: Int, factor: Int, minPixels: Int, maxPixels: Int) throws -> (
        Int, Int
    ) {
        let rule = QwenVLImageSizeRule(patchSize: factor, mergeSize: 1, minPixels: minPixels, maxPixels: maxPixels)
        let target = try rule.targetSize(width: width, height: height)
        return (target.height, target.width)
    }
}

/// Pure-Swift container for validated images and pre-expansion tokens from the preparation queue.
/// `EngineActor` materializes MLX pixel tensors from this value inside the MLX serial executor.
public struct PendingPromptImages: Sendable, Equatable {
    public let images: [InlineImage]
    public let baseTokens: [Int]
    public let imageTokenId: Int

    /// Stores validated images, pre-expansion tokens, and the placeholder token ID until `EngineActor` materializes tensors.
    public init(images: [InlineImage], baseTokens: [Int], imageTokenId: Int = 0) {
        self.images = images
        self.baseTokens = baseTokens
        self.imageTokenId = imageTokenId
    }
}
