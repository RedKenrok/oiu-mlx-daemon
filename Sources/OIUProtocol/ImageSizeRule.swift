import Foundation

/// Resampling filter used when scaling an incoming image down to a model family's target size.
public enum ImageScaleFilter: String, Sendable, Equatable {
    /// Standard Core Image bicubic transform (`CIBicubicScaleTransform`), matching Qwen3VL and Gemma4 processors.
    case bicubic
    /// Catmull-Rom cubic transform (`CIBicubicScaleTransform` with B = 0 and C = 0.5), matching uio's `mediafile.Fit`.
    case catmullRom
    /// Lanczos transform (`CILanczosScaleTransform`), matching the Muse Glimmer processor.
    case lanczos
}

/// Public description of a model family's image sizing contract, advertised under `/v1/models` `capabilities.image_size`.
public struct ImageSizeDescriptor: Equatable, Sendable {
    public let patchSize: Int
    public let mergeSize: Int
    public let minPixels: Int?
    public let maxPixels: Int?
    public let maxEdge: Int?
    public let maxPatches: Int?

    /// Creates a descriptor summarizing a model family's image size limits for API clients.
    public init(
        patchSize: Int, mergeSize: Int, minPixels: Int? = nil, maxPixels: Int? = nil,
        maxEdge: Int? = nil, maxPatches: Int? = nil
    ) {
        self.patchSize = patchSize
        self.mergeSize = mergeSize
        self.minPixels = minPixels
        self.maxPixels = maxPixels
        self.maxEdge = maxEdge
        self.maxPatches = maxPatches
    }

    /// Encodes this descriptor as an ordered JSON object for `/v1/models`.
    public var orderedJSON: OrderedJSON {
        var object = OrderedObject()
        object["patch_size"] = .int(patchSize)
        object["merge_size"] = .int(mergeSize)
        if let minPixels { object["min_pixels"] = .int(minPixels) }
        if let maxPixels { object["max_pixels"] = .int(maxPixels) }
        if let maxEdge { object["max_edge"] = .int(maxEdge) }
        if let maxPatches { object["max_patches"] = .int(maxPatches) }
        return .object(object)
    }
}

/// Computes the pixel dimensions a vision model reads for an incoming image, and selects the filter
/// used when scaling down on arrival.
public protocol ImageSizeRule: Sendable {
    /// Short identifier for logging and diagnostics.
    var ruleName: String { get }
    /// Resampling filter used when shrinking an image on arrival.
    var scaleFilter: ImageScaleFilter { get }
    /// Public `/v1/models` `capabilities.image_size` descriptor, or nil for the generic fallback rule.
    var capabilityDescriptor: ImageSizeDescriptor? { get }

    /// Computes the target pixel dimensions the model reads for an image of `width` by `height`.
    func targetSize(width: Int, height: Int) throws -> (width: Int, height: Int)
}

extension ImageSizeRule {
    /// Computes the size to scale an incoming image down to on arrival.
    ///
    /// No rule enlarges an image on arrival: when the model's target size would enlarge either side,
    /// the original dimensions stay untouched so the model's own processor handles upscaling if needed.
    public func arrivalSize(width: Int, height: Int) throws -> (width: Int, height: Int) {
        let target = try targetSize(width: width, height: height)
        if target.width > width || target.height > height {
            return (width, height)
        }
        return target
    }
}

/// Fallback image scaling rule shared verbatim with uio (`internal/mediafile/fit.go`).
///
/// Families without a dedicated rule use `FallbackImageSizeRule.claudeHigh` so images already scaled
/// by uio pass through untouched and images from other clients arrive with the same dimensions.
public struct FallbackImageSizeRule: ImageSizeRule, Equatable, Sendable {
    public let ruleName: String
    public let patch: Int
    public let maxEdge: Int
    public let budget: Int
    public let tokensPerPatchNumerator: Int
    public let tokensPerPatchDenominator: Int

    /// Creates a patch-budget resize rule matching uio's `mediafile.Rule`.
    public init(
        ruleName: String, patch: Int, maxEdge: Int, budget: Int,
        tokensPerPatchNumerator: Int, tokensPerPatchDenominator: Int
    ) {
        self.ruleName = ruleName
        self.patch = patch
        self.maxEdge = maxEdge
        self.budget = budget
        self.tokensPerPatchNumerator = tokensPerPatchNumerator
        self.tokensPerPatchDenominator = tokensPerPatchDenominator
    }

    /// Default fallback rule matching uio's `claude-high` rule: 28 px patches, max side 2,576 px, max 4,784 patches.
    public static let claudeHigh = FallbackImageSizeRule(
        ruleName: "claude-high", patch: 28, maxEdge: 2_576, budget: 4_784,
        tokensPerPatchNumerator: 1, tokensPerPatchDenominator: 1)

    /// Standard Claude rule matching uio's `claude-standard` entry for cross-project table parity tests.
    public static let claudeStandard = FallbackImageSizeRule(
        ruleName: "claude-standard", patch: 28, maxEdge: 1_568, budget: 1_568,
        tokensPerPatchNumerator: 1, tokensPerPatchDenominator: 1)

    /// OpenAI high-detail rule matching uio's `openai-high` entry for cross-project table parity tests.
    public static let openAIHigh = FallbackImageSizeRule(
        ruleName: "openai-high", patch: 32, maxEdge: 2_048, budget: 2_500,
        tokensPerPatchNumerator: 6, tokensPerPatchDenominator: 5)

    /// OpenAI patch-budget rule matching uio's `openai-patches` entry for cross-project table parity tests.
    public static let openAIPatches = FallbackImageSizeRule(
        ruleName: "openai-patches", patch: 32, maxEdge: 65_535, budget: 2_500,
        tokensPerPatchNumerator: 6, tokensPerPatchDenominator: 5)

    /// Catmull-Rom keeps small text in screenshots sharp when shrinking by more than half.
    public var scaleFilter: ImageScaleFilter { .catmullRom }

    /// The fallback rule is not a model-specific contract, so `/v1/models` omits `capabilities.image_size`.
    public var capabilityDescriptor: ImageSizeDescriptor? { nil }

    /// Computes the resized dimensions without ever enlarging an image that already fits.
    public func size(width: Int, height: Int) -> (width: Int, height: Int) {
        if width <= 0 || height <= 0 {
            return (max(width, 1), max(height, 1))
        }
        if patch == 28 {
            return claudeSize(width: width, height: height)
        }
        return openAISize(width: width, height: height)
    }

    /// Implements `ImageSizeRule.targetSize(width:height:)`.
    public func targetSize(width: Int, height: Int) throws -> (width: Int, height: Int) {
        size(width: width, height: height)
    }

    /// Computes the patch-token cost after scaling, matching uio's `Rule.Tokens`.
    public func tokens(width: Int, height: Int) -> Int64 {
        let fitted = size(width: width, height: height)
        let patches = Int64(Self.ceilDivide(fitted.width, patch) * Self.ceilDivide(fitted.height, patch))
        let numerator = Int64(tokensPerPatchNumerator)
        let denominator = Int64(tokensPerPatchDenominator)
        return (patches * numerator + denominator - 1) / denominator
    }

    /// Binary search along the long edge with half-to-even rounding on the short edge, matching uio's `claudeSize`.
    private func claudeSize(width: Int, height: Int) -> (width: Int, height: Int) {
        func fits(_ candidateWidth: Int, _ candidateHeight: Int) -> Bool {
            let patchWidth = Self.ceilDivide(candidateWidth, patch)
            let patchHeight = Self.ceilDivide(candidateHeight, patch)
            return patchWidth * patch <= maxEdge
                && patchHeight * patch <= maxEdge
                && patchWidth * patchHeight <= budget
        }
        if fits(width, height) {
            return (width, height)
        }
        if height > width {
            let transposed = claudeSize(width: height, height: width)
            return (transposed.height, transposed.width)
        }
        let aspect = Double(width) / Double(height)
        var low = 1
        var high = width
        while low + 1 < high {
            let middle = (low + high) / 2
            let shortSide = max(Int((Double(middle) / aspect).rounded(.toNearestOrEven)), 1)
            if fits(middle, shortSide) {
                low = middle
            } else {
                high = middle
            }
        }
        let finalShort = max(Int((Double(low) / aspect).rounded(.toNearestOrEven)), 1)
        return (low, finalShort)
    }

    /// Patch-based resize matching uio's `openAISize`.
    private func openAISize(width: Int, height: Int) -> (width: Int, height: Int) {
        var scaledWidth = max(Double(width), 1)
        var scaledHeight = max(Double(height), 1)
        let longSide = max(scaledWidth, scaledHeight)
        if longSide > Double(maxEdge) {
            scaledWidth = max((scaledWidth * Double(maxEdge) / longSide).rounded(.toNearestOrAwayFromZero), 1)
            scaledHeight = max((scaledHeight * Double(maxEdge) / longSide).rounded(.toNearestOrAwayFromZero), 1)
        }
        let patchSize = Double(patch)
        if ceil(scaledWidth / patchSize) * ceil(scaledHeight / patchSize) <= Double(budget) {
            return (max(Int(scaledWidth), 1), max(Int(scaledHeight), 1))
        }
        var shrink = (patchSize * patchSize * Double(budget) / (scaledWidth * scaledHeight)).squareRoot()
        let widthFactor = floor(scaledWidth * shrink / patchSize) / (scaledWidth * shrink / patchSize)
        let heightFactor = floor(scaledHeight * shrink / patchSize) / (scaledHeight * shrink / patchSize)
        if widthFactor > 0 && heightFactor > 0 {
            shrink *= min(widthFactor, heightFactor)
        }
        return (max(Int(floor(scaledWidth * shrink)), 1), max(Int(floor(scaledHeight * shrink)), 1))
    }

    /// Integer ceiling division matching uio's `ceilDivide`.
    private static func ceilDivide(_ value: Int, _ divisor: Int) -> Int {
        (value + divisor - 1) / divisor
    }
}

/// Image size rule for Qwen3-VL, Qwen3.5, Qwen3.8, and Qwen4 (`Qwen3VLProcessor`).
public struct QwenVLImageSizeRule: ImageSizeRule, Equatable, Sendable {
    public let patchSize: Int
    public let mergeSize: Int
    public let minPixels: Int
    public let maxPixels: Int

    /// Creates a Qwen3-VL smart-resize rule with the checkpoint's patch, merge, and pixel bounds.
    public init(patchSize: Int, mergeSize: Int, minPixels: Int, maxPixels: Int) {
        self.patchSize = patchSize
        self.mergeSize = mergeSize
        self.minPixels = minPixels
        self.maxPixels = maxPixels
    }

    public var ruleName: String { "qwen3_vl" }
    public var scaleFilter: ImageScaleFilter { .bicubic }

    public var capabilityDescriptor: ImageSizeDescriptor? {
        ImageSizeDescriptor(
            patchSize: patchSize, mergeSize: mergeSize, minPixels: minPixels, maxPixels: maxPixels)
    }

    /// Mirrors `Qwen3VLProcessor.defaultVisionTokenBudgetPixels(factor:ceiling:)`.
    public static func defaultVisionTokenBudgetPixels(factor: Int, ceiling: Int) -> Int {
        let (squared, squaredOverflow) = factor.multipliedReportingOverflow(by: factor)
        guard !squaredOverflow else { return ceiling }
        let (budget, budgetOverflow) = squared.multipliedReportingOverflow(by: 1_280)
        guard !budgetOverflow else { return ceiling }
        return min(ceiling, budget)
    }

    /// Pure-Swift mirror of `QwenVL.targetSize(height:width:factor:minPixels:maxPixels:)`.
    public func targetSize(width: Int, height: Int) throws -> (width: Int, height: Int) {
        let factor = patchSize * mergeSize
        if height < factor {
            throw APIError.invalidRequest("Could not prepare image input: Height \(height) is smaller than \(factor).")
        }
        if width < factor {
            throw APIError.invalidRequest("Could not prepare image input: Width \(width) is smaller than \(factor).")
        }
        if Double(max(height, width)) / Double(min(height, width)) > 200 {
            throw APIError.invalidRequest("Could not prepare image input: Image aspect ratio exceeds 200:1.")
        }
        func roundToFactor(_ value: Int) -> Int {
            Int((Double(value) / Double(factor)).rounded(.toNearestOrEven)) * factor
        }
        var targetHeight = max(factor, roundToFactor(height))
        var targetWidth = max(factor, roundToFactor(width))
        if targetHeight * targetWidth > maxPixels {
            let beta = (Double(height * width) / Double(maxPixels)).squareRoot()
            targetHeight = max(factor, Int(floor(Double(height) / beta / Double(factor))) * factor)
            targetWidth = max(factor, Int(floor(Double(width) / beta / Double(factor))) * factor)
        } else if targetHeight * targetWidth < minPixels {
            let beta = (Double(minPixels) / Double(height * width)).squareRoot()
            targetHeight = Int(ceil(Double(height) * beta / Double(factor))) * factor
            targetWidth = Int(ceil(Double(width) * beta / Double(factor))) * factor
        }
        targetHeight = (targetHeight / factor) * factor
        targetWidth = (targetWidth / factor) * factor
        guard targetHeight > 0, targetWidth > 0 else {
            throw APIError.invalidRequest("Could not prepare image input: Invalid target dimensions.")
        }
        return (width: targetWidth, height: targetHeight)
    }
}

/// Image size rule for Inkling 2 (`Inkling2Processor`), which reads native merge blocks without downscaling below its patch budget.
public struct Inkling2ImageSizeRule: ImageSizeRule, Equatable, Sendable {
    public let patchSize: Int
    public let mergeSize: Int

    /// Creates an Inkling 2 image rule from `native_patch_size` and `adapter_merge_size`.
    public init(patchSize: Int = 20, mergeSize: Int = 2) {
        self.patchSize = patchSize
        self.mergeSize = mergeSize
    }

    public var ruleName: String { "inkling2" }
    public var scaleFilter: ImageScaleFilter { .catmullRom }

    public var capabilityDescriptor: ImageSizeDescriptor? {
        ImageSizeDescriptor(patchSize: patchSize, mergeSize: mergeSize)
    }

    /// Inkling 2 reads native resolution directly; only images above uio's fallback budget are shrunk on arrival.
    public func targetSize(width: Int, height: Int) throws -> (width: Int, height: Int) {
        guard width > 0, height > 0 else {
            throw APIError.invalidRequest("Could not prepare image input: The image is empty.")
        }
        return FallbackImageSizeRule.claudeHigh.size(width: width, height: height)
    }
}

/// Image size rule for Muse Glimmer (`MuseGlimmerProcessor`), which picks the grid of merged patches closest to the image's shape.
public struct MuseGlimmerImageSizeRule: ImageSizeRule, Equatable, Sendable {
    public let patchSize: Int
    public let mergeSize: Int
    public let maxImageTokens: Int

    /// Creates a Muse Glimmer image rule from the checkpoint's patch size, merge size and token limit.
    public init(patchSize: Int = 14, mergeSize: Int = 2, maxImageTokens: Int = 4_096) {
        self.patchSize = patchSize
        self.mergeSize = mergeSize
        self.maxImageTokens = maxImageTokens
    }

    public var ruleName: String { "muse_glimmer" }
    public var scaleFilter: ImageScaleFilter { .lanczos }

    /// The width and height in pixels of the area that one token covers.
    private var blockSize: Int { patchSize * mergeSize }

    public var capabilityDescriptor: ImageSizeDescriptor? {
        ImageSizeDescriptor(
            patchSize: patchSize, mergeSize: mergeSize, maxPixels: maxImageTokens * blockSize * blockSize)
    }

    /// Port of `museSmartResize` in `MLXVLM/Models/MuseGlimmer.swift`. It keeps `Float` and the order of the candidates, because a tie decided differently would change the token count.
    public func targetSize(width: Int, height: Int) throws -> (width: Int, height: Int) {
        guard width > 0, height > 0 else {
            throw APIError.invalidRequest("Could not prepare image input: The image is empty.")
        }
        var idealRows = Float(height) / Float(blockSize)
        var idealColumns = Float(width) / Float(blockSize)
        let ratio = idealColumns / idealRows
        if idealRows * idealColumns > Float(maxImageTokens) {
            idealRows = (Float(maxImageTokens) / ratio).squareRoot()
            idealColumns = idealRows * ratio
        }

        let rowOptions = Set([Int(idealRows.rounded(.down)), Int(idealRows.rounded(.up))]).sorted()
        let columnOptions = Set([Int(idealColumns.rounded(.down)), Int(idealColumns.rounded(.up))]).sorted()
        let candidates = rowOptions.flatMap { rows in columnOptions.map { (rows: rows, columns: $0) } }
            .filter { $0.rows >= 1 && $0.columns >= 1 && $0.rows * $0.columns <= maxImageTokens }
        let sourceRatio = Float(height) / Float(width)
        /// How far the shape of a grid is from the shape of the image.
        func distance(_ grid: (rows: Int, columns: Int)) -> Float {
            abs(Float(grid.rows) / Float(grid.columns) - sourceRatio)
        }
        let best =
            candidates.min { distance($0) < distance($1) }
            ?? (
                rows: max(1, Int(idealRows.rounded(.toNearestOrEven))),
                columns: max(1, Int(idealColumns.rounded(.toNearestOrEven)))
            )
        return (width: best.columns * blockSize, height: best.rows * blockSize)
    }
}

/// Image size rule for Gemma 4 (`Gemma4ProcessorConfiguration.aspectPreservingTargetSize`).
public struct Gemma4ImageSizeRule: ImageSizeRule, Equatable, Sendable {
    public let patchSize: Int
    public let poolingKernelSize: Int
    public let maxSoftTokens: Int

    /// Creates a Gemma 4 aspect-ratio-preserving image size rule.
    public init(patchSize: Int = 16, poolingKernelSize: Int = 3, maxSoftTokens: Int = 280) {
        self.patchSize = patchSize
        self.poolingKernelSize = poolingKernelSize
        self.maxSoftTokens = maxSoftTokens
    }

    public var ruleName: String { "gemma4" }
    public var scaleFilter: ImageScaleFilter { .bicubic }

    public var capabilityDescriptor: ImageSizeDescriptor? {
        let kernelArea = poolingKernelSize * poolingKernelSize
        let maxPatches = maxSoftTokens * kernelArea
        let maxPixels = maxPatches * patchSize * patchSize
        return ImageSizeDescriptor(
            patchSize: patchSize, mergeSize: poolingKernelSize,
            maxPixels: maxPixels, maxPatches: maxPatches)
    }

    /// Port of `Gemma4ProcessorConfiguration.aspectPreservingTargetSize(for:maxSoftTokens:patchSize:poolingKernelSize:)`.
    public func targetSize(width: Int, height: Int) throws -> (width: Int, height: Int) {
        guard width > 0, height > 0 else {
            throw APIError.invalidRequest("Could not prepare image input: The image is empty.")
        }
        let kernelArea = poolingKernelSize * poolingKernelSize
        let maxPatches = maxSoftTokens * kernelArea
        let sideMultiple = poolingKernelSize * patchSize
        let sourceHeight = Double(height)
        let sourceWidth = Double(width)

        let targetPixels = Double(maxPatches * patchSize * patchSize)
        let factor = (targetPixels / max(sourceHeight * sourceWidth, 1)).squareRoot()
        var targetHeight = Int((factor * sourceHeight / Double(sideMultiple)).rounded(.down))
        var targetWidth = Int((factor * sourceWidth / Double(sideMultiple)).rounded(.down))

        if targetHeight == 0 {
            targetHeight = 1
            targetWidth = max(min(Int((sourceWidth / max(sourceHeight, 1)).rounded(.down)), maxSoftTokens), 1)
        } else if targetWidth == 0 {
            targetWidth = 1
            targetHeight = max(min(Int((sourceHeight / max(sourceWidth, 1)).rounded(.down)), maxSoftTokens), 1)
        }
        return (width: targetWidth * sideMultiple, height: targetHeight * sideMultiple)
    }
}
