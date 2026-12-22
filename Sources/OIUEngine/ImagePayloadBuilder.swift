import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import OIUPrompt
import OIUProtocol

/// Holds preprocessed image MLX tensors for one prompt so `EnginePrefill` can slice only the
/// images that belong to each prefill segment (`start..<end`) without cutting through an image's
/// patch tokens.
///
/// Built and consumed exclusively inside `EngineActor` on the MLX serial executor, so it needs
/// no `@unchecked Sendable`.
final class PromptImagePayload {
    let imageRanges: [Range<Int>]
    let processedImage: LMInput.ProcessedImage
    let pixelRowCounts: [Int]

    /// Initializes a payload with the prompt's absolute token ranges for the prepared images.
    init(imageRanges: [Range<Int>], processedImage: LMInput.ProcessedImage, pixelRowCounts: [Int]) {
        self.imageRanges = imageRanges
        self.processedImage = processedImage
        self.pixelRowCounts = pixelRowCounts
    }

    /// Initializes a payload from a VLM processor's prepared image output covering the full prompt.
    convenience init(prepared: PreparedImagePrompt) {
        self.init(
            imageRanges: prepared.imageRanges,
            processedImage: prepared.processedImage,
            pixelRowCounts: prepared.pixelRowCounts)
    }

    /// Materializes MLX image tensors from `prompt.pendingImages` exclusively for images whose token
    /// ranges extend past `position` (`lease.reused`), using `preparer` inside `EngineActor`.
    ///
    /// Already-cached images before `position` are never passed to `preparer`, so a turn that adds
    /// one new screenshot to a ten-image conversation prepares only that one image.
    static func materialize(
        for prompt: RenderedPrompt, after position: Int = 0, using preparer: (any ImagePromptPreparing)?
    ) throws -> PromptImagePayload? {
        guard let pending = prompt.pendingImages else { return nil }
        let unreadIndices = prompt.imageRanges.indices.filter {
            $0 < pending.images.count && prompt.imageRanges[$0].upperBound > position
        }
        guard !unreadIndices.isEmpty else { return nil }
        guard let preparer else {
            throw APIError.invalidRequest("This model does not support image input.")
        }

        let unreadImages = try unreadIndices.map { try pending.images[$0].ciImage() }
        let unreadRanges = unreadIndices.map { prompt.imageRanges[$0] }
        let placeholderTokenId: Int
        if pending.imageTokenId != 0 {
            placeholderTokenId = pending.imageTokenId
        } else if let firstRange = unreadRanges.first, firstRange.lowerBound < prompt.tokens.count {
            placeholderTokenId = prompt.tokens[firstRange.lowerBound]
        } else {
            placeholderTokenId = 0
        }
        let syntheticTokens = Array(repeating: placeholderTokenId, count: unreadImages.count)
        let prepared: PreparedImagePrompt
        do {
            prepared = try preparer.prepareImages(unreadImages, in: syntheticTokens, processing: nil)
        } catch {
            throw APIError.invalidRequest("Could not prepare image input: \(error.localizedDescription)")
        }
        guard prepared.imageRanges.count == unreadRanges.count else {
            throw APIError.server("Prepared image count differed from planned prompt image count.")
        }
        for (preparedRange, plannedRange) in zip(prepared.imageRanges, unreadRanges) {
            if preparedRange.count != plannedRange.count {
                throw APIError.server("Prepared image ranges differed from planned prompt image ranges.")
            }
        }
        return PromptImagePayload(
            imageRanges: unreadRanges,
            processedImage: prepared.processedImage,
            pixelRowCounts: prepared.pixelRowCounts)
    }

    /// Returns a `ProcessedImage` containing only the images whose token ranges lie within `range`,
    /// or `nil` when `range` holds no images.
    func slice(in range: Range<Int>) -> LMInput.ProcessedImage? {
        var pixelSlices: [MLXArray] = []
        var selectedFrames: [THW] = []
        let allFrames = processedImage.frames ?? []
        var pixelOffset = 0
        for (index, tokenRange) in imageRanges.enumerated() {
            let rows = index < pixelRowCounts.count ? pixelRowCounts[index] : 0
            if tokenRange.lowerBound >= range.lowerBound, tokenRange.upperBound <= range.upperBound {
                pixelSlices.append(processedImage.pixels[pixelOffset..<(pixelOffset + rows)])
                if index < allFrames.count {
                    selectedFrames.append(allFrames[index])
                }
            }
            pixelOffset += rows
        }
        guard !pixelSlices.isEmpty else { return nil }
        let pixels = pixelSlices.count == 1 ? pixelSlices[0] : concatenated(pixelSlices, axis: 0)
        return LMInput.ProcessedImage(pixels: pixels, frames: selectedFrames.isEmpty ? nil : selectedFrames)
    }
}
