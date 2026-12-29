import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import MLX
import MLXLMCommon
import MLXVLM
import Testing
import UniformTypeIdentifiers

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// Tests for the cost of preparing images:
/// uio's `fit_test.go` size table parity, header-only PNG decompression bomb refusal before full decode,
/// arrival-time downscaling dropping raw bytes while preserving original SHA-256 cache keys,
/// Qwen3VL pixel parity between scaled and original images, and preparing only unread images on cached turns.
struct ImageCostTests {
    /// Minimal `PromptTokenizer` mapping `<|image_pad|>` to token 99 and characters to small IDs.
    private struct SimpleImageTokenizer: PromptTokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            var tokens: [Int] = []
            var cursor = text[...]
            while !cursor.isEmpty {
                if cursor.hasPrefix("<|image_pad|>") {
                    tokens.append(99)
                    cursor = cursor.dropFirst("<|image_pad|>".count)
                } else {
                    let scalar = cursor.removeFirst().unicodeScalars.first?.value ?? 1
                    tokens.append(Int(scalar % 90) + 1)
                }
            }
            return tokens
        }

        func convertTokenToId(_ token: String) -> Int? {
            token == "<|image_pad|>" ? 99 : nil
        }

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
    }

    /// Minimal `MLXLMCommon.Tokenizer` for testing `Qwen3VLProcessor.prepareImages` pixel parity.
    private struct MinimalMLXTokenizer: MLXLMCommon.Tokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [1] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { token == "<|image_pad|>" ? 99 : nil }
        func convertIdToToken(_ id: Int) -> String? { id == 99 ? "<|image_pad|>" : nil }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [1] }
    }

    /// Spy `ImagePromptPreparing` that records how many images were passed to `prepareImages`.
    private final class CountingImagePreparer: ImagePromptPreparing, @unchecked Sendable {
        var preparedCounts: [Int] = []
        let tokensPerImage: Int
        let imageTokenId: Int

        /// Creates a spy preparer expanding each placeholder token to `tokensPerImage` tokens.
        init(tokensPerImage: Int, imageTokenId: Int) {
            self.tokensPerImage = tokensPerImage
            self.imageTokenId = imageTokenId
        }

        func prepareImages(
            _ images: [CIImage], in tokens: [Int], processing: UserInput.Processing?
        ) throws -> PreparedImagePrompt {
            preparedCounts.append(images.count)
            var expanded: [Int] = []
            var ranges: [Range<Int>] = []
            var imageIndex = 0
            for token in tokens {
                guard token == imageTokenId else {
                    expanded.append(token)
                    continue
                }
                let start = expanded.count
                expanded.append(contentsOf: repeatElement(imageTokenId, count: tokensPerImage))
                ranges.append(start..<expanded.count)
                imageIndex += 1
            }
            let pixelRowCounts = Array(repeating: tokensPerImage, count: images.count)
            let pixels = MLXArray.zeros([max(1, images.count * tokensPerImage), 4], type: Float32.self)
            let frames = Array(repeating: THW(1, 2, 2), count: images.count)
            return PreparedImagePrompt(
                tokens: expanded,
                imageRanges: ranges,
                processedImage: LMInput.ProcessedImage(pixels: pixels, frames: frames),
                pixelRowCounts: pixelRowCounts)
        }
    }

    /// Verbatim port of uio's `internal/mediafile/fit_test.go` `TestRuleSizes` table, plus
    /// extreme aspect ratios and idempotence (an image uio already scaled passes through unchanged).
    @Test func fallbackRuleMatchesUIOTestTableVerbatim() throws {
        let cases: [(FallbackImageSizeRule, Int, Int, Int, Int, Int64)] = [
            (.claudeStandard, 1_075, 1_520, 924, 1_307, 1_551),
            (.claudeStandard, 1_920, 1_080, 1_456, 819, 1_560),
            (.claudeStandard, 2_000, 1_500, 1_270, 952, 1_564),
            (.claudeHigh, 1_920, 1_080, 1_920, 1_080, 2_691),
            (.claudeHigh, 3_840, 2_160, 2_576, 1_449, 4_784),
            (.claudeHigh, 2_000, 1_500, 2_000, 1_500, 3_888),
            (.claudeHigh, 2_880, 2_160, 2_212, 1_659, 4_740),
            (.openAIHigh, 1_024, 1_024, 1_024, 1_024, 1_229),
            (.openAIHigh, 2_048, 2_048, 1_600, 1_600, 3_000),
            (.openAIHigh, 4_096, 512, 2_048, 256, 615),
            (.openAIPatches, 4_096, 512, 4_096, 512, 2_458),
            (.openAIPatches, 3_000, 3_000, 1_600, 1_600, 3_000),
            (.openAIPatches, 5_120, 2_880, 2_104, 1_184, 2_931),
        ]
        for (rule, width, height, expectedWidth, expectedHeight, expectedTokens) in cases {
            let fitted = rule.size(width: width, height: height)
            #expect(fitted.width == expectedWidth)
            #expect(fitted.height == expectedHeight)
            #expect(rule.tokens(width: width, height: height) == expectedTokens)
            // Idempotence: an image uio has already scaled passes through unchanged.
            let secondPass = rule.size(width: fitted.width, height: fitted.height)
            #expect(secondPass.width == fitted.width)
            #expect(secondPass.height == fitted.height)
        }
        // Extreme aspect ratios clamp to at least 1 pixel on both sides.
        for (width, height) in [(5_000, 1), (1, 5_000)] {
            let fitted = FallbackImageSizeRule.claudeHigh.size(width: width, height: height)
            #expect(fitted.width >= 1 && fitted.height >= 1)
            #expect(FallbackImageSizeRule.claudeHigh.tokens(width: width, height: height) > 0)
        }
    }

    /// A tiny 1 KB PNG whose IHDR header claims 20,000 x 20,000 pixels is refused before full decode,
    /// and multi-image requests exceeding the 128 MP total pixel budget are also refused with HTTP 400.
    @Test func refusesPNGDecompressionBombAndRequestPixelOverflowBeforeFullDecode() throws {
        // Construct a valid PNG signature + IHDR chunk claiming 20,000 x 20,000 pixels (under 100 bytes).
        let bombPNG = Self.makeHeaderOnlyPNG(width: 20_000, height: 20_000)
        #expect(bombPNG.count < 1_024)
        let sideError = #expect(throws: APIError.self) {
            _ = try InlineImage.fromBytes(bombPNG, mediaType: "image/png")
        }
        #expect(sideError?.status == 400)
        #expect(sideError?.message.contains("8000") == true)

        // Eight 4,096 x 4,096 images (16.77 MP each -> 134.2 MP total > 128 MP) fail the request pixel budget.
        let largePNG = try Self.makeSolidPNG(width: 4_096, height: 4_096)
        let image = try InlineImage.fromBytes(largePNG, mediaType: "image/png")
        #expect(throws: APIError.self) {
            try InlineImage.validateRequestPixelBudget(Array(repeating: image, count: 8))
        }
        // Seven 4,096 x 4,096 images (117.4 MP <= 128 MP) fit within the budget.
        try InlineImage.validateRequestPixelBudget(Array(repeating: image, count: 7))
    }

    /// Scaling an image down on arrival with `QwenVLImageSizeRule` drops the raw encoded bytes,
    /// preserves the original bytes' SHA-256 cache key, and produces pixel tensors matching
    /// `Qwen3VLProcessor.prepareImages` run directly on the original unscaled image.
    @Test func qwenScaledImageDropsRawBytesKeepsHashAndMatchesProcessorPixels() throws {
        let originalPNG = try Self.makeGradientPNG(width: 1_280, height: 960)
        let original = try InlineImage.fromBytes(originalPNG, mediaType: "image/png")
        #expect(original.hasRawBytes)

        let rule = QwenVLImageSizeRule(
            patchSize: 16, mergeSize: 2, minPixels: 4 * 32 * 32, maxPixels: 64 * 32 * 32)
        let scaled = try original.prepareScaled(using: rule)
        #expect(!scaled.hasRawBytes)
        #expect(scaled.sha256 == original.sha256)
        #expect(scaled.cacheKey(patchIndex: 0) == original.cacheKey(patchIndex: 0))
        #expect(scaled.width < original.originalWidth)
        #expect(scaled.height < original.originalHeight)

        let config = try JSONDecoder().decode(
            Qwen3VLProcessorConfiguration.self,
            from: Data(
                #"{"patch_size":16,"merge_size":2,"temporal_patch_size":2,"image_processor_type":"Qwen2VLImageProcessor","min_pixels":4096,"max_pixels":65536,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}"#
                    .utf8))
        let processor = Qwen3VLProcessor(config, tokenizer: MinimalMLXTokenizer())
        let fromOriginal = try processor.prepareImages([try original.ciImage()], in: [99], processing: nil)
        let fromScaled = try processor.prepareImages([try scaled.ciImage()], in: [99], processing: nil)

        #expect(fromScaled.tokens == fromOriginal.tokens)
        #expect(fromScaled.imageRanges == fromOriginal.imageRanges)
        #expect(
            fromScaled.processedImage.frames?.map { [$0.t, $0.h, $0.w] }
                == fromOriginal.processedImage.frames?.map { [$0.t, $0.h, $0.w] })
        #expect(fromScaled.processedImage.pixels.shape == fromOriginal.processedImage.pixels.shape)
        let absDifference = abs(fromScaled.processedImage.pixels - fromOriginal.processedImage.pixels)
        let meanDifference = absDifference.mean().item(Float.self)
        let maxDifference = absDifference.max().item(Float.self)
        // 8-bit sRGB storage plus the processor's 1x bicubic pass stay tightly aligned across the image.
        #expect(meanDifference < 0.005)
        #expect(maxDifference < 0.06)
    }

    /// An image that is scaled when the model reads it has the size and the pixels of one that is scaled on arrival.
    @Test func imageScaledWhenReadHasTheSamePixels() throws {
        let upright = try Self.makeGradientPNG(width: 1_280, height: 960)
        let turned = try Self.rotated(upright)
        let rule = QwenVLImageSizeRule(
            patchSize: 16, mergeSize: 2, minPixels: 4 * 32 * 32, maxPixels: 64 * 32 * 32)
        for (data, isTurned) in [(upright, false), (turned, true)] {
            let sizes = ScaledImageSizes()
            let scaled = try sizes.prepare(InlineImage.fromBytes(data, mediaType: "image/png"), using: rule)
            #expect(!scaled.hasRawBytes)
            #expect((scaled.height > scaled.width) == isTurned)
            // Clients can name another type for the same bytes.
            let known = try sizes.prepare(InlineImage.fromBytes(data, mediaType: "image/jpeg"), using: rule)
            #expect(known.hasRawBytes)
            #expect(known.width == scaled.width && known.height == scaled.height)
            let expected = try #require(try scaled.ciImage().cgImage?.dataProvider?.data as Data?)
            let found = try #require(try known.ciImage().cgImage?.dataProvider?.data as Data?)
            #expect(found == expected)
        }
    }

    /// An image that could not be prepared is refused every time.
    @Test func refusesAFailedImageEveryTime() throws {
        /// A rule that refuses every image.
        struct RefusingRule: ImageSizeRule {
            let ruleName = "refusing"
            let scaleFilter = ImageScaleFilter.bicubic
            let capabilityDescriptor: ImageSizeDescriptor? = nil

            /// Throws for every size.
            func targetSize(width: Int, height: Int) throws -> (width: Int, height: Int) {
                throw APIError.invalidRequest("refused")
            }
        }
        let sizes = ScaledImageSizes()
        let image = try InlineImage.fromBytes(
            try Self.makeGradientPNG(width: 64, height: 64), mediaType: "image/png")
        for _ in 0..<2 {
            #expect(throws: APIError.self) { _ = try sizes.prepare(image, using: RefusingRule()) }
        }
    }

    /// The same PNG, with a note in the file that viewers must turn it by 90 degrees.
    private static func rotated(_ png: Data) throws -> Data {
        let source = try #require(CGImageSourceCreateWithData(png as CFData, nil))
        let image = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        let output = NSMutableData()
        let destination = try #require(
            CGImageDestinationCreateWithData(output, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, [kCGImagePropertyOrientation: 6] as CFDictionary)
        CGImageDestinationFinalize(destination)
        return output as Data
    }

    /// In a ten-image conversation where the first nine images are already inside `lease.reused`,
    /// `PromptImagePayload.materialize` passes ONLY the one unread image to `ImagePromptPreparing`.
    @Test func preparesOnlyUnreadImageInTenImageConversation() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-imgcost-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3_5","vision_config":{}}"#.utf8)
            .write(to: directory.appendingPathComponent("config.json"))
        try Data(#"{"patch_size":16,"merge_size":2,"min_pixels":4096,"max_pixels":1310720}"#.utf8)
            .write(to: directory.appendingPathComponent("preprocessor_config.json"))
        let template =
            "{%- for message in messages %}{%- for part in message.content %}{%- if part.type == 'image' %}<|image_pad|>{%- else %}{{ part.text }}{%- endif %}{%- endfor %}\n{%- endfor %}"
        try Data(template.utf8).write(to: directory.appendingPathComponent("chat_template.jinja"))

        let renderer = try PromptRenderer(
            modelDirectory: directory, tokenizer: SimpleImageTokenizer(), modelName: "QwenVLTest")
        let png = try Self.makeGradientPNG(width: 64, height: 64)
        let base64 = png.base64EncodedString()
        let contentParts = (0..<10).map { index -> OrderedJSON in
            .object([
                "type": "image_url",
                "image_url": .object(["url": .string("data:image/png;base64,\(base64)")]),
            ])
        }
        let body: OrderedJSON = .object([
            "model": "QwenVLTest",
            "messages": .array([
                .object(["role": "user", "content": .array(contentParts)])
            ]),
        ])
        let request = try ChatRequest.parse(body)
        let prompt = try renderer.render(request)
        #expect(prompt.imageRanges.count == 10)
        // The first image is scaled at once. The others have the same bytes, so only their size is needed.
        #expect(prompt.pendingImages?.images.map(\.hasRawBytes) == [false] + Array(repeating: true, count: 9))
        // The next turn decodes nothing, and gives the same prompt.
        let nextTurn = try renderer.render(request)
        #expect(nextTurn.pendingImages?.images.allSatisfy(\.hasRawBytes) == true)
        #expect(nextTurn.tokens == prompt.tokens)
        #expect(nextTurn.cacheKeys == prompt.cacheKeys)
        #expect(nextTurn.imageRanges == prompt.imageRanges)

        // Reuse covers the first 9 images completely; only the 10th image starts at/after reusedPosition.
        let reusedPosition = prompt.imageRanges[8].upperBound
        let tokensPerImage = prompt.imageRanges[0].count
        let spy = CountingImagePreparer(tokensPerImage: tokensPerImage, imageTokenId: 99)
        let payload = try PromptImagePayload.materialize(for: prompt, after: reusedPosition, using: spy)
        #expect(spy.preparedCounts == [1])
        #expect(payload?.imageRanges == [prompt.imageRanges[9]])
        #expect(payload?.slice(in: reusedPosition..<prompt.tokens.count) != nil)
        #expect(payload?.slice(in: 0..<reusedPosition) == nil)

        // When reuse covers all 10 images, zero images are prepared.
        let fullPayload = try PromptImagePayload.materialize(
            for: prompt, after: prompt.imageRanges[9].upperBound, using: spy)
        #expect(fullPayload == nil)
        #expect(spy.preparedCounts == [1])
    }

    /// Builds a compact solid-color PNG of `width` by `height` (fast to encode and tiny on disk).
    private static func makeSolidPNG(width: Int, height: Int) throws -> Data {
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let pixels = Data(repeating: 0x80, count: width * height * 4)
        let provider = CGDataProvider(data: pixels as CFData)!
        let image = CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        let mutableData = NSMutableData()
        let destination = CGImageDestinationCreateWithData(
            mutableData, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(destination, image, nil)
        CGImageDestinationFinalize(destination)
        return mutableData as Data
    }

    /// Builds a valid PNG file containing a smooth RGB gradient of `width` by `height`.
    private static func makeGradientPNG(width: Int, height: Int) throws -> Data {
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        var pixels = [UInt8](repeating: 255, count: width * height * 4)
        for row in 0..<height {
            for column in 0..<width {
                let offset = (row * width + column) * 4
                pixels[offset] = UInt8((column * 255) / max(width - 1, 1))
                pixels[offset + 1] = UInt8((row * 255) / max(height - 1, 1))
                pixels[offset + 2] = UInt8(((column + row) * 255) / max(width + height - 2, 1))
                pixels[offset + 3] = 255
            }
        }
        let data = Data(pixels)
        let provider = CGDataProvider(data: data as CFData)!
        let image = CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        let mutableData = NSMutableData()
        let destination = CGImageDestinationCreateWithData(
            mutableData, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(destination, image, nil)
        CGImageDestinationFinalize(destination)
        return mutableData as Data
    }

    /// Builds a tiny (<100 byte) PNG header declaring arbitrary `(width, height)` dimensions without pixel data.
    private static func makeHeaderOnlyPNG(width: Int, height: Int) -> Data {
        func appendBigEndian(_ value: UInt32, to data: inout Data) {
            var big = value.bigEndian
            withUnsafeBytes(of: &big) { data.append(contentsOf: $0) }
        }
        func crc32(_ bytes: Data) -> UInt32 {
            var crc: UInt32 = 0xFFFF_FFFF
            for byte in bytes {
                crc ^= UInt32(byte)
                for _ in 0..<8 {
                    crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB8_8320 : (crc >> 1)
                }
            }
            return crc ^ 0xFFFF_FFFF
        }
        func chunk(type: String, payload: Data) -> Data {
            var out = Data()
            appendBigEndian(UInt32(payload.count), to: &out)
            var typeAndPayload = Data(type.utf8)
            typeAndPayload.append(payload)
            out.append(typeAndPayload)
            appendBigEndian(crc32(typeAndPayload), to: &out)
            return out
        }

        var png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        var ihdr = Data()
        appendBigEndian(UInt32(width), to: &ihdr)
        appendBigEndian(UInt32(height), to: &ihdr)
        ihdr.append(contentsOf: [8, 2, 0, 0, 0])  // 8-bit RGB, no compression quirks
        png.append(chunk(type: "IHDR", payload: ihdr))
        // Minimal zlib-framed IDAT chunk so ImageIO accepts the PNG structure while reading headers only.
        png.append(chunk(type: "IDAT", payload: Data([0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01])))
        png.append(chunk(type: "IEND", payload: Data()))
        return png
    }
}
