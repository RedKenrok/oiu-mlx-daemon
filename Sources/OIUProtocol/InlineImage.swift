import CoreGraphics
import CoreImage
import CoreImage.CIFilterBuiltins
import CryptoKit
import Foundation
import ImageIO

/// One validated inline image attached to a chat, Anthropic Messages, or Responses API request.
///
/// Image bytes are prompt content: they are never logged, and their SHA-256 digest provides
/// deterministic negative cache keys so two prompts with different images never collide in the
/// turn cache or disk cache.
///
/// Dimensions are inspected from image headers before full decoding so decompression bombs are
/// refused without allocating a large bitmap. Once scaled for a checkpoint's `ImageSizeRule`,
/// the raw encoded bytes are dropped and only the compact scaled `CGImage` is retained.
public struct InlineImage: Sendable, Equatable {
    /// Maximum encoded byte size accepted for a single inline image (20 MiB).
    public static let maxImageBytes = 20 * 1024 * 1024
    /// Human-readable byte size limit named in HTTP 400 errors and API reference docs.
    public static let maxImageLimitLabel = "20 MiB"
    /// Maximum decoded width or height accepted for any image, matching uio's `MaxSide`.
    public static let maxSide = 8_000
    /// Maximum decoded pixel count accepted for a single image (64 megapixels).
    public static let maxImagePixels = 64_000_000
    /// Maximum total decoded pixel count accepted across all images in one request (128 megapixels).
    public static let maxRequestPixels = 128_000_000
    /// Supported image MIME types matching uio's media attachments.
    public static let supportedMediaTypes: Set<String> = [
        "image/png", "image/jpeg", "image/gif", "image/webp",
    ]

    /// Shared non-caching Core Image context so scaled bitmaps never accumulate IOSurface intermediates.
    private static let renderContext = CIContext(options: [.cacheIntermediates: false])
    /// Standard sRGB color space used to tag rendered `CGImage` bitmaps consistently across processors.
    private static let sRGBColorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()

    public let mediaType: String
    public let sha256: String
    public let originalWidth: Int
    public let originalHeight: Int
    public let width: Int
    public let height: Int
    /// Whether this image still holds unscaled raw encoded bytes (false once `prepareScaled(using:)` runs).
    public var hasRawBytes: Bool { rawData != nil }
    /// Estimated memory footprint of the currently retained image storage (raw bytes or scaled bitmap).
    public var retainedMemoryBytes: Int {
        if let decodedImage {
            return decodedImage.bytesPerRow * decodedImage.height
        }
        return rawData?.count ?? 0
    }

    private let rawData: Data?
    private let decodedImage: CGImage?
    private let hashSeed: UInt64
    /// The rule to scale with when the pixels are read, for an image whose scaled size is already known.
    private var ruleWhenRead: (any ImageSizeRule)?

    /// Compares two inline images by their original content identity and prepared dimensions.
    public static func == (lhs: InlineImage, rhs: InlineImage) -> Bool {
        lhs.mediaType == rhs.mediaType
            && lhs.sha256 == rhs.sha256
            && lhs.originalWidth == rhs.originalWidth
            && lhs.originalHeight == rhs.originalHeight
            && lhs.width == rhs.width
            && lhs.height == rhs.height
    }

    /// Parses an OpenAI `image_url` or Responses `input_image` URL value. Only inline base64 data
    /// URLs are accepted; remote `http://` and `https://` URLs are refused with HTTP 400.
    public static func parseDataURL(_ rawURL: String) throws -> InlineImage {
        let trimmed = rawURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let lowered = trimmed.lowercased()
        if lowered.hasPrefix("http://") || lowered.hasPrefix("https://") {
            throw APIError.invalidRequest(
                "Remote image URLs are not supported. Send an inline base64 data URL instead.")
        }
        guard lowered.hasPrefix("data:"), let commaIndex = trimmed.firstIndex(of: ",") else {
            throw APIError.invalidRequest(
                "Image URL must be a base64 data URL (data:image/...;base64,...).")
        }
        let metadata = trimmed[trimmed.index(trimmed.startIndex, offsetBy: 5)..<commaIndex]
        let components = metadata.split(separator: ";").map {
            $0.trimmingCharacters(in: .whitespaces).lowercased()
        }
        guard let rawMediaType = components.first, components.dropFirst().contains("base64") else {
            throw APIError.invalidRequest(
                "Image data URL must use base64 encoding (data:image/...;base64,...).")
        }
        let payload = String(trimmed[trimmed.index(after: commaIndex)...])
        return try parseBase64(mediaType: rawMediaType, base64Data: payload)
    }

    /// Parses a base64 image block (as sent by Anthropic Messages `source.type == "base64"`).
    public static func parseBase64(mediaType rawMediaType: String, base64Data: String) throws -> InlineImage {
        let normalizedType = normalizeMediaType(rawMediaType)
        guard supportedMediaTypes.contains(normalizedType) else {
            throw APIError.invalidRequest(
                "Unsupported image media type. Supported types are PNG, JPEG, GIF and WebP.")
        }
        // Reject clearly oversized base64 strings before allocating the decoded buffer.
        let compactCount = base64Data.utf8.count
        if (compactCount / 4) * 3 > maxImageBytes + 4 {
            throw APIError.invalidRequest("Image exceeds the \(maxImageLimitLabel) limit.")
        }
        guard let decoded = Data(base64Encoded: base64Data, options: .ignoreUnknownCharacters) else {
            throw APIError.invalidRequest("Image base64 data is not valid.")
        }
        return try fromBytes(decoded, mediaType: normalizedType)
    }

    /// Validates raw image bytes against the encoded byte limit and decoded header dimension limits
    /// without decoding the full pixel bitmap.
    public static func fromBytes(_ data: Data, mediaType rawMediaType: String) throws -> InlineImage {
        let normalizedType = normalizeMediaType(rawMediaType)
        guard supportedMediaTypes.contains(normalizedType) else {
            throw APIError.invalidRequest(
                "Unsupported image media type. Supported types are PNG, JPEG, GIF and WebP.")
        }
        guard !data.isEmpty else {
            throw APIError.invalidRequest("Image data must not be empty.")
        }
        guard data.count <= maxImageBytes else {
            throw APIError.invalidRequest("Image exceeds the \(maxImageLimitLabel) limit.")
        }
        let (uprightWidth, uprightHeight) = try inspectHeaderDimensions(data)
        let digest = SHA256.hash(data: data)
        let bytes = Array(digest)
        let hex = bytes.map { String(format: "%02x", $0) }.joined()
        let seed = bytes.prefix(8).reduce(UInt64(0)) { ($0 << 8) | UInt64($1) }
        return InlineImage(
            mediaType: normalizedType,
            sha256: hex,
            originalWidth: uprightWidth,
            originalHeight: uprightHeight,
            width: uprightWidth,
            height: uprightHeight,
            rawData: data,
            decodedImage: nil,
            hashSeed: seed)
    }

    /// Verifies that the sum of decoded pixels across all images in a single request does not exceed
    /// `maxRequestPixels`, using checked integer arithmetic.
    public static func validateRequestPixelBudget(_ images: [InlineImage]) throws {
        var totalPixels = 0
        for image in images {
            let (imagePixels, multiplyOverflow) = image.originalWidth.multipliedReportingOverflow(
                by: image.originalHeight)
            if multiplyOverflow || imagePixels > maxImagePixels {
                throw APIError.invalidRequest(
                    "Image pixel count exceeds the \(maxImagePixels) pixel limit.")
            }
            let (updatedTotal, addOverflow) = totalPixels.addingReportingOverflow(imagePixels)
            if addOverflow || updatedTotal > maxRequestPixels {
                throw APIError.invalidRequest(
                    "Total image pixels in request exceed the \(maxRequestPixels) pixel limit.")
            }
            totalPixels = updatedTotal
        }
    }

    /// Reads image header properties via ImageIO without decoding pixel buffers, enforcing `maxSide`
    /// and `maxImagePixels` with checked arithmetic before any bitmap allocation.
    static func inspectHeaderDimensions(_ data: Data) throws -> (width: Int, height: Int) {
        // Check PNG IHDR dimensions directly before ImageIO so tiny decompression bombs whose
        // declared dimensions exceed limits always report the dimension limit cleanly.
        if let pngDimensions = parsePNGHeaderDimensions(data) {
            try validateDimensions(width: pngDimensions.width, height: pngDimensions.height)
        }
        let sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let source = CGImageSourceCreateWithData(data as CFData, sourceOptions as CFDictionary),
            CGImageSourceGetCount(source) > 0,
            let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, sourceOptions as CFDictionary)
                as? [CFString: Any],
            let rawWidth = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
            let rawHeight = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
            rawWidth > 0, rawHeight > 0
        else {
            throw APIError.invalidRequest("Image data could not be decoded.")
        }
        let orientation = (properties[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
        let uprightWidth = orientation >= 5 ? rawHeight : rawWidth
        let uprightHeight = orientation >= 5 ? rawWidth : rawHeight
        try validateDimensions(width: uprightWidth, height: uprightHeight)
        return (uprightWidth, uprightHeight)
    }

    /// Reads width and height from a PNG IHDR chunk when `data` starts with a PNG signature.
    private static func parsePNGHeaderDimensions(_ data: Data) -> (width: Int, height: Int)? {
        let signature: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
        guard data.count >= 24 else { return nil }
        let bytes = Array(data.prefix(24))
        guard Array(bytes[0..<8]) == signature,
            bytes[12] == 0x49, bytes[13] == 0x48, bytes[14] == 0x44, bytes[15] == 0x52
        else { return nil }
        let width =
            (UInt32(bytes[16]) << 24) | (UInt32(bytes[17]) << 16) | (UInt32(bytes[18]) << 8) | UInt32(bytes[19])
        let height =
            (UInt32(bytes[20]) << 24) | (UInt32(bytes[21]) << 16) | (UInt32(bytes[22]) << 8) | UInt32(bytes[23])
        return (width: Int(width), height: Int(height))
    }

    /// Enforces `maxSide` and `maxImagePixels` on `width` and `height` using checked integer arithmetic.
    private static func validateDimensions(width: Int, height: Int) throws {
        guard width > 0, height > 0 else {
            throw APIError.invalidRequest("Image data could not be decoded.")
        }
        guard width <= maxSide, height <= maxSide else {
            throw APIError.invalidRequest(
                "Image dimensions exceed the \(maxSide) pixel side limit.")
        }
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, pixelCount <= maxImagePixels else {
            throw APIError.invalidRequest(
                "Image pixel count exceeds the \(maxImagePixels) pixel limit.")
        }
    }

    /// Decodes this image once, scales it down to `rule.arrivalSize` when larger (never enlarging),
    /// and drops the raw encoded bytes while preserving the original bytes' SHA-256 cache key.
    public func prepareScaled(using rule: any ImageSizeRule) throws -> InlineImage {
        if decodedImage != nil {
            return self
        }
        guard let data = rawData else {
            throw APIError.invalidRequest("Image data could not be decoded.")
        }
        guard var image = CIImage(data: data, options: [.applyOrientationProperty: true]),
            image.extent.width > 0, image.extent.height > 0
        else {
            throw APIError.invalidRequest("Image data could not be decoded.")
        }
        // Shift non-zero origins (common after EXIF orientation transforms) back to (0, 0).
        if image.extent.origin != .zero {
            image = image.transformed(
                by: CGAffineTransform(translationX: -image.extent.origin.x, y: -image.extent.origin.y))
        }
        let decodedWidth = Int(image.extent.width.rounded())
        let decodedHeight = Int(image.extent.height.rounded())
        guard decodedWidth > 0, decodedHeight > 0, decodedWidth <= Self.maxSide, decodedHeight <= Self.maxSide else {
            throw APIError.invalidRequest("Image dimensions exceed the \(Self.maxSide) pixel side limit.")
        }
        let target = try rule.arrivalSize(width: decodedWidth, height: decodedHeight)
        let finalImage: CGImage
        if target.width < decodedWidth || target.height < decodedHeight {
            finalImage = try Self.scaleAndRender(
                image, toWidth: target.width, height: target.height, filter: rule.scaleFilter)
        } else {
            finalImage = try Self.renderSRGBBitmap(
                image, width: decodedWidth, height: decodedHeight, alreadySRGB: false)
        }
        return InlineImage(
            mediaType: mediaType,
            sha256: sha256,
            originalWidth: originalWidth,
            originalHeight: originalHeight,
            width: finalImage.width,
            height: finalImage.height,
            rawData: nil,
            decodedImage: finalImage,
            hashSeed: hashSeed)
    }

    /// Returns this image with the scaled size that `prepareScaled` gave the same bytes before, without decoding them.
    ///
    /// `ciImage` scales the image when the model needs its pixels. An image that is already scaled stays as it is.
    public func scaledWhenRead(toWidth width: Int, height: Int, using rule: any ImageSizeRule) -> InlineImage {
        guard decodedImage == nil else { return self }
        return InlineImage(
            mediaType: mediaType,
            sha256: sha256,
            originalWidth: originalWidth,
            originalHeight: originalHeight,
            width: width,
            height: height,
            rawData: rawData,
            decodedImage: nil,
            hashSeed: hashSeed,
            ruleWhenRead: rule)
    }

    /// Returns a `CIImage` backed by the already-decoded bitmap (zero re-decoding when `prepareScaled`
    /// has run) or decodes raw bytes on demand.
    public func ciImage() throws -> CIImage {
        if let decodedImage {
            return CIImage(cgImage: decodedImage)
        }
        if let ruleWhenRead {
            return try prepareScaled(using: ruleWhenRead).ciImage()
        }
        guard let data = rawData,
            var image = CIImage(data: data, options: [.applyOrientationProperty: true]),
            image.extent.width > 0, image.extent.height > 0
        else {
            throw APIError.invalidRequest("Image data could not be decoded.")
        }
        if image.extent.origin != .zero {
            image = image.transformed(
                by: CGAffineTransform(translationX: -image.extent.origin.x, y: -image.extent.origin.y))
        }
        return image
    }

    /// Returns a deterministic negative cache key for one patch position of this image so two
    /// prompts with different images never collide in the turn cache or disk cache.
    public func cacheKey(patchIndex: Int) -> Int {
        var value = hashSeed ^ (UInt64(bitPattern: Int64(patchIndex)) &* 0x9E37_79B9_7F4A_7C15)
        value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
        value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
        value = value ^ (value >> 31)
        // Force strictly negative values so image keys never collide with vocabulary token IDs.
        let negative = Int64(bitPattern: value | (UInt64(1) << 63))
        return negative == Int64.min ? -1 : Int(negative)
    }

    /// Scales `image` in sRGB tone-curve space using `filter` and renders into an sRGB `CGImage`.
    private static func scaleAndRender(
        _ image: CIImage, toWidth targetWidth: Int, height targetHeight: Int, filter: ImageScaleFilter
    ) throws -> CGImage {
        // Resample in sRGB tone-curve space to match Qwen3VLProcessor and PIL/uio sRGB resampling.
        let toneFilter = CIFilter.linearToSRGBToneCurve()
        toneFilter.inputImage = image
        guard let srgbImage = toneFilter.outputImage else {
            throw APIError.invalidRequest("Image data could not be scaled.")
        }
        let yScale = Double(targetHeight) / Double(srgbImage.extent.height)
        let xScale = Double(targetWidth) / Double(srgbImage.extent.width)
        let scaled: CIImage?
        switch filter {
        case .lanczos:
            let scaleFilter = CIFilter.lanczosScaleTransform()
            scaleFilter.inputImage = srgbImage
            scaleFilter.scale = Float(yScale)
            scaleFilter.aspectRatio = Float(xScale / yScale)
            scaled = scaleFilter.outputImage
        case .bicubic, .catmullRom:
            let scaleFilter = CIFilter.bicubicScaleTransform()
            scaleFilter.inputImage = srgbImage
            scaleFilter.scale = Float(yScale)
            scaleFilter.aspectRatio = Float(xScale / yScale)
            if filter == .catmullRom {
                scaleFilter.parameterB = 0.0
                scaleFilter.parameterC = 0.5
            }
            scaled = scaleFilter.outputImage
        }
        guard let scaledOutput = scaled else {
            throw APIError.invalidRequest("Image data could not be scaled.")
        }
        let exactRect = CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight)
        let cropped = scaledOutput.cropped(to: exactRect)
        return try renderSRGBBitmap(cropped, width: targetWidth, height: targetHeight, alreadySRGB: true)
    }

    /// Renders `image` into an immutable 8-bit RGBA sRGB `CGImage` so later `CIImage(cgImage:)` reads
    /// recover the exact sRGB pixel values with zero re-decoding and minimal memory.
    private static func renderSRGBBitmap(
        _ image: CIImage, width: Int, height: Int, alreadySRGB: Bool
    ) throws -> CGImage {
        let bytesPerRow = width * 4
        let byteCount = bytesPerRow * height
        var bitmapData = Data(count: byteCount)
        let bounds = CGRect(x: 0, y: 0, width: width, height: height)
        bitmapData.withUnsafeMutableBytes { pointer in
            guard let baseAddress = pointer.baseAddress else { return }
            renderContext.render(
                image,
                toBitmap: baseAddress,
                rowBytes: bytesPerRow,
                bounds: bounds,
                format: .RGBA8,
                colorSpace: alreadySRGB ? nil : sRGBColorSpace)
            renderContext.clearCaches()
        }
        guard let provider = CGDataProvider(data: bitmapData as CFData),
            let cgImage = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: bytesPerRow,
                space: sRGBColorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent)
        else {
            throw APIError.invalidRequest("Image data could not be decoded.")
        }
        return cgImage
    }

    /// Normalizes common MIME aliases such as `image/jpg` to `image/jpeg`.
    private static func normalizeMediaType(_ value: String) -> String {
        let lowered = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return lowered == "image/jpg" ? "image/jpeg" : lowered
    }
}
