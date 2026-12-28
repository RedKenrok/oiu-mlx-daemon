import OIUProtocol
import os

/// Remembers the scaled size of each image, because a conversation sends all its images again on every turn.
///
/// Images are known by the SHA-256 hash of their bytes. One instance belongs to one model, so one size rule applies to all entries.
final class ScaledImageSizes: Sendable {
    private let sizes = OSAllocatedUnfairLock<[String: (width: Int, height: Int)]>(initialState: [:])
    private let maximumCount: Int

    /// Creates an empty memory that starts again after `maximumCount` images.
    init(maximumCount: Int = 4096) {
        self.maximumCount = maximumCount
    }

    /// Scales a new image now. An image seen before gets its size, and is scaled when the model reads it.
    func prepare(_ image: InlineImage, using rule: any ImageSizeRule) throws -> InlineImage {
        if let size = sizes.withLock({ $0[image.sha256] }) {
            return image.scaledWhenRead(toWidth: size.width, height: size.height, using: rule)
        }
        let scaled = try image.prepareScaled(using: rule)
        sizes.withLock { sizes in
            if sizes.count >= maximumCount { sizes.removeAll() }
            sizes[image.sha256] = (scaled.width, scaled.height)
        }
        return scaled
    }
}
