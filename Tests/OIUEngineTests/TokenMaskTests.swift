import MLX
import Testing

@testable import OIUEngine

/// Checks the mask that the processors for forced formats share.
@Suite struct TokenMaskTests {
    /// Verifies that only the named tokens keep their score, and that the shape and the type stay the same.
    @Test func keepsOnlyTheNamedTokens() {
        let scores = MLXArray([1, 2, 3, 4] as [Float]).reshaped(1, 4).asType(.bfloat16)
        let masked = scores.keepingOnly(tokenIDs: [3, 1])
        #expect(masked.shape == [1, 4])
        #expect(masked.dtype == .bfloat16)
        #expect(masked.asType(.float32).asArray(Float.self) == [-.infinity, 2, -.infinity, 4])
    }

    /// Verifies that IDs outside the vocabulary do not count, and that the scores stay as they are when none is left.
    @Test func ignoresTokensOutsideTheVocabulary() {
        let scores = MLXArray([1, 2, 3, 4] as [Float]).reshaped(1, 4)
        #expect(
            scores.keepingOnly(tokenIDs: [-1, 0, 4]).asArray(Float.self) == [1, -.infinity, -.infinity, -.infinity])
        #expect(scores.keepingOnly(tokenIDs: [4, 9]).asArray(Float.self) == [1, 2, 3, 4])
        #expect(scores.keepingOnly(tokenIDs: []).asArray(Float.self) == [1, 2, 3, 4])
    }
}
