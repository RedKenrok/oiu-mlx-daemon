import Testing

@testable import OIUPrompt

/// Tests for the cache that keeps the tokens of message texts.
struct PieceTokenCacheTests {
    /// Checks that a text is encoded once, and that two ways to write the same character stay apart.
    @Test func encodesEachTextOnce() {
        let cache = PieceTokenCache()
        var encoded: [String] = []
        let composed = "caf\u{E9}"
        let decomposed = "cafe\u{301}"
        for text in [composed, decomposed, composed, decomposed] {
            let tokens = cache.tokens(of: text) { text in
                encoded.append(text)
                return text.utf8.map(Int.init)
            }
            #expect(tokens == text.utf8.map(Int.init))
        }
        #expect(encoded.count == 2)
    }

    /// Checks that texts in use stay when the cache is full, and that the others disappear.
    @Test func keepsTheTextsInUse() {
        let cache = PieceTokenCache(tokensPerHalf: 4)
        var encoded: [String] = []
        /// Asks the cache for a text of two tokens.
        func ask(_ text: String) {
            _ = cache.tokens(of: text) { text in
                encoded.append(text)
                return [1, 2]
            }
        }
        for text in ["used", "a", "used", "b", "used", "c", "used", "d", "used"] { ask(text) }
        #expect(encoded == ["used", "a", "b", "c", "d"])
        ask("a")
        #expect(encoded.last == "a")
    }

    /// Checks that a text larger than a half is not kept, and does not push out the others.
    @Test func doesNotKeepAnOversizedText() {
        let cache = PieceTokenCache(tokensPerHalf: 2)
        _ = cache.tokens(of: "small") { _ in [1] }
        _ = cache.tokens(of: "large") { _ in [1, 2, 3] }
        #expect(cache.tokens(of: "large") { _ in [4] } == [4])
        #expect(cache.tokens(of: "small") { _ in [5] } == [1])
    }

    /// Checks that a failure is not stored.
    @Test func doesNotStoreAFailure() throws {
        /// The error of the failing encoder.
        struct Failure: Error {}
        let cache = PieceTokenCache()
        #expect(throws: Failure.self) { try cache.tokens(of: "x") { _ in throw Failure() } }
        #expect(cache.tokens(of: "x") { _ in [7] } == [7])
    }
}
