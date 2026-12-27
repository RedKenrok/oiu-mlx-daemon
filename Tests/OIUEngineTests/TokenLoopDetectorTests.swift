import Testing

@testable import OIUEngine

/// Checks which repeats count as a loop, and after how many tokens.
struct TokenLoopDetectorTests {
    /// Feeds `tokens` to a new detector and returns how many it took to find a loop.
    private func tokensUntilLoop(_ tokens: [Int]) -> Int? {
        var detector = TokenLoopDetector()
        for (index, token) in tokens.enumerated() where detector.observe(token) {
            return index + 1
        }
        return nil
    }

    /// Returns `count` tokens that end in `block`, repeated from the start.
    private func cycle(_ block: [Int], count: Int) -> [Int] {
        (0..<count).map { block[$0 % block.count] }
    }

    /// A model may draft a file in its reasoning and then write the same file in a tool call.
    @Test func sameTextTwiceIsNoLoop() {
        let text = Array(1...400)
        #expect(tokensUntilLoop(text + Array(5_000...5_050) + text) == nil)
        #expect(tokensUntilLoop(text + text) == nil)
        #expect(tokensUntilLoop(text + [5_000] + text + [5_001] + text) == nil)
    }

    /// Short blocks need 200 tokens, and longer ones three repeats.
    @Test(arguments: [(1, 200), (5, 200), (66, 200), (67, 201), (300, 900), (1_000, 3_000)])
    func loopIsFoundAfterThreeRepeatsAndTwoHundredTokens(block: Int, expected: Int) {
        #expect(tokensUntilLoop(cycle(Array(1...block), count: 4_000)) == expected)
    }

    /// The text before a loop does not change when the loop is found.
    @Test func loopAfterLongTextIsFound() {
        let text = Array(10_000..<15_000)
        #expect(tokensUntilLoop(text + cycle(Array(1...300), count: 1_000)) == text.count + 900)
    }

    /// One different token breaks the loop, so the count starts again after it.
    @Test func changedTokenStartsAgain() {
        let almost = cycle([1, 2, 3, 4, 5], count: 199)
        #expect(tokensUntilLoop(almost + [99] + almost) == nil)
        #expect(tokensUntilLoop(almost + [99] + cycle([1, 2, 3, 4, 5], count: 200)) == 400)
    }

    /// Blocks above the limit are not compared.
    @Test func blockAboveTheLimitIsNotFound() {
        #expect(tokensUntilLoop(cycle(Array(1...1_001), count: 5_000)) == nil)
    }
}
