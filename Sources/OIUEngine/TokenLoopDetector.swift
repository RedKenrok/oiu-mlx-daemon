/// Detects a response that ends in one block of tokens, repeated back to back.
///
/// A repeat with other text in between is normal: a model often drafts a file while it reasons, and then writes the same file in a tool call. The detector therefore only counts repeats that follow each other directly.
struct TokenLoopDetector: Sendable {
    /// Two equal blocks are common in code and tests, so a loop needs one more.
    static let minimumRepeats = 3
    /// All repeats together have at least this many tokens, so that a short table line or a row of zeros does not count at once.
    static let minimumLoopLength = 200
    /// The longest block that is detected. It covers a repeated paragraph or function, and bounds the work per token.
    static let longestBlock = 1_000

    /// The last `longestBlock` tokens, newest first from `newest`. The tokens are stored twice, so that this range never wraps around.
    private var recentTokens = [Int32](repeating: -1, count: 2 * longestBlock)
    private var newest = 0
    /// For each block length, minus one: how many tokens in a row equal the token that many places earlier.
    private var matchCounts = [Int32](repeating: 0, count: longestBlock)
    /// For each block length, minus one: the match count at which the response is a loop.
    private let loopCounts: [Int32]

    /// Creates a detector for one response.
    init() {
        // The first block matches nothing, so the count lacks one block.
        loopCounts = (1...Self.longestBlock).map { block in
            Int32(max((Self.minimumRepeats - 1) * block, Self.minimumLoopLength - block))
        }
    }

    /// Adds `token` and returns whether the response now ends in a loop.
    mutating func observe(_ token: Int) -> Bool {
        let token = Int32(truncatingIfNeeded: token)
        let start = newest
        // Without branches and bounds checks, so that the compiler can use vector instructions.
        let isLoop = recentTokens.withUnsafeBufferPointer { recentTokens in
            matchCounts.withUnsafeMutableBufferPointer { matchCounts in
                loopCounts.withUnsafeBufferPointer { loopCounts in
                    var loops: Int32 = 0
                    for index in 0..<Self.longestBlock {
                        let count = recentTokens[start &+ index] == token ? matchCounts[index] &+ 1 : 0
                        matchCounts[index] = count
                        loops |= count >= loopCounts[index] ? 1 : 0
                    }
                    return loops != 0
                }
            }
        }
        newest = newest == 0 ? Self.longestBlock - 1 : newest - 1
        recentTokens[newest] = token
        recentTokens[newest + Self.longestBlock] = token
        return isLoop
    }
}
