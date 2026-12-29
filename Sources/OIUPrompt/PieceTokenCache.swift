import os

/// Keeps the tokens of message texts, because an agent sends the same conversation again on every turn.
///
/// The texts stay in memory only, and go away together with the renderer, at an unload or when another model takes its place.
/// The cache has two halves. A full half replaces the older one, so texts that no recent request used disappear.
final class PieceTokenCache: Sendable {
    /// A text that only equals a text with the same bytes.
    ///
    /// `String` also calls two texts equal when they write the same character in different ways, but those have different tokens.
    private struct ExactText: Hashable {
        private let text: String

        /// Wraps `text`, with its bytes in one block for fast hashing.
        init(_ text: String) {
            var text = text
            text.makeContiguousUTF8()
            self.text = text
        }

        /// Compares the bytes.
        static func == (left: ExactText, right: ExactText) -> Bool {
            left.text.utf8.count == right.text.utf8.count && left.text.utf8.elementsEqual(right.text.utf8)
        }

        /// Hashes the bytes.
        func hash(into hasher: inout Hasher) {
            var text = text
            text.withUTF8 { hasher.combine(bytes: UnsafeRawBufferPointer($0)) }
        }
    }

    /// The two halves, and the number of tokens in the newer one.
    private struct State {
        var recent: [ExactText: [Int32]] = [:]
        var older: [ExactText: [Int32]] = [:]
        var recentTokens = 0
    }

    private let state = OSAllocatedUnfairLock(initialState: State())
    private let tokensPerHalf: Int

    /// Creates an empty cache. A half of the default size holds about a million tokens, so that a long conversation fits.
    init(tokensPerHalf: Int = 1 << 20) {
        self.tokensPerHalf = tokensPerHalf
    }

    /// The tokens of `text`, from the cache or from `encode`.
    func tokens(of text: String, encode: (String) throws -> [Int]) rethrows -> [Int] {
        let key = ExactText(text)
        if let known = find(key) { return known.map(Int.init) }
        // The lock is not held here, because other requests must not wait for a long text.
        let tokens = try encode(text)
        store(tokens.map(Int32.init), for: key)
        return tokens
    }

    /// Looks `text` up, and moves it to the newer half.
    private func find(_ text: ExactText) -> [Int32]? {
        state.withLock { state in
            if let tokens = state.recent[text] { return tokens }
            guard let tokens = state.older[text] else { return nil }
            Self.insert(tokens, for: text, in: &state, tokensPerHalf: tokensPerHalf)
            return tokens
        }
    }

    /// Stores `tokens` for `text` in the newer half.
    private func store(_ tokens: [Int32], for text: ExactText) {
        state.withLock { Self.insert(tokens, for: text, in: &$0, tokensPerHalf: tokensPerHalf) }
    }

    /// Adds an entry, after making the newer half the older one when it is full. A text that is larger than a half is not kept.
    private static func insert(_ tokens: [Int32], for text: ExactText, in state: inout State, tokensPerHalf: Int) {
        guard tokens.count <= tokensPerHalf, state.recent[text] == nil else { return }
        if state.recentTokens + tokens.count > tokensPerHalf, !state.recent.isEmpty {
            state.older = state.recent
            state.recent = [:]
            state.recentTokens = 0
        }
        state.recent[text] = tokens
        state.recentTokens += tokens.count
    }
}
