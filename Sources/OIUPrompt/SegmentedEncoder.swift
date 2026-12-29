import Foundation
import Hub
import OIUConfig
import OIUProtocol
import Tokenizers
import os

/// Tokenizes a prompt piece by piece so special-token strings inside message data stay plain text.
///
/// Control pieces go through the normal tokenizer, which turns special-token
/// strings into special tokens. Data pieces must not: a file or tool result that
/// contains `<|im_end|>`, `<think>` or `<|image_pad|>` must reach the model as
/// plain text. swift-transformers always matches added tokens, so data that
/// produces one goes through a second tokenizer built without added tokens. That
/// tokenizer is only loaded the first time such data appears, because it costs a
/// second copy of the vocabulary.
final class SegmentedEncoder: Sendable {
    let tokenizer: any PromptTokenizer
    let modelDirectory: URL
    /// Token IDs of added/special tokens that must never be emitted from a data piece.
    let addedTokenIds: Set<Int>
    /// Synchronization state that shares a single in-flight plain tokenizer load across concurrent
    /// requests so the vocabulary is never parsed twice simultaneously.
    private final class PlainTokenizerState: @unchecked Sendable {
        let condition = NSCondition()
        var tokenizer: (any PromptTokenizer)? = nil
        var loading = false
    }

    private let plainTokenizerState = PlainTokenizerState()
    private let dataTokens = PieceTokenCache()
    /// Loader used to build the plain tokenizer on demand, injectable for tests.
    let plainTokenizerLoader: @Sendable (URL) -> (any PromptTokenizer)?

    /// Nil when the model's tokenizer declares no added or special tokens to protect.
    init?(
        modelDirectory: URL, tokenizer: any PromptTokenizer, cacheDirectory: URL? = nil,
        plainTokenizerLoader: (@Sendable (URL) -> (any PromptTokenizer)?)? = nil
    ) {
        let specialIds = Self.collectAddedTokenIds(in: modelDirectory, tokenizer: tokenizer)
        guard !specialIds.isEmpty else { return nil }
        self.tokenizer = tokenizer
        self.modelDirectory = modelDirectory
        self.addedTokenIds = specialIds
        self.plainTokenizerLoader =
            plainTokenizerLoader ?? { directory in
                Self.tokenizerWithoutSpecialTokens(directory, cacheDirectory: cacheDirectory)
            }
    }

    /// Collects all added/special token IDs from `tokenizer.json`, `tokenizer_config.json`,
    /// and standard special tokens reported by `tokenizer`.
    static func collectAddedTokenIds(in modelDirectory: URL, tokenizer: any PromptTokenizer) -> Set<Int> {
        var ids: Set<Int> = []
        // The tokenizer has parsed this file already, so only this part is read again.
        let tokenizerFile = modelDirectory.appending(path: "tokenizer.json")
        if let addedTokens = JSONFieldReader.value(of: "added_tokens", in: tokenizerFile) as? [[String: Any]] {
            for entry in addedTokens {
                if let id = entry["id"] as? Int {
                    ids.insert(id)
                }
            }
        }
        if let data = try? Data(contentsOf: modelDirectory.appending(path: "tokenizer_config.json")),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let decoder = root["added_tokens_decoder"] as? [String: Any]
        {
            for key in decoder.keys {
                if let id = Int(key) {
                    ids.insert(id)
                }
            }
        }
        let knownNames: [String?] = [
            tokenizer.bosToken, tokenizer.eosToken, tokenizer.unknownToken,
            "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|video_pad|>",
            "<|vision_start|>", "<|vision_end|>", "<think>", "</think>",
        ]
        for case let name? in knownNames {
            if let id = tokenizer.convertTokenToId(name) {
                ids.insert(id)
            }
        }
        return ids
    }

    /// The tokens of all pieces, and the token position at the end of each piece,
    /// keyed by its UTF-8 offset in `text`. No token crosses a piece boundary, so
    /// those are the only places where the prompt can be cut cleanly.
    func encode(_ segments: [PromptSegment], in text: String) throws -> (tokens: [Int], boundaries: [Int: Int]) {
        var tokens: [Int] = []
        var boundaries: [Int: Int] = [0: 0]
        for segment in segments {
            let piece = String(text[segment.range])
            tokens +=
                segment.control
                ? tokenizer.encode(text: piece, addSpecialTokens: false)
                : try dataTokens.tokens(of: piece, encode: encodeData)
            boundaries[text.utf8.distance(from: text.startIndex, to: segment.range.upperBound)] = tokens.count
        }
        return (tokens, boundaries)
    }

    /// Encodes data so that special-token strings in it stay plain text.
    ///
    /// Without a special-token string, the normal tokenizer gives the same tokens as
    /// one without special tokens, so that is tried first. If the plain tokenizer cannot
    /// be loaded, the request is refused rather than letting data turn into special tokens.
    func encodeData(_ text: String) throws -> [Int] {
        let tokens = tokenizer.encode(text: text, addSpecialTokens: false)
        guard tokens.contains(where: { addedTokenIds.contains($0) }) else {
            return tokens
        }
        guard let plain = loadPlainTokenizer() else {
            throw APIError.server("Could not load the plain tokenizer for data containing special tokens.")
        }
        return plain.encode(text: text, addSpecialTokens: false)
    }

    /// Builds the tokenizer without special tokens on demand, sharing one in-flight load across
    /// concurrent callers. Failures are not cached so a later request retries loading it.
    func loadPlainTokenizer() -> (any PromptTokenizer)? {
        let state = plainTokenizerState
        state.condition.lock()
        while state.tokenizer == nil && state.loading {
            state.condition.wait()
        }
        if let existing = state.tokenizer {
            state.condition.unlock()
            return existing
        }
        state.loading = true
        state.condition.unlock()

        let loaded = plainTokenizerLoader(modelDirectory)

        state.condition.lock()
        if let loaded {
            state.tokenizer = loaded
        }
        state.loading = false
        state.condition.broadcast()
        let result = state.tokenizer
        state.condition.unlock()
        return result
    }

    /// The model's tokenizer with its added tokens removed. The base vocabulary
    /// does not hold them, so nothing in it can become a special token.
    static func tokenizerWithoutSpecialTokens(
        _ directory: URL, cacheDirectory: URL? = nil
    ) -> (any PromptTokenizer)? {
        if TiktokenTokenizer.hasTiktokenOnly(in: directory) {
            return
                (try? TiktokenTokenizer.deriveTokenizer(
                    from: directory, cacheDirectory: cacheDirectory, includeAddedTokens: false))
                .map(UpstreamPromptTokenizer.init)
        }
        return (try? TiktokenTokenizer.loadJSONTokenizerWithoutAddedTokens(from: directory))
            .map(UpstreamPromptTokenizer.init)
    }
}
