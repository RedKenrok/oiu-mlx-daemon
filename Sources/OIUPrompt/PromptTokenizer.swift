import Foundation
import Tokenizers

/// Minimal tokenizer interface needed by `PromptRenderer` and `SegmentedEncoder` so `OIUPrompt`
/// stays free of `MLXLMCommon` dependencies.
public protocol PromptTokenizer: Sendable {
    /// Encodes `text` into vocabulary token IDs.
    func encode(text: String, addSpecialTokens: Bool) -> [Int]
    /// Returns the token ID for `token`, or nil when absent from the vocabulary.
    func convertTokenToId(_ token: String) -> Int?
    /// Beginning-of-sequence token string, if declared.
    var bosToken: String? { get }
    /// End-of-sequence token string, if declared.
    var eosToken: String? { get }
    /// Unknown token string, if declared.
    var unknownToken: String? { get }
}

/// Adapts a `Tokenizers.Tokenizer` (from swift-transformers) to `PromptTokenizer`.
public struct UpstreamPromptTokenizer: PromptTokenizer {
    public let upstream: any Tokenizers.Tokenizer

    /// Wraps `upstream` for use by `PromptRenderer` and `SegmentedEncoder`.
    public init(upstream: any Tokenizers.Tokenizer) {
        self.upstream = upstream
    }

    public func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    public func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    public var bosToken: String? { upstream.bosToken }
    public var eosToken: String? { upstream.eosToken }
    public var unknownToken: String? { upstream.unknownToken }
}

/// Returns the number of matching leading elements shared by `left` and `right`.
public func commonPrefixLength(_ left: [Int], _ right: [Int]) -> Int {
    zip(left, right).prefix { $0 == $1 }.count
}
