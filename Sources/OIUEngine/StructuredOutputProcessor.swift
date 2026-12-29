import Foundation
import MLX
import MLXLMCommon
import OIUConfig
import OIUProtocol

/// The text of each token, kept for as long as the tokenizer is loaded, so that a constraint can check which tokens fit.
///
/// A text is decoded when it is first needed, because decoding the whole vocabulary would hold up the first request.
final class VocabularyTokenTable: @unchecked Sendable {
    /// The number of token IDs that the table covers.
    private(set) var count: Int
    let eosTokenIDs: Set<Int>
    private var texts: [String?]
    private var tokensByFirstScalar: [UnicodeScalar: [Int]] = [:]
    private var indexedCount = 0
    private let decodeToken: (Int) -> String

    /// Builds an empty table that decodes with `decodeToken`.
    init(eosTokenIDs: Set<Int>, decodeToken: @escaping (Int) -> String) {
        self.count = 0
        self.texts = []
        self.eosTokenIDs = eosTokenIDs
        self.decodeToken = decodeToken
    }

    /// Builds an empty table that decodes with `tokenizer`.
    convenience init(tokenizer: any Tokenizer, eosTokenIDs: Set<Int>) {
        self.init(eosTokenIDs: eosTokenIDs) { id in tokenizer.decode(tokenIds: [id], skipSpecialTokens: false) }
    }

    /// Builds a filled table for unit tests.
    init(tokenStrings: [String], eosTokenIDs: Set<Int>) {
        self.count = tokenStrings.count
        self.texts = tokenStrings
        self.eosTokenIDs = eosTokenIDs
        self.decodeToken = { _ in "" }
    }

    /// Makes the table cover every token ID in `0..<vocabularySize`.
    func ensureSize(_ vocabularySize: Int) {
        guard count < vocabularySize else { return }
        texts.append(contentsOf: repeatElement(nil, count: vocabularySize - count))
        count = vocabularySize
    }

    /// The text of `tokenID`, which must be below `count`.
    func text(of tokenID: Int) -> String {
        if let text = texts[tokenID] { return text }
        let text = decodeToken(tokenID)
        texts[tokenID] = text
        return text
    }

    /// Returns all token IDs below `limit` whose text starts with one of `scalars`. The first call decodes the whole vocabulary.
    func candidateTokenIDs(startingWithAnyOf scalars: Set<UnicodeScalar>, limit: Int) -> [Int] {
        for tokenID in indexedCount..<count {
            if let first = text(of: tokenID).unicodeScalars.first {
                tokensByFirstScalar[first, default: []].append(tokenID)
            }
        }
        indexedCount = count
        var result: [Int] = []
        for scalar in scalars {
            guard let bucket = tokensByFirstScalar[scalar] else { continue }
            for id in bucket where id < limit {
                result.append(id)
            }
        }
        return result
    }
}

/// Tracks whether generation is currently inside a reasoning block (`<think>...</think>` or family equivalent)
/// so structured-output and forced-tool constraints activate only on visible answer tokens.
struct ReasoningGate: Sendable {
    private let startMarker: String?
    private let endMarker: String?
    private var inReasoning: Bool
    private var buffer = ""
    private var sawAnyVisibleToken = false

    /// Creates a reasoning gate from optional family `delimiters` and whether the prompt ended inside reasoning.
    init(delimiters: ReasoningDelimiters?, primedInside: Bool) {
        self.startMarker = delimiters?.start
        self.endMarker = delimiters?.end
        self.inReasoning = primedInside && delimiters != nil
    }

    /// True when the constraint processor should currently stay inactive because the model is reasoning.
    var isActiveReasoning: Bool { inReasoning }

    /// Updates reasoning state with one sampled token's decoded text, returning any visible text outside reasoning.
    mutating func consume(_ tokenText: String) -> String {
        guard let startMarker, let endMarker else {
            sawAnyVisibleToken = true
            return tokenText
        }
        if inReasoning {
            buffer.append(tokenText)
            if let range = buffer.range(of: endMarker) {
                inReasoning = false
                let after = String(buffer[range.upperBound...])
                buffer = ""
                let trimmed = String(after.drop(while: \.isWhitespace))
                if !trimmed.isEmpty { sawAnyVisibleToken = true }
                return trimmed
            }
            // Keep only the tail needed to match `endMarker`.
            if buffer.count > endMarker.count * 2 {
                buffer = String(buffer.suffix(endMarker.count))
            }
            return ""
        }
        if !sawAnyVisibleToken {
            let trimmed = tokenText.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed == startMarker || tokenText.contains(startMarker) {
                inReasoning = true
                if let range = tokenText.range(of: startMarker) {
                    buffer = String(tokenText[range.upperBound...])
                    if let endRange = buffer.range(of: endMarker) {
                        inReasoning = false
                        let after = String(buffer[endRange.upperBound...])
                        buffer = ""
                        return String(after.drop(while: \.isWhitespace))
                    }
                }
                return ""
            }
        }
        sawAnyVisibleToken = true
        return tokenText
    }
}

/// Bounded per-request cache mapping repeated `JSONSchemaAutomaton` states to their exact valid token IDs.
final class AutomatonTokenMaskCache: @unchecked Sendable {
    private var entries: [JSONSchemaAutomaton: [Int]] = [:]
    private let maxEntries = 256

    /// Looks up cached valid token IDs for `state`.
    func lookup(_ state: JSONSchemaAutomaton) -> [Int]? {
        entries[state]
    }

    /// Stores `tokenIDs` for `state`, evicting the cache once it exceeds `maxEntries`.
    func store(_ tokenIDs: [Int], for state: JSONSchemaAutomaton) {
        if entries.count >= maxEntries {
            entries.removeAll(keepingCapacity: true)
        }
        entries[state] = tokenIDs
    }
}

/// `LogitProcessor` that enforces `json_object` or `json_schema` output while leaving reasoning spans unconstrained.
struct JSONConstrainedLogitProcessor: LogitProcessor {
    private let table: VocabularyTokenTable
    private var automaton: JSONSchemaAutomaton
    private var reasoningGate: ReasoningGate
    private let reasoningStartTokenIDs: Set<Int>
    private let maskCache = AutomatonTokenMaskCache()

    /// Creates a JSON-constrained logit processor using the cached vocabulary table and compiled automaton.
    init(
        table: VocabularyTokenTable,
        automaton: JSONSchemaAutomaton,
        delimiters: ReasoningDelimiters?,
        primedInsideReasoning: Bool,
        reasoningStartTokenIDs: Set<Int>
    ) {
        self.table = table
        self.automaton = automaton
        self.reasoningGate = ReasoningGate(delimiters: delimiters, primedInside: primedInsideReasoning)
        self.reasoningStartTokenIDs = reasoningStartTokenIDs
    }

    mutating func prompt(_ prompt: MLXArray) {}

    /// Masks logits so only tokens that advance `automaton` validly (or EOS on completion) can be sampled.
    func process(logits: MLXArray) -> MLXArray {
        if reasoningGate.isActiveReasoning {
            return logits
        }
        let vocabSize = logits.dim(-1)
        table.ensureSize(vocabSize)
        let originalShape = logits.shape
        let originalType = logits.dtype

        // When the root JSON value is already complete, allow EOS tokens only.
        if automaton.isComplete {
            let allowed = table.eosTokenIDs.filter { $0 >= 0 && $0 < vocabSize }
            if !allowed.isEmpty {
                return Self.keepOnly(tokenIDs: Array(allowed), in: logits, shape: originalShape, dtype: originalType)
            }
            return logits
        }

        let validIDs = Self.resolveValidTokenIDs(
            for: automaton,
            logits: logits,
            table: table,
            maskCache: maskCache,
            allowEOSOnComplete: true,
            reasoningStartTokenIDs: reasoningStartTokenIDs)
        guard !validIDs.isEmpty else { return logits }
        return Self.keepOnly(tokenIDs: validIDs, in: logits, shape: originalShape, dtype: originalType)
    }

    /// Resolves valid token IDs for `automaton` using cache -> top-256 fast path -> first-scalar bucket scan -> full fallback.
    static func resolveValidTokenIDs(
        for automaton: JSONSchemaAutomaton,
        logits: MLXArray,
        table: VocabularyTokenTable,
        maskCache: AutomatonTokenMaskCache,
        allowEOSOnComplete: Bool,
        reasoningStartTokenIDs: Set<Int>
    ) -> [Int] {
        let vocabSize = logits.dim(-1)
        let limit = min(vocabSize, table.count)
        guard limit > 0 else { return [] }

        if let cached = maskCache.lookup(automaton) {
            return cached
        }

        let isValid: (Int) -> Bool = { tokenID in
            if table.eosTokenIDs.contains(tokenID) {
                return allowEOSOnComplete && automaton.canFinish
            }
            if reasoningStartTokenIDs.contains(tokenID) {
                return false
            }
            let piece = table.text(of: tokenID)
            guard !piece.isEmpty else { return false }
            return automaton.advancing(by: piece) != nil
        }

        // Fast path: check top-256 highest-logit tokens first (covers >99.999% of probability mass).
        let flat = logits.reshaped(-1).asType(.float32)
        eval(flat)
        let values = flat.asArray(Float.self)
        let topCandidates = Self.topIndices(values: values, count: min(256, limit))
        var validIDs: [Int] = []
        validIDs.reserveCapacity(64)
        for tokenID in topCandidates where isValid(tokenID) {
            validIDs.append(tokenID)
        }
        if !validIDs.isEmpty {
            if allowEOSOnComplete, automaton.canFinish {
                for eosID in table.eosTokenIDs where eosID >= 0 && eosID < limit && !validIDs.contains(eosID) {
                    validIDs.append(eosID)
                }
            }
            return validIDs
        }

        // Indexed fallback: scan only tokens starting with a legal first scalar for this automaton state.
        if let allowedScalars = automaton.allowedFirstScalars() {
            let bucketCandidates = table.candidateTokenIDs(startingWithAnyOf: allowedScalars, limit: limit)
            for tokenID in bucketCandidates where isValid(tokenID) {
                validIDs.append(tokenID)
            }
            if allowEOSOnComplete, automaton.canFinish {
                for eosID in table.eosTokenIDs where eosID >= 0 && eosID < limit && !validIDs.contains(eosID) {
                    validIDs.append(eosID)
                }
            }
        } else {
            for tokenID in 0..<limit where isValid(tokenID) {
                validIDs.append(tokenID)
            }
        }
        if !validIDs.isEmpty {
            maskCache.store(validIDs, for: automaton)
        }
        return validIDs
    }

    /// Advances the reasoning gate and JSON automaton with the sampled token.
    mutating func didSample(token: MLXArray) {
        let tokenID = token.item(Int.self)
        // `process` does not size the table during the reasoning, but the end of the reasoning must still be seen.
        table.ensureSize(tokenID + 1)
        guard tokenID >= 0, tokenID < table.count else { return }
        if table.eosTokenIDs.contains(tokenID) { return }
        let piece = table.text(of: tokenID)
        let visible = reasoningGate.consume(piece)
        guard !visible.isEmpty else { return }
        if let next = automaton.advancing(by: visible) {
            automaton = next
        }
    }

    /// Returns the indices of the `count` largest finite entries in `values` sorted descending.
    static func topIndices(values: [Float], count: Int) -> [Int] {
        var top: [(index: Int, value: Float)] = []
        top.reserveCapacity(count + 1)
        var threshold = -Float.infinity
        for (idx, val) in values.enumerated() where val.isFinite {
            if top.count < count || val > threshold {
                top.append((idx, val))
                if top.count > count * 2 {
                    top.sort { $0.value > $1.value }
                    top.removeSubrange(count...)
                    threshold = top[count - 1].value
                }
            }
        }
        top.sort { $0.value > $1.value }
        if top.count > count {
            top.removeSubrange(count...)
        }
        return top.map(\.index)
    }

    /// Builds a masked logits tensor preserving original logits for `tokenIDs` and setting all others to `-inf`.
    static func keepOnly(
        tokenIDs: [Int], in logits: MLXArray, shape: [Int], dtype: DType
    ) -> MLXArray {
        let vocabSize = logits.dim(-1)
        let flat = logits.reshaped(-1)
        let indices = MLXArray(tokenIDs.map(UInt32.init))
        let kept = flat[indices]
        var masked = MLXArray.full([vocabSize], values: MLXArray(-Float.infinity).asType(dtype))
        masked[indices] = kept
        return masked.reshaped(shape)
    }
}

/// `LogitProcessor` that forces an exact sequence of opening tool-call prefix tokens (for `tool_choice: "required"`
/// or a named tool) once any reasoning block has finished, then becomes a pass-through.
struct ForcedPrefixLogitProcessor: LogitProcessor {
    private let prefixTokens: [Int]
    private let tokenizer: any Tokenizer
    private var reasoningGate: ReasoningGate
    private var nextIndex = 0

    /// Creates a forced-prefix processor emitting `prefixTokens` after reasoning finishes.
    init(
        prefixTokens: [Int],
        tokenizer: any Tokenizer,
        delimiters: ReasoningDelimiters?,
        primedInsideReasoning: Bool
    ) {
        self.prefixTokens = prefixTokens
        self.tokenizer = tokenizer
        self.reasoningGate = ReasoningGate(delimiters: delimiters, primedInside: primedInsideReasoning)
    }

    /// Lets the drafts of a round be checked together once nothing is left to force. Before that, each draft can change what the next one may be.
    var supportsDraftReplay: Bool { nextIndex >= prefixTokens.count }

    mutating func prompt(_ prompt: MLXArray) {}

    /// Forces `prefixTokens[nextIndex]` once outside reasoning, and leaves all later steps untouched.
    func process(logits: MLXArray) -> MLXArray {
        guard !reasoningGate.isActiveReasoning, nextIndex < prefixTokens.count else {
            return logits
        }
        let target = prefixTokens[nextIndex]
        guard target >= 0, target < logits.dim(-1) else { return logits }
        return JSONConstrainedLogitProcessor.keepOnly(
            tokenIDs: [target], in: logits, shape: logits.shape, dtype: logits.dtype)
    }

    /// Advances either the reasoning gate or the forced-prefix cursor with the sampled token.
    mutating func didSample(token: MLXArray) {
        // Reading the token waits for the GPU, which costs speed once nothing is left to force.
        guard nextIndex < prefixTokens.count else { return }
        let tokenID = token.item(Int.self)
        if reasoningGate.isActiveReasoning {
            let piece = tokenizer.decode(tokenIds: [tokenID], skipSpecialTokens: false)
            _ = reasoningGate.consume(piece)
            return
        }
        nextIndex += 1
    }
}
