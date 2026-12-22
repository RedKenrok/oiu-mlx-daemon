import Foundation

/// Rolling text filter that detects stop sequences even when split across multiple tokens,
/// withholding only the shortest trailing buffer needed to avoid emitting any stop-string bytes.
public struct StopSequenceFilter: Sendable {
    private let sequences: [String]
    private var pending = ""
    public private(set) var matchedSequence: String?

    /// Creates a filter for non-empty `sequences`. Empty strings are ignored.
    public init(sequences: [String]) {
        var unique: [String] = []
        for sequence in sequences where !sequence.isEmpty {
            if !unique.contains(sequence) {
                unique.append(sequence)
            }
        }
        self.sequences = unique
    }

    /// True when at least one non-empty stop sequence is configured.
    public var isActive: Bool { !sequences.isEmpty }

    /// Feeds `chunk` into the rolling buffer, returning safe text to emit immediately and the
    /// matched stop sequence (if one was found). Once matched, further chunks return empty output.
    public mutating func append(_ chunk: String) -> (emit: String, matched: String?) {
        if let matchedSequence {
            return ("", matchedSequence)
        }
        guard !sequences.isEmpty else {
            return (chunk, nil)
        }
        guard !chunk.isEmpty else {
            return ("", nil)
        }
        pending.append(chunk)

        // Find the earliest occurrence of any stop sequence in `pending`.
        var earliestMatch: (range: Range<String.Index>, sequence: String)?
        for sequence in sequences {
            if let range = pending.range(of: sequence) {
                if let current = earliestMatch {
                    if range.lowerBound < current.range.lowerBound
                        || (range.lowerBound == current.range.lowerBound && sequence.count > current.sequence.count)
                    {
                        earliestMatch = (range, sequence)
                    }
                } else {
                    earliestMatch = (range, sequence)
                }
            }
        }
        if let match = earliestMatch {
            let safePrefix = String(pending[..<match.range.lowerBound])
            pending.removeAll(keepingCapacity: false)
            matchedSequence = match.sequence
            return (safePrefix, match.sequence)
        }

        // Hold back only the longest suffix of `pending` that is a proper prefix of some stop sequence.
        let holdCount = longestMatchingPrefixSuffixLength(in: pending)
        if holdCount == 0 {
            let safe = pending
            pending.removeAll(keepingCapacity: true)
            return (safe, nil)
        }
        if holdCount >= pending.count {
            return ("", nil)
        }
        let splitIndex = pending.index(pending.endIndex, offsetBy: -holdCount)
        let safe = String(pending[..<splitIndex])
        pending = String(pending[splitIndex...])
        return (safe, nil)
    }

    /// Flushes any trailing buffered text when generation ends without matching a stop sequence.
    public mutating func flush() -> String {
        guard matchedSequence == nil, !pending.isEmpty else { return "" }
        let trailing = pending
        pending.removeAll(keepingCapacity: false)
        return trailing
    }

    /// Returns the character length of the longest suffix of `text` that is a proper prefix of any stop sequence.
    private func longestMatchingPrefixSuffixLength(in text: String) -> Int {
        let textCount = text.count
        var longest = 0
        for sequence in sequences {
            let limit = min(textCount, sequence.count - 1)
            guard limit > longest else { continue }
            for length in stride(from: limit, through: longest + 1, by: -1) {
                let start = text.index(text.endIndex, offsetBy: -length)
                let suffix = text[start...]
                if sequence.hasPrefix(suffix) {
                    longest = length
                    break
                }
            }
        }
        return longest
    }
}
