import Foundation
import MLX
import MLXLMCommon

/// The control tokens of a model that addresses each message to a recipient, as Muse Glimmer does.
struct RecipientFrameTokens {
    let start: Int
    let message: Int
    let endOfMessage: Int
    let endOfTurn: Int
    let endOfText: Int?
    /// Opens the header of the next message: `<|start|>assistant`.
    let nextHeader: [Int]

    /// Reads the control tokens, or returns `nil` when the tokenizer lacks one of them.
    init?(tokenizer: any Tokenizer) {
        guard let start = tokenizer.convertTokenToId("<|start|>"),
            let message = tokenizer.convertTokenToId("<|message|>"),
            let endOfMessage = tokenizer.convertTokenToId("<|eom|>"),
            let endOfTurn = tokenizer.convertTokenToId("<|eot|>")
        else { return nil }
        self.start = start
        self.message = message
        self.endOfMessage = endOfMessage
        self.endOfTurn = endOfTurn
        endOfText = tokenizer.convertTokenToId("<|end_of_text|>")
        nextHeader = [start] + tokenizer.encode(text: "assistant", addSpecialTokens: false)
    }
}

/// `LogitProcessor` that forces a tool call or a JSON answer on a model that addresses each message to a recipient.
///
/// The model may first write one reasoning message (`to=self`). After that, its next message must go to one of the allowed recipients. The prompt ends with `<|start|>assistant`, so generation begins inside a header.
struct RecipientFrameConstraintProcessor: LogitProcessor {
    /// What the message after the reasoning must be.
    enum Target {
        /// A call to one of the named tools. With `endsTurn`, the turn ends after that call.
        case toolCall(names: [String], endsTurn: Bool)
        /// A JSON answer to the user. The processor must not expect any reasoning itself.
        case json(JSONConstrainedLogitProcessor)
    }

    /// Where the generation is.
    private enum Phase {
        case header(text: String, allowsReasoning: Bool)
        case reasoning
        case nextHeader(index: Int)
        case toolCallOpening(tokens: [Int], index: Int)
        case json(JSONConstrainedLogitProcessor)
        case onlyToolCall
        case unconstrained
    }

    private static let reasoningHeader = " to=self"

    private let table: VocabularyTokenTable
    private let tokens: RecipientFrameTokens
    private let target: Target
    /// The opening tokens of a call, by the header that addresses the tool.
    private let toolCallOpenings: [String: [Int]]
    private var phase: Phase = .header(text: "", allowsReasoning: true)

    /// Creates a processor for `target`.
    init(table: VocabularyTokenTable, tokens: RecipientFrameTokens, tokenizer: any Tokenizer, target: Target) {
        self.table = table
        self.tokens = tokens
        self.target = target
        var openings: [String: [Int]] = [:]
        if case .toolCall(let names, _) = target {
            for name in names {
                openings[" to=\(name)"] = tokenizer.encode(
                    text: "<atem:function_calls>\n<atem:invoke name=\"\(name)\">\n", addSpecialTokens: false)
            }
        }
        toolCallOpenings = openings
    }

    mutating func prompt(_ prompt: MLXArray) {}

    /// Masks the tokens that do not fit the current part of the frame.
    func process(logits: MLXArray) -> MLXArray {
        switch phase {
        case .header(let text, let allowsReasoning):
            return keepOnly(headerTokenIDs(after: text, allowsReasoning: allowsReasoning, logits: logits), in: logits)
        case .reasoning:
            // Ending the turn here would leave the client without the forced output.
            return remove([tokens.start, tokens.message, tokens.endOfTurn, tokens.endOfText], from: logits)
        case .nextHeader(let index):
            return keepOnly([tokens.nextHeader[index]], in: logits)
        case .toolCallOpening(let opening, let index):
            return keepOnly([opening[index]], in: logits)
        case .json(let processor):
            // Only `<|eot|>` closes the frame. The decoder would report any other end as a broken message.
            return remove(
                [tokens.start, tokens.message, tokens.endOfMessage, tokens.endOfText],
                from: processor.process(logits: logits))
        case .onlyToolCall:
            // Without `<|eom|>` the call can only end with the turn, so no other message follows.
            return remove([tokens.start, tokens.message, tokens.endOfMessage, tokens.endOfText], from: logits)
        case .unconstrained:
            return logits
        }
    }

    /// Follows the frames with the sampled token.
    mutating func didSample(token: MLXArray) {
        // Reading the token waits for the GPU, which costs speed once nothing is left to force.
        switch phase {
        case .onlyToolCall, .unconstrained: return
        default: break
        }
        let tokenID = token.item(Int.self)
        switch phase {
        case .header(let text, let allowsReasoning):
            if tokenID == tokens.message {
                phase = phaseAfterHeader(text)
            } else if table.tokenStrings.indices.contains(tokenID) {
                phase = .header(text: text + table.tokenStrings[tokenID], allowsReasoning: allowsReasoning)
            }
        case .reasoning:
            if tokenID == tokens.endOfMessage { phase = .nextHeader(index: 0) }
        case .nextHeader(let index):
            phase =
                index + 1 < tokens.nextHeader.count
                ? .nextHeader(index: index + 1) : .header(text: "", allowsReasoning: false)
        case .toolCallOpening(let opening, let index):
            if index + 1 < opening.count {
                phase = .toolCallOpening(tokens: opening, index: index + 1)
            } else if case .toolCall(_, endsTurn: true) = target {
                phase = .onlyToolCall
            } else {
                phase = .unconstrained
            }
        case .json(var processor):
            processor.didSample(token: token)
            phase = .json(processor)
        case .onlyToolCall, .unconstrained:
            break
        }
    }

    /// The part that follows a finished header.
    private func phaseAfterHeader(_ header: String) -> Phase {
        if header == Self.reasoningHeader { return .reasoning }
        switch target {
        case .toolCall:
            guard let opening = toolCallOpenings[header], !opening.isEmpty else { return .unconstrained }
            return .toolCallOpening(tokens: opening, index: 0)
        case .json(let processor):
            return .json(processor)
        }
    }

    /// The tokens that continue `text` towards an allowed header, or that close a complete one.
    private func headerTokenIDs(after text: String, allowsReasoning: Bool, logits: MLXArray) -> [Int] {
        table.ensureSize(logits.dim(-1))
        var headers: [String]
        switch target {
        case .toolCall: headers = Array(toolCallOpenings.keys)
        case .json: headers = [" to=user"]
        }
        if allowsReasoning { headers.append(Self.reasoningHeader) }
        let open = headers.filter { $0.hasPrefix(text) }
        let nextScalars = Set(open.compactMap { $0.dropFirst(text.count).unicodeScalars.first })
        var allowed = table.candidateTokenIDs(startingWithAnyOf: nextScalars, limit: logits.dim(-1)).filter { tokenID in
            let extended = text + table.tokenStrings[tokenID]
            return open.contains { $0.hasPrefix(extended) }
        }
        if headers.contains(text) { allowed.append(tokens.message) }
        return allowed
    }

    /// Masks every token except `tokenIDs`.
    private func keepOnly(_ tokenIDs: [Int], in logits: MLXArray) -> MLXArray {
        guard !tokenIDs.isEmpty else { return logits }
        return JSONConstrainedLogitProcessor.keepOnly(
            tokenIDs: tokenIDs, in: logits, shape: logits.shape, dtype: logits.dtype)
    }

    /// Masks `tokenIDs`.
    private func remove(_ tokenIDs: [Int?], from logits: MLXArray) -> MLXArray {
        let removed = tokenIDs.compactMap { $0 }.filter { $0 < logits.dim(-1) }
        guard !removed.isEmpty else { return logits }
        let masked = logits.reshaped(-1)
        masked[MLXArray(removed.map(UInt32.init))] = MLXArray(-Float.infinity).asType(logits.dtype)
        return masked.reshaped(logits.shape)
    }
}
