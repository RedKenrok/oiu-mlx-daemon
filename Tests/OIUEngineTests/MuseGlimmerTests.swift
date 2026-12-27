import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// Tests for the parts of Muse Glimmer support that need no checkpoint: nullable tool arguments, forced frames and image tokens.
struct MuseGlimmerTests {
    /// A vocabulary with Muse Glimmer's control tokens and enough text to write headers, a call and a JSON answer.
    private static let vocabulary = [
        "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>",  // 0 to 4
        "assistant", " to", "=", "self", "user",  // 5 to 9
        "commentary", "read", "_file", "bash", "thinking",  // 10 to 14
        "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n",  // 15
        "<atem:function_calls>\n<atem:invoke name=\"read\">\n",  // 16
        "{", "}", "\"a\":", "1",  // 17 to 20
        "<|patch|>", "<|image_start|>", "<|image_end|>",  // 21 to 23
    ]

    /// Encodes only text that is exactly one vocabulary entry.
    private struct VocabularyTokenizer: MLXLMCommon.Tokenizer, PromptTokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { convertTokenToId(text).map { [$0] } ?? [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { MuseGlimmerTests.vocabulary[$0] }.joined()
        }
        func convertTokenToId(_ token: String) -> Int? { MuseGlimmerTests.vocabulary.firstIndex(of: token) }
        func convertIdToToken(_ id: Int) -> String? { MuseGlimmerTests.vocabulary[id] }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [] }
    }

    /// Creates a frame processor for `target` over the test vocabulary.
    private static func processor(
        _ target: (VocabularyTokenTable) -> RecipientFrameConstraintProcessor.Target
    ) throws -> RecipientFrameConstraintProcessor {
        let table = VocabularyTokenTable(tokenStrings: vocabulary, eosTokenIDs: [3, 4])
        let tokenizer = VocabularyTokenizer()
        return RecipientFrameConstraintProcessor(
            table: table, tokens: try #require(RecipientFrameTokens(tokenizer: tokenizer)), tokenizer: tokenizer,
            target: target(table))
    }

    /// The tokens that `processor` allows next.
    private static func allowed(_ processor: RecipientFrameConstraintProcessor) -> Set<Int> {
        let logits = processor.process(logits: MLXArray(Array(repeating: Float(1), count: vocabulary.count)))
        return Set(logits.asArray(Float.self).enumerated().filter { $0.element.isFinite }.map(\.offset))
    }

    /// Checks that each step allows exactly the expected tokens, then samples one of them.
    private static func follow(
        _ processor: inout RecipientFrameConstraintProcessor, _ steps: [(allowed: Set<Int>, sampled: Int)]
    ) {
        for (index, step) in steps.enumerated() {
            #expect(allowed(processor) == step.allowed, "step \(index)")
            processor.didSample(token: MLXArray(Int32(step.sampled)))
        }
    }

    /// The call may follow one reasoning message, goes only to a declared tool, and opens with that tool's name.
    @Test func forcedToolCallFollowsReasoning() throws {
        var processor = try Self.processor { _ in .toolCall(names: ["read", "read_file"], endsTurn: false) }
        Self.follow(&processor, [([6], 6), ([7], 7), ([8, 11], 8), ([1], 1)])
        let whileReasoning = Set(Self.vocabulary.indices).subtracting([0, 1, 3, 4])
        Self.follow(&processor, [(whileReasoning, 14), (whileReasoning, 2)])
        // The second header no longer offers `to=self`, and `read` is a complete name and the start of another.
        Self.follow(&processor, [([0], 0), ([5], 5), ([6], 6), ([7], 7), ([11], 11), ([1, 12], 12), ([1], 1)])
        Self.follow(&processor, [([15], 15)])
        #expect(Self.allowed(processor).count == Self.vocabulary.count)
    }

    /// A call to a tool that the request names can only end with the turn.
    @Test func namedToolCallEndsTheTurn() throws {
        var processor = try Self.processor { _ in .toolCall(names: ["read"], endsTurn: true) }
        Self.follow(&processor, [([6], 6), ([7], 7), ([8, 11], 11), ([1], 1), ([16], 16)])
        #expect(Self.allowed(processor) == Set(Self.vocabulary.indices).subtracting([0, 1, 2, 4]))
    }

    /// The JSON limit starts after `to=user<|message|>`, and only `<|eot|>` may follow the finished answer.
    @Test func structuredAnswerStartsInTheUserFrame() throws {
        let schema = try OrderedJSON.parse(
            #"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#)
        var processor = try Self.processor { table in
            .json(
                JSONConstrainedLogitProcessor(
                    table: table, automaton: .jsonSchema(schema), delimiters: nil, primedInsideReasoning: false,
                    reasoningStartTokenIDs: []))
        }
        Self.follow(&processor, [([6], 6), ([7], 7), ([8, 9], 9), ([1], 1), ([17], 17), ([19], 19), ([20], 20)])
        #expect(Self.allowed(processor) == [18, 20])
        processor.didSample(token: MLXArray(Int32(18)))
        #expect(Self.allowed(processor) == [3])
    }

    /// A call that leaves out only nullable fields is a call. Any other missing field keeps it text.
    @Test func missingNullableArgumentsAreAccepted() throws {
        let tool = try OrderedJSON.parse(
            #"""
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
              "commands": {"type": "array", "items": {"type": "string"}},
              "timeout_seconds": {"type": ["integer", "null"]},
              "verbatim": {"anyOf": [{"type": "boolean"}, {"type": "null"}]}
            }, "required": ["commands", "timeout_seconds", "verbatim"], "additionalProperties": false}}}
            """#)
        /// Parses a call with one parameter against `tools`.
        func parse(_ name: String, _ value: String, tools: [OrderedJSON]) -> ToolCall? {
            ATEMToolCallParser().parse(
                content: "<atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"\(name)\">"
                    + "\(value)</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
                tools: tools.compactMap { $0.plainValue as? [String: any Sendable] })
        }
        let relaxed = Engine.toolsAllowingMissingNullableArguments([tool])
        #expect(relaxed[0]["function"]?["parameters"]?["required"] == .array([.string("commands")]))
        #expect(parse("commands", #"["ls"]"#, tools: [tool]) == nil)
        #expect(
            parse("commands", #"["ls"]"#, tools: relaxed)?.function.arguments == ["commands": .array([.string("ls")])])
        #expect(parse("timeout_seconds", "3", tools: relaxed) == nil)
    }

    /// The size rule plans as many tokens as mlx-swift-lm's processor makes, for many shapes.
    @Test func plannedImageTokensMatchTheProcessor() throws {
        let tokenizer = VocabularyTokenizer()
        let processor = MuseGlimmerProcessor(
            .init(imageProcessor: .init(maxImageTokens: 64)), tokenizer: tokenizer)
        let geometry = ImagePlaceholderGeometry.museGlimmer(
            rule: MuseGlimmerImageSizeRule(maxImageTokens: 64), imageTokenId: 21, startTokenId: 22, endTokenId: 23)
        for (width, height) in [(1, 1), (28, 28), (30, 500), (500, 30), (223, 225), (640, 480), (333, 777), (900, 20)] {
            let image = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
            let prepared = try processor.prepareImages([image], in: [14, 21, 14], processing: nil)
            let planned = try geometry.expand(dimensions: [(width: width, height: height)], in: [14, 21, 14])
            #expect(planned.tokens == prepared.tokens, "\(width)x\(height)")
            #expect(planned.imageRanges == prepared.imageRanges, "\(width)x\(height)")
            // An image that oiu scaled on arrival must keep its number of tokens.
            let target = try MuseGlimmerImageSizeRule(maxImageTokens: 64).targetSize(width: width, height: height)
            let again = try MuseGlimmerImageSizeRule(maxImageTokens: 64)
                .targetSize(width: target.width, height: target.height)
            #expect(again == target, "\(width)x\(height)")
        }
    }

    /// Positions around images keep their place when each image also gains two marker tokens.
    @Test func expandedPositionsCountTheMarkers() throws {
        let geometry = ImagePlaceholderGeometry.museGlimmer(
            rule: MuseGlimmerImageSizeRule(), imageTokenId: 21, startTokenId: 22, endTokenId: 23)
        let expanded = try geometry.expand(
            dimensions: [(width: 56, height: 28), (width: 28, height: 84)], in: [5, 21, 6, 21, 7])
        #expect(expanded.tokens == [5, 22, 21, 21, 23, 6, 22, 21, 21, 21, 23, 7])
        #expect(expanded.imageRanges == [2..<4, 7..<10])
        let positions = (0...5).map {
            PromptRenderer.expandedPosition(
                forBasePosition: $0, imageRanges: expanded.imageRanges,
                markerTokensPerSide: geometry.markerTokensPerSide)
        }
        #expect(positions == [0, 1, 5, 6, 11, 12])
    }
}
