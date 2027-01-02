import Foundation
import Testing

@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// Tests for the positions in a prompt where the next request can resume.
@Suite struct SnapshotPositionTests {
    /// A template without a generation prompt still gives a point to resume at, one token before the
    /// end, and the end of the last user message.
    @Test func templateWithoutGenerationPromptResumesBeforeTheLastToken() throws {
        let renderer = FakeHostedEngine().renderer

        /// Renders `messages`, given as pairs of role and content.
        func render(_ messages: [(role: String, content: String)]) throws -> RenderedPrompt {
            let body: [String: Any] = [
                "model": "m", "messages": messages.map { ["role": $0.role, "content": $0.content] },
            ]
            return try renderer.render(try ChatRequest.parse(try JSONSerialization.data(withJSONObject: body)))
        }

        let first = try render([("system", "Be brief."), ("user", "Hello")])
        #expect(first.resumeLength == first.tokens.count - 1)

        let second = try render([("system", "Be brief."), ("user", "Hello"), ("assistant", "Hi"), ("user", "Why?")])
        let resumeLength = try #require(first.resumeLength)
        #expect(second.tokens.prefix(resumeLength).elementsEqual(first.tokens.prefix(resumeLength)))

        // Both conversations share the system prompt and nothing after it.
        let other = try render([("system", "Be brief."), ("user", "Another question")])
        let stableStart = try #require(first.stableStart)
        #expect(first.snapshotPoints.contains(stableStart))
        #expect(other.stableStart == stableStart)
        #expect(other.tokens.prefix(stableStart).elementsEqual(first.tokens.prefix(stableStart)))

        let toolStep = try render([("system", "Be brief."), ("user", "Hello"), ("assistant", "Hi"), ("tool", "ok")])
        #expect(toolStep.snapshotPoints.contains(first.tokens.count))
        #expect(toolStep.snapshotPoints.contains(toolStep.tokens.count - 1))
    }
}
