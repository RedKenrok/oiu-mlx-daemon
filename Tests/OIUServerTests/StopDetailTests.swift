import NIOCore
import NIOHTTP1
import Testing

@testable import OIUProtocol
@testable import OIUServer

/// Checks that the three APIs say when the loop detector ended a response, and only then.
struct StopDetailTests {
    /// One way to end a response. A finished call makes the finish reason `tool_calls` when nothing cut the response off.
    struct Scenario: Sendable, CustomTestStringConvertible {
        let stream: Bool
        let finish: GenerationSummary.Finish
        let hasToolCall: Bool
        var testDescription: String { "stream=\(stream) finish=\(finish.rawValue) hasToolCall=\(hasToolCall)" }
        /// The value that a client should see, if any.
        var expected: String? { finish == .loop ? "loop" : nil }

        static let all = [true, false].flatMap { stream in
            [GenerationSummary.Finish.stop, .length, .loop].flatMap { finish in
                [true, false].map { Scenario(stream: stream, finish: finish, hasToolCall: $0) }
            }
        }
    }

    /// Sends a response for `scenario` through the response that `makeResponse` builds, and returns every JSON payload and the whole text.
    private func run(
        _ scenario: Scenario, makeResponse: (ResponseWriter) -> any GenerationResponse
    ) async throws -> (payloads: [OrderedJSON], text: String) {
        let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let response = makeResponse(ResponseWriter(outbound: outbound))
        if scenario.stream { await response.start() }
        await response.event(.content("text"))
        if scenario.hasToolCall { await response.event(.toolCall(name: "run", arguments: "{}")) }
        await response.finish(GenerationSummary(promptTokens: 4, generatedTokens: 9, finish: scenario.finish))

        var text = ""
        for await part in sink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part { text += String(buffer: buffer) }
        }
        guard scenario.stream else { return ([try OrderedJSON.parse(text)], text) }
        let payloads = try text.split(separator: "\n")
            .filter { $0.hasPrefix("data: ") && $0 != "data: [DONE]" }
            .map { try OrderedJSON.parse(String($0.dropFirst("data: ".count))) }
        return (payloads, text)
    }

    /// Checks that the field occurs once for a loop and nowhere else.
    private func expectField(_ value: OrderedJSON?, in text: String, scenario: Scenario) {
        #expect(value?.string == scenario.expected)
        #expect(text.components(separatedBy: "oiu_stop_detail").count - 1 == (scenario.expected == nil ? 0 : 1))
    }

    /// Chat Completions puts the field next to the finish reason.
    @Test(arguments: Scenario.all)
    func chatCompletions(scenario: Scenario) async throws {
        let (payloads, text) = try await run(scenario) {
            ChatResponse(writer: $0, model: "test", stream: scenario.stream, includeUsage: false)
        }
        let choice = try #require(payloads.last?["choices"]?.array?.first)
        #expect(choice["finish_reason"]?.string != nil)
        expectField(choice["oiu_stop_detail"], in: text, scenario: scenario)
    }

    /// Anthropic Messages puts the field next to the stop reason.
    @Test(arguments: Scenario.all)
    func anthropicMessages(scenario: Scenario) async throws {
        let (payloads, text) = try await run(scenario) {
            AnthropicResponse(writer: $0, model: "test", stream: scenario.stream, promptTokens: 4)
        }
        let holder = try #require(
            scenario.stream
                ? payloads.first { $0["type"]?.string == "message_delta" }?["delta"] : payloads.last)
        #expect(holder["stop_reason"]?.string != nil)
        expectField(holder["oiu_stop_detail"], in: text, scenario: scenario)
    }

    /// Responses puts the field next to the reason why the response is incomplete.
    @Test(arguments: Scenario.all)
    func responses(scenario: Scenario) async throws {
        let (payloads, text) = try await run(scenario) {
            OpenAIResponsesResponse(
                writer: $0, model: "test", stream: scenario.stream, includeReasoningSummary: false)
        }
        let last = try #require(payloads.last)
        let response = try #require(scenario.stream ? last["response"] : last)
        expectField(response["incomplete_details"]?["oiu_stop_detail"], in: text, scenario: scenario)
    }
}
