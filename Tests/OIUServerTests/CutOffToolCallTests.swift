import NIOCore
import NIOHTTP1
import Testing

@testable import OIUProtocol
@testable import OIUServer

/// Checks what clients of the three APIs see when the token limit or the loop detector ends a response inside a tool call.
struct CutOffToolCallTests {
    /// One way to end a response early, with or without a finished call before the open one.
    struct Scenario: Sendable, CustomTestStringConvertible {
        let stream: Bool
        let finish: GenerationSummary.Finish
        let finishedCallFirst: Bool
        var testDescription: String {
            "stream=\(stream) finish=\(finish.rawValue) finishedCallFirst=\(finishedCallFirst)"
        }
        /// The names of the calls that a client may run.
        var finishedNames: [String] { finishedCallFirst ? ["first"] : [] }

        static let all = [true, false].flatMap { stream in
            [GenerationSummary.Finish.length, .loop].flatMap { finish in
                [true, false].map { Scenario(stream: stream, finish: finish, finishedCallFirst: $0) }
            }
        }
    }

    /// Sends the events of `scenario` to the response that `makeResponse` builds, and returns its finish reason and every JSON payload.
    private func run(
        _ scenario: Scenario, makeResponse: (ResponseWriter) -> any GenerationResponse
    ) async throws -> (reason: String, payloads: [OrderedJSON]) {
        let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let response = makeResponse(ResponseWriter(outbound: outbound))
        if scenario.stream { await response.start() }
        if scenario.finishedCallFirst {
            await response.event(.toolCallStart(index: 0, id: "call_first", name: "first"))
            await response.event(.toolCallArgumentsDelta(index: 0, delta: "{}"))
            await response.event(.toolCallFinish(index: 0))
        }
        let index = scenario.finishedCallFirst ? 1 : 0
        await response.event(.toolCallStart(index: index, id: "call_open", name: "open"))
        await response.event(.toolCallArgumentsDelta(index: index, delta: #"{"command":"rm -rf bu"#))
        let reason = await response.finish(
            GenerationSummary(promptTokens: 4, generatedTokens: 9, finish: scenario.finish))

        var payloads: [OrderedJSON] = []
        for await part in sink {
            if case .end = part { break }
            guard case .body(.byteBuffer(let buffer)) = part else { continue }
            let body = String(buffer: buffer)
            guard scenario.stream else {
                payloads.append(try OrderedJSON.parse(body))
                continue
            }
            for line in body.split(separator: "\n") where line.hasPrefix("data: ") && line != "data: [DONE]" {
                payloads.append(try OrderedJSON.parse(String(line.dropFirst("data: ".count))))
            }
        }
        return (reason, payloads)
    }

    /// Chat Completions ends with `length`, and a single JSON response leaves out the open call.
    @Test(arguments: Scenario.all)
    func chatCompletionsReportsLength(scenario: Scenario) async throws {
        let (reason, payloads) = try await run(scenario) {
            ChatResponse(writer: $0, model: "test", stream: scenario.stream, includeUsage: false)
        }
        #expect(reason == "length")
        let choice = try #require(payloads.last?["choices"]?.array?.first)
        #expect(choice["finish_reason"]?.string == "length")
        if !scenario.stream {
            let calls = choice["message"]?["tool_calls"]?.array ?? []
            #expect(calls.compactMap { $0["function"]?["name"]?.string } == scenario.finishedNames)
        }
    }

    /// Anthropic Messages ends with `max_tokens`, and a single JSON response leaves out the open call.
    @Test(arguments: Scenario.all)
    func anthropicMessagesReportsMaxTokens(scenario: Scenario) async throws {
        let (reason, payloads) = try await run(scenario) {
            AnthropicResponse(writer: $0, model: "test", stream: scenario.stream, promptTokens: 4)
        }
        #expect(reason == "max_tokens")
        if scenario.stream {
            let delta = payloads.first { $0["type"]?.string == "message_delta" }
            #expect(delta?["delta"]?["stop_reason"]?.string == "max_tokens")
        } else {
            let message = try #require(payloads.last)
            #expect(message["stop_reason"]?.string == "max_tokens")
            #expect((message["content"]?.array ?? []).compactMap { $0["name"]?.string } == scenario.finishedNames)
        }
    }

    /// Responses ends as `incomplete`, and neither its output nor its events hold the open call as a finished item.
    @Test(arguments: Scenario.all)
    func responsesReportsIncomplete(scenario: Scenario) async throws {
        let (reason, payloads) = try await run(scenario) {
            OpenAIResponsesResponse(
                writer: $0, model: "test", stream: scenario.stream, includeReasoningSummary: false)
        }
        #expect(reason == "length")
        let last = try #require(payloads.last)
        let response = try #require(scenario.stream ? last["response"] : last)
        #expect(response["status"]?.string == "incomplete")
        #expect((response["output"]?.array ?? []).compactMap { $0["name"]?.string } == scenario.finishedNames)
        if scenario.stream {
            #expect(last["type"]?.string == "response.incomplete")
            for type in ["response.output_item.done", "response.function_call_arguments.done"] {
                let names = payloads.filter { $0["type"]?.string == type }
                    .compactMap { ($0["item"] ?? $0)["name"]?.string }
                #expect(names == scenario.finishedNames)
            }
        }
    }
}
