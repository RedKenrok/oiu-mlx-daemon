import Foundation
import NIOCore
import NIOHTTP1
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// Verifies OpenAI Responses API request parsing, stateless contract, streaming/JSON output, and three-way prompt equivalence.
struct OpenAIResponsesTests {
    /// Parses a multi-turn Responses request with instructions, flat tools, reasoning replay, merged assistant turns, and function outputs.
    @Test func parsesMultiTurnItemsToolsAndReasoning() throws {
        let body = #"""
            {
              "model": "coder",
              "store": false,
              "stream": true,
              "max_output_tokens": 512,
              "temperature": 0.1,
              "top_p": 0.95,
              "prompt_cache_key": "conv-99",
              "include": ["reasoning.encrypted_content"],
              "reasoning": {"effort": "high", "summary": "auto"},
              "instructions": "Be brief.",
              "tools": [
                {
                  "type": "function",
                  "name": "bash",
                  "description": "Run shell commands",
                  "strict": true,
                  "parameters": {
                    "type": "object",
                    "properties": {"zeta": {"type": "string"}, "alpha": {"type": "integer"}},
                    "required": ["zeta"]
                  }
                }
              ],
              "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Inspect the repo."}]},
                {
                  "type": "reasoning",
                  "encrypted_content": "opaque",
                  "summary": [{"type": "summary_text", "text": "Summary thought."}],
                  "content": [{"type": "reasoning_text", "text": "Full thought."}]
                },
                {"role": "assistant", "content": [{"type": "output_text", "text": "Running ls."}]},
                {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{\"zeta\":\"ls\",\"alpha\":1}"},
                {"type": "function_call_output", "call_id": "call_1", "output": [{"type": "input_text", "text": "README.md"}, {"type": "input_text", "text": "Late notice"}]},
                {"role": "developer", "content": "Continue carefully."}
              ]
            }
            """#

        let parsed = try ResponsesRequest.parse(Data(body.utf8))
        #expect(parsed.model == "coder")
        #expect(parsed.maxTokens == 512)
        #expect(parsed.stream == true)
        #expect(parsed.temperature == 0.1)
        #expect(parsed.topP == 0.95)
        #expect(parsed.promptCacheKey == "conv-99")
        #expect(parsed.reasoningEffort == "high")
        #expect(parsed.includeReasoningSummary == true)

        // Key order in tool parameters must survive flat-to-nested conversion.
        let parameters = try #require(parsed.tools?.first?["function"]?["parameters"])
        #expect(
            parameters.serialized
                == #"{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}},"required":["zeta"]}"#
        )

        #expect(parsed.messages.map { $0["role"]?.string } == ["system", "user", "assistant", "tool", "developer"])
        #expect(parsed.messages[0]["content"]?.string == "Be brief.")
        #expect(parsed.messages[1]["content"]?.string == "Inspect the repo.")
        #expect(parsed.messages[2]["reasoning_content"]?.string == "Full thought.")
        #expect(parsed.messages[2]["content"]?.string == "Running ls.")
        #expect(
            parsed.messages[2]["tool_calls"]?.array?.first?["function"]?["arguments"]?.string
                == #"{"zeta":"ls","alpha":1}"#)
        #expect(parsed.messages[3]["tool_call_id"]?.string == "call_1")
        #expect(parsed.messages[3]["content"]?.string == "README.md\n\nLate notice")
        #expect(parsed.messages[4]["content"]?.string == "Continue carefully.")
    }

    /// Refuses previous_response_id, compaction items, and unsupported media parts with HTTP 400, and handles string input and tool_choice none.
    @Test func enforcesStatelessContractAndRejectsUnsupportedItems() throws {
        let withPrevious = Data(#"{"model":"m","previous_response_id":"resp_123","input":"hi"}"#.utf8)
        let error = #expect(throws: APIError.self) { _ = try ResponsesRequest.parse(withPrevious) }
        #expect(error?.status == 400)
        #expect(error?.message.contains("previous_response_id") == true)

        let plain = try ResponsesRequest.parse(
            Data(
                #"{"model":"m","input":"hello","reasoning":{"effort":"none"},"tools":[{"type":"function","name":"f"}],"tool_choice":"none"}"#
                    .utf8))
        #expect(plain.messages.count == 1)
        #expect(plain.messages[0]["role"]?.string == "user")
        #expect(plain.messages[0]["content"]?.string == "hello")
        #expect(plain.tools == nil)
        #expect(plain.reasoningEffort == "none")
        #expect(plain.includeReasoningSummary == false)

        for unsupported in [
            #"{"model":"m","input":[{"role":"user","content":[{"type":"input_file","file_data":"data:application/pdf;base64,AA=="}]}]}"#,
            #"{"model":"m","input":[{"type":"compaction_trigger"}]}"#,
            #"{"model":"m","input":[{"type":"compaction"}]}"#,
        ] {
            #expect(throws: APIError.self) { _ = try ResponsesRequest.parse(Data(unsupported.utf8)) }
        }
    }

    /// Streams Responses SSE events for reasoning (with summary), assistant text, function calls, and completed usage.
    @Test func streamsReasoningMessageToolCallAndCompletedResponse() async throws {
        let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let response = OpenAIResponsesResponse(
            writer: ResponseWriter(outbound: outbound), model: "coder", stream: true, includeReasoningSummary: true)
        await response.start()
        await response.event(.reasoning("plan "))
        await response.event(.reasoning("step"))
        await response.event(.content("Hello."))
        await response.event(.toolCall(name: "bash", arguments: #"{"cmd":"ls"}"#))
        let finishReason = await response.finish(
            GenerationSummary(promptTokens: 120, generatedTokens: 25, reasoningTokens: 8, reusedTokens: 90))
        #expect(finishReason == "tool_calls")

        var events: [(name: String, json: OrderedJSON)] = []
        for await part in sink {
            if case .end = part { break }
            guard case .body(.byteBuffer(let buffer)) = part else { continue }
            let frame = String(buffer: buffer)
            let lines = frame.split(separator: "\n", omittingEmptySubsequences: true)
            let eventName = String(lines[0].dropFirst("event: ".count))
            let json = try OrderedJSON.parse(String(lines[1].dropFirst("data: ".count)))
            events.append((eventName, json))
        }

        #expect(events.first?.name == "response.created")
        #expect(events[1].name == "response.in_progress")
        #expect(events.last?.name == "response.completed")

        // Sequence numbers must increment monotonically from 0.
        let sequences = events.compactMap { $0.json["sequence_number"]?.int }
        #expect(sequences == Array(0..<events.count))

        let completed = try #require(events.last?.json["response"])
        #expect(completed["status"]?.string == "completed")
        #expect(completed["store"]?.bool == false)
        #expect(completed["usage"]?["input_tokens"]?.int == 120)
        #expect(completed["usage"]?["output_tokens"]?.int == 25)
        #expect(completed["usage"]?["total_tokens"]?.int == 145)
        #expect(completed["usage"]?["input_tokens_details"]?["cached_tokens"]?.int == 90)
        #expect(completed["usage"]?["output_tokens_details"]?["reasoning_tokens"]?.int == 8)

        let output = try #require(completed["output"]?.array)
        #expect(output.count == 3)
        #expect(output[0]["type"]?.string == "reasoning")
        #expect(output[0]["content"]?.array?.first?["text"]?.string == "plan step")
        #expect(output[0]["summary"]?.array?.first?["text"]?.string == "plan step")
        #expect(output[1]["type"]?.string == "message")
        #expect(output[1]["content"]?.array?.first?["text"]?.string == "Hello.")
        #expect(output[2]["type"]?.string == "function_call")
        #expect(output[2]["name"]?.string == "bash")
        #expect(output[2]["arguments"]?.string == #"{"cmd":"ls"}"#)
    }

    /// Emits response.incomplete for max_output_tokens, non-streaming JSON, empty output fallback, and response.failed on post-stream errors.
    @Test func handlesIncompleteNonStreamingEmptyOutputAndFailures() async throws {
        // Streaming incomplete response when generation hits max_output_tokens.
        let (incompleteOut, incompleteSink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let incompleteResponse = OpenAIResponsesResponse(
            writer: ResponseWriter(outbound: incompleteOut), model: "coder", stream: true,
            includeReasoningSummary: false)
        await incompleteResponse.start()
        await incompleteResponse.event(.content("partial"))
        let incompleteReason = await incompleteResponse.finish(
            GenerationSummary(promptTokens: 10, generatedTokens: 5, finish: .length))
        #expect(incompleteReason == "length")

        var lastEventName = ""
        var lastPayload: OrderedJSON?
        for await part in incompleteSink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part {
                let lines = String(buffer: buffer).split(separator: "\n", omittingEmptySubsequences: true)
                lastEventName = String(lines[0].dropFirst("event: ".count))
                lastPayload = try OrderedJSON.parse(String(lines[1].dropFirst("data: ".count)))
            }
        }
        #expect(lastEventName == "response.incomplete")
        #expect(lastPayload?["response"]?["status"]?.string == "incomplete")
        #expect(lastPayload?["response"]?["incomplete_details"]?["reason"]?.string == "max_output_tokens")

        // Non-streaming empty completion still emits one empty message item so uio accepts it.
        let (jsonOut, jsonSink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let jsonResponse = OpenAIResponsesResponse(
            writer: ResponseWriter(outbound: jsonOut), model: "coder", stream: false, includeReasoningSummary: false)
        _ = await jsonResponse.finish(GenerationSummary(promptTokens: 12, generatedTokens: 0))
        var jsonBody = ""
        for await part in jsonSink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part { jsonBody += String(buffer: buffer) }
        }
        let parsedJSON = try OrderedJSON.parse(jsonBody)
        #expect(parsedJSON["status"]?.string == "completed")
        #expect(parsedJSON["output"]?.array?.count == 1)
        #expect(parsedJSON["output"]?.array?.first?["type"]?.string == "message")

        // Post-stream failure emits response.failed with response.error.
        let (failOut, failSink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let failResponse = OpenAIResponsesResponse(
            writer: ResponseWriter(outbound: failOut), model: "coder", stream: true, includeReasoningSummary: false)
        await failResponse.start()
        await failResponse.fail(.gpuOutOfMemory(promptTokens: 100))
        var sawFailed = false
        for await part in failSink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part {
                let text = String(buffer: buffer)
                if text.hasPrefix("event: response.failed\n") {
                    let payload = try OrderedJSON.parse(
                        String(text.split(separator: "\n")[1].dropFirst("data: ".count)))
                    #expect(payload["response"]?["status"]?.string == "failed")
                    #expect(payload["response"]?["error"]?["code"]?.string == "insufficient_memory")
                    sawFailed = true
                }
            }
        }
        #expect(sawFailed)
    }

    /// Serializes per-token log probabilities on Responses `output_text` parts, deltas, and done events in both streaming and non-streaming modes.
    @Test func responsesSerializesLogprobsStreamingAndNonStreaming() async throws {
        let sample = [
            TokenLogProbability(
                token: "Hi",
                logprob: -0.25,
                bytes: "Hi".utf8.map(Int.init),
                topLogprobs: [
                    TopTokenLogProbability(token: "Hi", logprob: -0.25, bytes: "Hi".utf8.map(Int.init)),
                    TopTokenLogProbability(token: "Hello", logprob: -1.5, bytes: "Hello".utf8.map(Int.init)),
                ]),
            TokenLogProbability(
                token: "!",
                logprob: -0.1,
                bytes: "!".utf8.map(Int.init),
                topLogprobs: [
                    TopTokenLogProbability(token: "!", logprob: -0.1, bytes: "!".utf8.map(Int.init))
                ]),
        ]

        // Non-streaming JSON attaches `logprobs` to the `output_text` part.
        let (jsonOut, jsonSink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let jsonResponse = OpenAIResponsesResponse(
            writer: ResponseWriter(outbound: jsonOut),
            model: "coder",
            stream: false,
            includeReasoningSummary: false,
            includeLogprobs: true)
        await jsonResponse.event(.contentWithLogprobs("Hi", [sample[0]]))
        await jsonResponse.event(.contentWithLogprobs("!", [sample[1]]))
        _ = await jsonResponse.finish(GenerationSummary(promptTokens: 5, generatedTokens: 2))
        var jsonBody = ""
        for await part in jsonSink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part { jsonBody += String(buffer: buffer) }
        }
        let parsed = try OrderedJSON.parse(jsonBody)
        let partLogprobs = try #require(parsed["output"]?.array?.first?["content"]?.array?.first?["logprobs"]?.array)
        #expect(partLogprobs.count == 2)
        #expect(partLogprobs[0]["token"]?.string == "Hi")
        #expect(partLogprobs[0]["top_logprobs"]?.array?.count == 2)
        #expect(partLogprobs[1]["token"]?.string == "!")

        // Streaming SSE emits `logprobs` on `response.output_text.delta` and `response.output_text.done`.
        let (streamOut, streamSink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let streamResponse = OpenAIResponsesResponse(
            writer: ResponseWriter(outbound: streamOut),
            model: "coder",
            stream: true,
            includeReasoningSummary: false,
            includeLogprobs: true)
        await streamResponse.start()
        await streamResponse.event(.contentWithLogprobs("Hi!", sample))
        _ = await streamResponse.finish(GenerationSummary(promptTokens: 5, generatedTokens: 2))

        var deltaLogprobCount = 0
        var doneLogprobCount = 0
        for await part in streamSink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part {
                let text = String(buffer: buffer)
                for block in text.components(separatedBy: "\n\n") where !block.isEmpty {
                    let lines = block.split(separator: "\n", omittingEmptySubsequences: true)
                    guard lines.count >= 2 else { continue }
                    let eventName = String(lines[0].dropFirst("event: ".count))
                    let payload = try OrderedJSON.parse(String(lines[1].dropFirst("data: ".count)))
                    if eventName == "response.output_text.delta" {
                        deltaLogprobCount += payload["logprobs"]?.array?.count ?? 0
                    } else if eventName == "response.output_text.done" {
                        doneLogprobCount += payload["logprobs"]?.array?.count ?? 0
                    }
                }
            }
        }
        #expect(deltaLogprobCount == 2)
        #expect(doneLogprobCount == 2)
    }

    /// Confirms that the same multi-turn tool conversation produces identical prompt tokens across Chat Completions, Anthropic Messages, and OpenAI Responses.
    @Test func rendersIdenticalPromptTokensAcrossAllThreeAPIs() async throws {
        let localModelPath = Configuration.expand("~/Code/_models/Qwen3.5-0.8B-OptiQ-4bit")
        let temporaryRoot: URL?
        let modelDirectory: URL
        if FileManager.default.fileExists(atPath: localModelPath) {
            temporaryRoot = nil
            modelDirectory = URL(fileURLWithPath: localModelPath)
        } else {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            temporaryRoot = root
            modelDirectory = try LazyModelTests.makeCheckpoint(in: root, name: "TestTiktoken")
        }
        defer { if let temporaryRoot { try? FileManager.default.removeItem(at: temporaryRoot) } }

        let tokenizer = TokenizerBridge(upstream: try await TiktokenTokenizer.load(from: modelDirectory))
        let renderer = try PromptRenderer(modelDirectory: modelDirectory, tokenizer: tokenizer)

        let chatBody = #"""
            {
              "model": "coder",
              "reasoning_effort": "high",
              "tools": [
                {
                  "type": "function",
                  "function": {
                    "name": "bash",
                    "description": "Run shell commands",
                    "parameters": {
                      "type": "object",
                      "properties": {"cmd": {"type": "string"}},
                      "required": ["cmd"]
                    }
                  }
                }
              ],
              "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Check git status."},
                {
                  "role": "assistant",
                  "content": "Checking.",
                  "reasoning_content": "Need git status.",
                  "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"git status\"}"}}
                  ]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "clean"},
                {"role": "user", "content": "Thanks."}
              ]
            }
            """#

        let anthropicBody = #"""
            {
              "model": "coder",
              "max_tokens": 256,
              "thinking": {"type": "enabled", "budget_tokens": 1024},
              "output_config": {"effort": "high"},
              "system": "Be concise.",
              "tools": [
                {
                  "name": "bash",
                  "description": "Run shell commands",
                  "input_schema": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"]
                  }
                }
              ],
              "messages": [
                {"role": "user", "content": "Check git status."},
                {
                  "role": "assistant",
                  "content": [
                    {"type": "thinking", "thinking": "Need git status.", "signature": "sig"},
                    {"type": "text", "text": "Checking."},
                    {"type": "tool_use", "id": "call_1", "name": "bash", "input": {"cmd": "git status"}}
                  ]
                },
                {
                  "role": "user",
                  "content": [
                    {"type": "tool_result", "tool_use_id": "call_1", "content": "clean"},
                    {"type": "text", "text": "Thanks."}
                  ]
                }
              ]
            }
            """#

        let responsesBody = #"""
            {
              "model": "coder",
              "store": false,
              "reasoning": {"effort": "high"},
              "instructions": "Be concise.",
              "tools": [
                {
                  "type": "function",
                  "name": "bash",
                  "description": "Run shell commands",
                  "strict": true,
                  "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"]
                  }
                }
              ],
              "input": [
                {"role": "user", "content": "Check git status."},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Need git status."}]},
                {"role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
                {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{\"cmd\":\"git status\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "clean"},
                {"role": "user", "content": "Thanks."}
              ]
            }
            """#

        let chatPrompt = try renderer.render(try ChatRequest.parse(Data(chatBody.utf8)))
        let anthropicPrompt = try renderer.render(try AnthropicRequest.parse(Data(anthropicBody.utf8)))
        let responsesPrompt = try renderer.render(try ResponsesRequest.parse(Data(responsesBody.utf8)))

        #expect(responsesPrompt.tokens == chatPrompt.tokens)
        #expect(responsesPrompt.tokens == anthropicPrompt.tokens)
        #expect(responsesPrompt.primedReasoning == chatPrompt.primedReasoning)
        #expect(responsesPrompt.snapshotPoints == chatPrompt.snapshotPoints)
    }
}
