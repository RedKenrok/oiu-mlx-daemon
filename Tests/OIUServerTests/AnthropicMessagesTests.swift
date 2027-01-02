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

/// Verifies Anthropic Messages request parsing, authentication, error envelopes, streaming/JSON responses, and prompt equivalence with Chat Completions.
struct AnthropicMessagesTests {
    /// Parses a multi-turn Anthropic request with system blocks, tools, cache_control, thinking, and mixed tool results.
    @Test func parsesMultiTurnToolAndThinkingRequest() throws {
        let body = #"""
            {
              "model": "coder",
              "max_tokens": 1024,
              "stream": true,
              "temperature": 0.2,
              "top_p": 0.9,
              "cache_control": {"type": "ephemeral"},
              "metadata": {"user_id": "session-42"},
              "thinking": {"type": "enabled", "budget_tokens": 2048},
              "output_config": {"effort": "medium"},
              "system": [
                {"type": "text", "text": "You are a coding assistant.", "cache_control": {"type": "ephemeral"}}
              ],
              "tools": [
                {
                  "name": "bash",
                  "description": "Run a shell command",
                  "input_schema": {
                    "type": "object",
                    "properties": {"zeta": {"type": "string"}, "alpha": {"type": "integer"}},
                    "required": ["zeta"]
                  }
                }
              ],
              "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Context.\n\n", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "List files."}]},
                {
                  "role": "assistant",
                  "content": [
                    {"type": "thinking", "thinking": "I will run ls.", "signature": "sig123"},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "Running ls."},
                    {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"zeta": "ls", "alpha": 1}}
                  ]
                },
                {
                  "role": "user",
                  "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": false, "content": [{"type": "text", "text": "README.md"}, {"type": "text", "text": "Notice"}]},
                    {"type": "text", "text": "Now summarize."}
                  ]
                }
              ]
            }
            """#

        let parsed = try AnthropicRequest.parse(Data(body.utf8))
        #expect(parsed.model == "coder")
        #expect(parsed.maxTokens == 1024)
        #expect(parsed.stream == true)
        #expect(parsed.temperature == 0.2)
        #expect(parsed.topP == 0.9)
        #expect(parsed.promptCacheKey == "session-42")
        #expect(parsed.reasoningEffort == "medium")
        #expect(parsed.thinkingRequested == true)

        // Key order in input_schema must survive conversion to OpenAI tool parameters.
        let toolSchema = try #require(parsed.tools?.first?["function"]?["parameters"])
        #expect(
            toolSchema.serialized
                == #"{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}},"required":["zeta"]}"#
        )

        #expect(parsed.messages.map { $0["role"]?.string } == ["system", "user", "assistant", "tool", "user"])
        #expect(parsed.messages[0]["content"]?.string == "You are a coding assistant.")
        #expect(parsed.messages[1]["content"]?.string == "Context.\n\nList files.")
        #expect(parsed.messages[2]["reasoning_content"]?.string == "I will run ls.")
        #expect(parsed.messages[2]["content"]?.string == "Running ls.")
        #expect(
            parsed.messages[2]["tool_calls"]?.array?.first?["function"]?["arguments"]?.string
                == #"{"zeta":"ls","alpha":1}"#)
        #expect(parsed.messages[3]["tool_call_id"]?.string == "toolu_1")
        #expect(parsed.messages[3]["content"]?.string == "README.md\n\nNotice")
        #expect(parsed.messages[4]["content"]?.string == "Now summarize.")
    }

    /// Handles thinking switches, tool_choice none, optional max_tokens for count_tokens, and unsupported block rejections.
    @Test func validatesThinkingToolChoiceAndUnsupportedBlocks() throws {
        let disabled = try AnthropicRequest.parse(
            Data(
                #"{"model":"m","max_tokens":16,"thinking":{"type":"disabled"},"tools":[{"name":"f","input_schema":{"type":"object"}}],"tool_choice":{"type":"none"},"messages":[{"role":"user","content":"hi"}]}"#
                    .utf8))
        #expect(disabled.reasoningEffort == "none")
        #expect(disabled.thinkingRequested == false)
        #expect(disabled.tools == nil)

        // count_tokens omits max_tokens, whereas /v1/messages requires it.
        let countRequest = Data(#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#.utf8)
        #expect(throws: APIError.self) { _ = try AnthropicRequest.parse(countRequest, requireMaxTokens: true) }
        let counted = try AnthropicRequest.parse(countRequest, requireMaxTokens: false)
        #expect(counted.maxTokens == nil)

        // Documents and compaction blocks are refused.
        for blockType in ["document", "compaction"] {
            let bad = Data(
                #"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"\#(blockType)"}]}]}"#.utf8
            )
            #expect(throws: APIError.self) { _ = try AnthropicRequest.parse(bad) }
        }
    }

    /// Formats errors in the Anthropic envelope and marks context-window rejections with "prompt is too long".
    @Test func formatsAnthropicErrorEnvelopes() {
        let contextError = APIError.contextLengthExceeded(promptTokens: 40_000, contextWindow: 32_768).json(
            for: .anthropicMessages)
        #expect(contextError["type"]?.string == "error")
        #expect(contextError["error"]?["type"]?.string == "invalid_request_error")
        #expect(contextError["error"]?["message"]?.string?.lowercased().contains("prompt is too long") == true)

        #expect(
            APIError.invalidAPIKey.json(for: .anthropicMessages)["error"]?["type"]?.string == "authentication_error")
        #expect(
            APIError.modelNotFound("x").json(for: .anthropicMessages)["error"]?["type"]?.string == "not_found_error")
        #expect(APIError.queueFull.json(for: .anthropicMessages)["error"]?["type"]?.string == "rate_limit_error")
        #expect(APIError.memoryPressure.json(for: .anthropicMessages)["error"]?["type"]?.string == "overloaded_error")
        #expect(APIError.server("boom").json(for: .anthropicMessages)["error"]?["type"]?.string == "api_error")
    }

    /// Accepts both x-api-key and Bearer tokens on Anthropic endpoints, and only Bearer on OpenAI endpoints.
    @Test func authenticatesAnthropicWithXApiKeyOrBearer() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("ModelA")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "model.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent(file))
        }
        let keyFile = root.appendingPathComponent("key.txt")
        try Data("top-secret-key\n".utf8).write(to: keyFile)
        var configuration = Configuration()
        configuration.model = folder.path
        configuration.tls = Configuration.TLS(
            address: "127.0.0.1", port: 8443, certificate: "/unused", key: "/unused", apiKeyFile: keyFile.path)
        let server = try Server(configuration: configuration, sockets: nil)

        var xApiKeyHead = HTTPRequestHead(version: .http1_1, method: .POST, uri: "/v1/messages")
        xApiKeyHead.headers.add(name: "x-api-key", value: "top-secret-key")
        #expect(server.authorised(xApiKeyHead, format: .anthropicMessages))
        #expect(!server.authorised(xApiKeyHead, format: .openAIChat))

        var bearerHead = HTTPRequestHead(version: .http1_1, method: .POST, uri: "/v1/messages")
        bearerHead.headers.add(name: "Authorization", value: "Bearer top-secret-key")
        #expect(server.authorised(bearerHead, format: .anthropicMessages))
        #expect(server.authorised(bearerHead, format: .openAIChat))

        var wrongHead = HTTPRequestHead(version: .http1_1, method: .POST, uri: "/v1/messages")
        wrongHead.headers.add(name: "x-api-key", value: "wrong-key")
        #expect(!server.authorised(wrongHead, format: .anthropicMessages))
    }

    /// Streams Anthropic SSE events with signed thinking blocks, tool_use JSON deltas, and split uncached/cached usage.
    @Test func streamsThinkingTextToolsAndSplitUsage() async throws {
        let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let response = AnthropicResponse(
            writer: ResponseWriter(outbound: outbound), model: "coder", stream: true, promptTokens: 100)
        await response.start()
        await response.event(.reasoning("plan "))
        await response.event(.reasoning("step"))
        await response.event(.content("Done."))
        await response.event(.toolCall(name: "bash", arguments: #"{"cmd":"ls"}"#))
        let stopReason = await response.finish(
            GenerationSummary(promptTokens: 100, generatedTokens: 15, reasoningTokens: 6, reusedTokens: 70))
        #expect(stopReason == "tool_use")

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

        let names = events.map(\.name)
        #expect(
            names == [
                "message_start",
                "content_block_start", "content_block_delta", "content_block_delta", "content_block_delta",
                "content_block_stop",
                "content_block_start", "content_block_delta", "content_block_stop",
                "content_block_start", "content_block_delta", "content_block_stop",
                "message_delta", "message_stop",
            ])

        // Thinking block must emit a non-empty signature_delta before closing so uio accepts replay.
        #expect(events[1].json["content_block"]?["type"]?.string == "thinking")
        #expect(events[4].json["delta"]?["type"]?.string == "signature_delta")
        let streamSignature = try #require(events[4].json["delta"]?["signature"]?.string)
        #expect(!streamSignature.isEmpty)

        // Tool block streams valid JSON object input via input_json_delta.
        #expect(events[9].json["content_block"]?["type"]?.string == "tool_use")
        #expect(events[10].json["delta"]?["type"]?.string == "input_json_delta")
        #expect(events[10].json["delta"]?["partial_json"]?.string == #"{"cmd":"ls"}"#)

        // message_delta reports uncached input_tokens (100 - 70 = 30) and cache_read_input_tokens (70).
        let finalDelta = events[12].json
        #expect(finalDelta["delta"]?["stop_reason"]?.string == "tool_use")
        #expect(finalDelta["usage"]?["input_tokens"]?.int == 30)
        #expect(finalDelta["usage"]?["cache_read_input_tokens"]?.int == 70)
        #expect(finalDelta["usage"]?["cache_creation_input_tokens"]?.int == 0)
        #expect(finalDelta["usage"]?["output_tokens"]?.int == 15)
    }

    /// Writes a non-streaming Anthropic message JSON with signed thinking, object tool input, and max_tokens stop reason.
    @Test func writesNonStreamingMessageAndErrors() async throws {
        let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let response = AnthropicResponse(
            writer: ResponseWriter(outbound: outbound), model: "coder", stream: false, promptTokens: 50)
        await response.event(.reasoning("thought"))
        await response.event(.content("answer"))
        let stopReason = await response.finish(
            GenerationSummary(promptTokens: 50, generatedTokens: 10, finish: .length, reusedTokens: 20))
        #expect(stopReason == "max_tokens")

        var bodyText = ""
        for await part in sink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part { bodyText += String(buffer: buffer) }
        }
        let json = try OrderedJSON.parse(bodyText)
        #expect(json["type"]?.string == "message")
        #expect(json["stop_reason"]?.string == "max_tokens")
        #expect(json["usage"]?["input_tokens"]?.int == 30)
        #expect(json["usage"]?["cache_read_input_tokens"]?.int == 20)
        #expect(json["usage"]?["output_tokens"]?.int == 10)
        let blocks = try #require(json["content"]?.array)
        #expect(blocks.count == 2)
        #expect(blocks[0]["type"]?.string == "thinking")
        #expect(blocks[0]["thinking"]?.string == "thought")
        let jsonSignature = try #require(blocks[0]["signature"]?.string)
        #expect(!jsonSignature.isEmpty)
        #expect(blocks[1]["type"]?.string == "text")
        #expect(blocks[1]["text"]?.string == "answer")

        // Post-stream failure emits an SSE error event in the Anthropic envelope.
        let (errorOutbound, errorSink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let errorResponse = AnthropicResponse(
            writer: ResponseWriter(outbound: errorOutbound), model: "coder", stream: true, promptTokens: 10)
        await errorResponse.start()
        await errorResponse.fail(.gpuOutOfMemory(promptTokens: 10))
        var sawErrorEvent = false
        for await part in errorSink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part {
                let text = String(buffer: buffer)
                if text.hasPrefix("event: error\n") {
                    let payload = try OrderedJSON.parse(
                        String(text.split(separator: "\n")[1].dropFirst("data: ".count)))
                    #expect(payload["type"]?.string == "error")
                    #expect(payload["error"]?["type"]?.string == "overloaded_error")
                    sawErrorEvent = true
                }
            }
        }
        #expect(sawErrorEvent)
    }

    /// Confirms that the same multi-turn tool conversation renders to identical tokens across Chat Completions and Anthropic Messages.
    @Test func rendersIdenticalPromptTokensAsChatCompletions() async throws {
        // Use a real Qwen3.5 checkpoint when available on the developer's Mac; otherwise fall back to a synthetic checkpoint.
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

        let openAIBody = #"""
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

        let openAIRequest = try ChatRequest.parse(Data(openAIBody.utf8))
        let anthropicRequest = try AnthropicRequest.parse(Data(anthropicBody.utf8))

        let openAIPrompt = try renderer.render(openAIRequest)
        let anthropicPrompt = try renderer.render(anthropicRequest)
        #expect(openAIPrompt.tokens == anthropicPrompt.tokens)
        #expect(openAIPrompt.primedReasoning == anthropicPrompt.primedReasoning)
        #expect(openAIPrompt.snapshotPoints == anthropicPrompt.snapshotPoints)
    }

    /// Anthropic `output_config.format` parses `json_schema`, `json_object`, and `text` into
    /// `ChatRequest.structuredOutput` and rejects invalid schemas with HTTP 400.
    @Test func parsesAnthropicOutputConfigFormat() throws {
        let validBody = #"""
            {
              "model": "test",
              "max_tokens": 64,
              "messages": [{"role": "user", "content": "Return JSON"}],
              "output_config": {
                "effort": "low",
                "format": {
                  "type": "json_schema",
                  "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "integer"}},
                    "required": ["answer"],
                    "additionalProperties": false
                  }
                }
              }
            }
            """#
        let parsed = try AnthropicRequest.parse(Data(validBody.utf8))
        #expect(parsed.reasoningEffort == "low")
        if case .jsonSchema(_, let schema, _) = parsed.structuredOutput {
            #expect(schema["required"]?.array?.first?.string == "answer")
        } else {
            Issue.record("expected .jsonSchema structuredOutput, got \(parsed.structuredOutput)")
        }

        let invalidBody = #"""
            {
              "model": "test",
              "max_tokens": 64,
              "messages": [{"role": "user", "content": "Return JSON"}],
              "output_config": {
                "format": {"type": "json_schema", "schema": {"type": "bogus_type"}}
              }
            }
            """#
        #expect(throws: APIError.self) {
            _ = try AnthropicRequest.parse(Data(invalidBody.utf8))
        }
    }
}
