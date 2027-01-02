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

/// Exercise the HTTP writer without a model or a network connection.
struct ResponseTests {
    /// A client can disconnect before either finish or fail has a chance to run.
    @Test func cancelledStreamReleasesWriter() async {
        let (outbound, _) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        weak var releasedWriter: ResponseWriter?
        do {
            let writer = ResponseWriter(outbound: outbound)
            releasedWriter = writer
            let response = ChatResponse(writer: writer, model: "test", stream: true, includeUsage: false)
            await response.start()
            await withTaskGroup(of: Void.self) { tasks in
                tasks.addTask { await response.keepAlive() }
                tasks.cancelAll()
            }
        }
        #expect(releasedWriter == nil)
    }

    /// Streaming and single responses must agree on tool order, finish reason and usage.
    @Test(arguments: [true, false])
    func sendsToolCallsAndUsage(stream: Bool) async throws {
        let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let response = ChatResponse(
            writer: ResponseWriter(outbound: outbound), model: "test", stream: stream, includeUsage: true)
        if stream { await response.start() }
        await response.event(.reasoning("a"))
        await response.event(.content("b"))
        for name in ["first", "second"] {
            await response.event(.toolCall(name: name, arguments: "{}"))
        }
        let reason = await response.finish(GenerationSummary(promptTokens: 2, generatedTokens: 3))
        #expect(reason == "tool_calls")
        var frames: [OrderedJSON] = []
        for await part in sink {
            if case .end = part { break }
            guard case .body(.byteBuffer(let buffer)) = part else { continue }
            let body = String(buffer: buffer)
            if body == "data: [DONE]\n\n" { continue }
            frames.append(try OrderedJSON.parse(stream ? String(body.dropFirst(6)) : body))
        }
        #expect(frames.last?["usage"]?["total_tokens"]?.int == 5)
        let choices = frames.compactMap { $0["choices"]?.array?.first }
        #expect(choices.last?["finish_reason"]?.string == "tool_calls")
        let messages = choices.compactMap { $0[stream ? "delta" : "message"] }
        #expect(messages.compactMap { $0["reasoning_content"]?.string }.joined() == "a")
        #expect(messages.compactMap { $0["content"]?.string }.joined() == "b")
        let calls = messages.flatMap { $0["tool_calls"]?.array ?? [] }
        #expect(calls.compactMap { $0["function"]?["name"]?.string } == ["first", "second"])
        #expect(calls.compactMap { $0["index"]?.int } == (stream ? [0, 1] : []))
    }

    /// Incremental SHA-256 thinking signatures in streaming Anthropic responses match the full-text signature,
    /// and non-streaming responses collect multiple thinking and text pieces in place.
    @Test(arguments: [true, false])
    func anthropicIncrementalSignatureAndCollectedBlocks(stream: Bool) async throws {
        let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let response = AnthropicResponse(
            writer: ResponseWriter(outbound: outbound), model: "test", stream: stream, promptTokens: 4)
        if stream { await response.start() }
        let pieces = ["first ", "thought ", "segment"]
        for piece in pieces { await response.event(.reasoning(piece)) }
        await response.event(.content("hello "))
        await response.event(.content("world"))
        await response.event(.toolCall(name: "run", arguments: #"{"cmd":"ls"}"#))
        _ = await response.finish(GenerationSummary(promptTokens: 4, generatedTokens: 6))

        let expectedSignature = AnthropicResponse.signature(for: pieces.joined())
        var bodyChunks: [String] = []
        for await part in sink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part { bodyChunks.append(String(buffer: buffer)) }
        }
        let fullOutput = bodyChunks.joined()
        if stream {
            #expect(fullOutput.contains(#""signature":"\#(expectedSignature)""#))
            #expect(fullOutput.contains(#""text":"world""#))
        } else {
            let parsed = try OrderedJSON.parse(fullOutput)
            let blocks = try #require(parsed["content"]?.array)
            #expect(blocks.count == 3)
            #expect(blocks[0]["thinking"]?.string == "first thought segment")
            #expect(blocks[0]["signature"]?.string == expectedSignature)
            #expect(blocks[1]["text"]?.string == "hello world")
            #expect(blocks[2]["name"]?.string == "run")
        }
    }

    /// OpenAI Responses streaming and non-streaming output items preserve full text when appended in place.
    @Test(arguments: [true, false])
    func openAIResponsesInPlaceBuffersPreserveFullText(stream: Bool) async throws {
        let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let response = OpenAIResponsesResponse(
            writer: ResponseWriter(outbound: outbound), model: "test", stream: stream, includeReasoningSummary: true)
        if stream { await response.start() }
        await response.event(.reasoning("step 1, "))
        await response.event(.reasoning("step 2"))
        await response.event(.content("answer "))
        await response.event(.content("body"))
        _ = await response.finish(GenerationSummary(promptTokens: 3, generatedTokens: 5))

        var chunks: [String] = []
        for await part in sink {
            if case .end = part { break }
            if case .body(.byteBuffer(let buffer)) = part { chunks.append(String(buffer: buffer)) }
        }
        let output = chunks.joined()
        if stream {
            #expect(output.contains(#""text":"step 1, step 2""#))
            #expect(output.contains(#""text":"answer body""#))
        } else {
            let parsed = try OrderedJSON.parse(output)
            let items = try #require(parsed["output"]?.array)
            #expect(items.count == 2)
            #expect(items[0]["content"]?.array?.first?["text"]?.string == "step 1, step 2")
            #expect(items[1]["content"]?.array?.first?["text"]?.string == "answer body")
        }
    }

    /// ReasoningTokenCounter flushes in bounded chunks at whitespace boundaries and counts every token.
    @Test func reasoningTokenCounterFlushesIncrementally() {
        var flushedChunks: [String] = []
        var counter = ReasoningTokenCounter(flushThresholdBytes: 16, hardLimitBytes: 32) { chunk in
            flushedChunks.append(chunk)
            return chunk.split(separator: " ").count
        }
        for index in 0..<10 {
            counter.append("word\(index) ")
        }
        let total = counter.finish()
        #expect(total == 10)
        #expect(flushedChunks.count >= 3)
        #expect(flushedChunks.allSatisfy { $0.utf8.count <= 32 })
    }

    /// Recording many requests in a tight burst produces unique files without overwriting earlier bodies.
    @Test func recordedRequestsNeverOverwriteInRapidBurst() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("oiu-record-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let modelDirectory = directory.appendingPathComponent("ModelA")
        try FileManager.default.createDirectory(at: modelDirectory, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "weights.safetensors"] {
            try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDirectory.appendingPathComponent(file))
        }

        var configuration = Configuration()
        configuration.model = modelDirectory.path
        configuration.cacheDirectory = directory.appendingPathComponent("cache").path
        configuration.socket = directory.appendingPathComponent("oiu.sock").path
        configuration.recordRequests = true
        let server = try Server(configuration: configuration, sockets: nil)

        for index in 0..<50 {
            server.record(Data("{\"i\":\(index)}".utf8))
        }
        let requestsDir = directory.appendingPathComponent("cache/requests")
        let files = try FileManager.default.contentsOfDirectory(atPath: requestsDir.path)
        #expect(files.count == 50)
    }

    /// Coalesces consecutive content and reasoning deltas while a slow consumer is busy and
    /// preserves exact text and tool-call boundaries.
    @Test func streamingEventCoalescerMergesDeltasUnderBackpressure() async {
        actor Collector {
            var events: [EngineEvent] = []
            func append(_ event: EngineEvent) async {
                if events.isEmpty {
                    // Simulate one slow write so subsequent tokens queue and coalesce.
                    try? await Task.sleep(for: .milliseconds(30))
                }
                events.append(event)
            }
        }
        let collector = Collector()
        let coalescer = StreamingEventCoalescer(maxBufferedBytes: 64 * 1024) { event in
            await collector.append(event)
        }
        await coalescer.push(.content("a"))
        for piece in ["b", "c", "d", "e", "f"] {
            await coalescer.push(.content(piece))
        }
        await coalescer.push(.reasoning("r1"))
        await coalescer.push(.reasoning("r2"))
        await coalescer.push(.toolCall(name: "run", arguments: "{}"))
        await coalescer.push(.content("tail"))
        await coalescer.finish()

        let received = await collector.events
        // Fewer delivered events than the 10 pushed events because queued deltas merged.
        #expect(received.count < 10)
        var joinedContent = ""
        var joinedReasoning = ""
        var toolNames: [String] = []
        for event in received {
            switch event {
            case .content(let text), .contentWithLogprobs(let text, _): joinedContent += text
            case .reasoning(let text): joinedReasoning += text
            case .toolCall(let name, _), .toolCallStart(_, _, let name): toolNames.append(name)
            case .toolCallArgumentsDelta, .toolCallFinish: break
            }
        }
        #expect(joinedContent == "abcdef" + "tail")
        #expect(joinedReasoning == "r1r2")
        #expect(toolNames == ["run"])
    }

    /// Formats OpenAI `choices[0].logprobs.content` entries in both streaming and non-streaming chat responses.
    @Test func chatResponseSerializesLogprobsStreamingAndNonStreaming() async throws {
        let entry = TokenLogProbability(
            token: "hi",
            logprob: -0.25,
            bytes: [104, 105],
            topLogprobs: [
                TopTokenLogProbability(token: "hi", logprob: -0.25, bytes: [104, 105]),
                TopTokenLogProbability(token: "hey", logprob: -1.5, bytes: [104, 101, 121]),
            ])

        // 1. Non-streaming JSON response includes choices[0].logprobs.content.
        let bufferedTransport = RecordingTransport()
        let bufferedWriter = ResponseWriter(transport: bufferedTransport)
        let buffered = ChatResponse(
            writer: bufferedWriter, model: "demo", stream: false, includeUsage: false, includeLogprobs: true)
        await buffered.event(.contentWithLogprobs("hi", [entry]))
        await buffered.finish(GenerationSummary(promptTokens: 3, generatedTokens: 1))

        let bufferedBody = await bufferedTransport.joinedBody()
        let parsed = try OrderedJSON.parse(bufferedBody)
        let choice = try #require(parsed["choices"]?.array?.first)
        let contentLP = try #require(choice["logprobs"]?["content"]?.array)
        #expect(contentLP.count == 1)
        #expect(contentLP[0]["token"]?.string == "hi")
        #expect(contentLP[0]["bytes"]?.array?.compactMap(\.int) == [104, 105])
        #expect(contentLP[0]["top_logprobs"]?.array?.count == 2)

        // 2. Streaming SSE response includes logprobs on content delta chunks and null on role/finish chunks.
        let streamTransport = RecordingTransport()
        let streamWriter = ResponseWriter(transport: streamTransport)
        let streamed = ChatResponse(
            writer: streamWriter, model: "demo", stream: true, includeUsage: false, includeLogprobs: true)
        await streamed.start()
        await streamed.event(.contentWithLogprobs("hi", [entry]))
        await streamed.finish(GenerationSummary(promptTokens: 3, generatedTokens: 1))

        let streamBody = await streamTransport.joinedBody()
        let frames = streamBody.split(separator: "\n").filter { $0.hasPrefix("data: {") }
        #expect(frames.count == 3)
        let roleChunk = try OrderedJSON.parse(String(frames[0].dropFirst("data: ".count)))
        #expect(roleChunk["choices"]?.array?.first?["logprobs"] == .null)
        let contentChunk = try OrderedJSON.parse(String(frames[1].dropFirst("data: ".count)))
        let streamedLP = try #require(contentChunk["choices"]?.array?.first?["logprobs"]?["content"]?.array)
        #expect(streamedLP.count == 1)
        #expect(streamedLP[0]["token"]?.string == "hi")
        let finishChunk = try OrderedJSON.parse(String(frames[2].dropFirst("data: ".count)))
        #expect(finishChunk["choices"]?.array?.first?["logprobs"] == .null)
    }

    /// Verifies that incremental tool-call lifecycle events stream argument deltas cleanly across
    /// Chat Completions, OpenAI Responses, and Anthropic Messages.
    @Test func incrementalToolCallsStreamAcrossAllThreeAPIs() async throws {
        let events: [EngineEvent] = [
            .toolCallStart(index: 0, id: "call_inc1", name: "bash"),
            .toolCallArgumentsDelta(index: 0, delta: #"{"cmd":""#),
            .toolCallArgumentsDelta(index: 0, delta: #"ls -la"}"#),
            .toolCallFinish(index: 0),
        ]

        // 1. OpenAI Chat Completions
        let chatTransport = RecordingTransport()
        let chat = ChatResponse(
            writer: ResponseWriter(transport: chatTransport), model: "demo", stream: true, includeUsage: false)
        await chat.start()
        for event in events { await chat.event(event) }
        let chatFinish = await chat.finish(GenerationSummary(promptTokens: 4, generatedTokens: 4))
        #expect(chatFinish == "tool_calls")
        let chatBody = await chatTransport.joinedBody()
        #expect(chatBody.contains(#""name":"bash","arguments":"""#))
        #expect(chatBody.contains(#""arguments":"{\"cmd\":\""#))
        #expect(chatBody.contains(#""arguments":"ls -la\"}"#))

        // 2. OpenAI Responses
        let respTransport = RecordingTransport()
        let responses = OpenAIResponsesResponse(
            writer: ResponseWriter(transport: respTransport), model: "demo", stream: true,
            includeReasoningSummary: false)
        await responses.start()
        for event in events { await responses.event(event) }
        let respFinish = await responses.finish(GenerationSummary(promptTokens: 4, generatedTokens: 4))
        #expect(respFinish == "tool_calls")
        let respBody = await respTransport.joinedBody()
        #expect(respBody.contains("event: response.function_call_arguments.delta"))
        #expect(respBody.contains("event: response.function_call_arguments.done"))
        #expect(respBody.contains(#""arguments":"{\"cmd\":\"ls -la\"}""#))

        // 3. Anthropic Messages
        let anthTransport = RecordingTransport()
        let anthropic = AnthropicResponse(
            writer: ResponseWriter(transport: anthTransport), model: "demo", stream: true, promptTokens: 4)
        await anthropic.start()
        for event in events { await anthropic.event(event) }
        let anthFinish = await anthropic.finish(GenerationSummary(promptTokens: 4, generatedTokens: 4))
        #expect(anthFinish == "tool_use")
        let anthBody = await anthTransport.joinedBody()
        #expect(anthBody.contains(#""type":"tool_use""#))
        #expect(anthBody.contains(#""type":"input_json_delta","partial_json":"{\"cmd\":\""#))
        #expect(anthBody.contains(#""type":"input_json_delta","partial_json":"ls -la\"}"#))
    }
}

/// Minimal `ResponseTransport` recording written body strings for protocol formatting tests.
private actor RecordingTransport: ResponseTransport {
    private var chunks: [String] = []

    func write(_ part: HTTPServerResponsePart) async throws {
        if case .body(.byteBuffer(var buffer)) = part,
            let text = buffer.readString(length: buffer.readableBytes)
        {
            chunks.append(text)
        }
    }

    nonisolated func close() {}

    func joinedBody() -> String {
        chunks.joined()
    }
}
