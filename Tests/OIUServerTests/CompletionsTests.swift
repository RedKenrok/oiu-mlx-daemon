import Foundation
import NIOCore
import NIOHTTP1
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// Checks `/v1/completions`: the request, the encoding of raw text, the response and the route.
struct CompletionsTests {
    /// Reads "<|a|>" as one special token, and adds the start token 1 when asked to.
    private struct MarkedTokenizer: PromptTokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            let pieces = text.components(separatedBy: "<|a|>").map { $0.unicodeScalars.map { Int($0.value) + 10 } }
            return (addSpecialTokens ? [1] : []) + pieces.joined(separator: [2])
        }
        func convertTokenToId(_ token: String) -> Int? { nil }
        var bosToken: String? { "<|a|>" }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
    }

    /// Parses a request body given as JSON text.
    private static func parse(_ body: String) throws -> ChatRequest {
        try CompletionRequest.parse(Data(body.utf8))
    }

    /// The shared fields keep their meaning, and `max_tokens` and `logprobs` follow the older API.
    @Test func readsTheFields() throws {
        let short = try Self.parse(
            #"{"model":"m","prompt":["a <think>\n"],"suffix":"","echo":false,"n":1,"best_of":1}"#)
        #expect(short.rawPrompt == "a <think>\n")
        #expect(short.messages.isEmpty)
        #expect(short.maxTokens == 16)
        #expect(!short.logprobs)
        #expect(short.rawSuffix == nil)
        // At the start of a file, only the text after the cursor exists.
        let start = try Self.parse(#"{"model":"m","prompt":"","suffix":"b"}"#)
        #expect(start.rawPrompt == "" && start.rawSuffix == "b")

        let full = try Self.parse(
            #"{"model":"m","prompt":"a","max_tokens":5,"logprobs":0,"temperature":0,"top_p":0.5,"top_k":3,"min_p":0.1,"seed":7,"presence_penalty":1,"frequency_penalty":0.5,"repetition_penalty":1.1,"stop":"x","stream":true,"stream_options":{"include_usage":true},"prompt_cache_key":"k"}"#
        )
        #expect(full.maxTokens == 5)
        #expect(full.logprobs && full.topLogprobs == 0)
        #expect(full.temperature == 0 && full.topP == 0.5 && full.topK == 3 && full.minP == 0.1 && full.seed == 7)
        #expect(full.presencePenalty == 1 && full.frequencyPenalty == 0.5 && full.repetitionPenalty == 1.1)
        #expect(full.stopSequences == ["x"])
        #expect(full.stream && full.includeUsage)
        #expect(full.promptCacheKey == "k")
    }

    /// Each refused value gives a 400 that names its field.
    @Test(arguments: [
        ("prompt", "null"), ("prompt", #""""#), ("prompt", "[]"), ("prompt", #"["a","b"]"#), ("prompt", "[1,2]"),
        ("prompt", "[[1,2]]"), ("suffix", "1"), ("echo", "true"), ("n", "2"), ("best_of", "2"),
        ("logprobs", "6"), ("logprobs", "true"), ("max_tokens", "0"), ("temperature", "-1"), ("stream", "1"),
        ("stream_options", "1"),
    ])
    func refusesUnsupportedValues(field: String, value: String) throws {
        let prompt = field == "prompt" ? "" : #""prompt":"a","#
        let error = #expect(throws: APIError.self) {
            try Self.parse("{\"model\":\"m\",\(prompt)\"\(field)\":\(value)}")
        }
        #expect(error?.status == 400)
        #expect(error?.message.contains("\"\(field)\"") == true)
    }

    /// Raw text reaches the model unchanged: no template, special tokens stay special, and the start token appears once.
    @Test func encodesRawTextWithoutTheTemplate() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-raw-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try Data("{{ messages[0].content }} never used".utf8).write(
            to: folder.appendingPathComponent("chat_template.jinja"))
        let renderer = try PromptRenderer(modelDirectory: folder, tokenizer: MarkedTokenizer())
        /// Renders `text` as the prompt of a completion.
        func render(_ text: String) throws -> RenderedPrompt {
            var request = try Self.parse(#"{"model":"m","prompt":"a"}"#)
            request.rawPrompt = text
            return try renderer.render(request)
        }
        /// The tokens of plain `text`.
        func plain(_ text: String) -> [Int] { text.unicodeScalars.map { Int($0.value) + 10 } }

        let prompt = try render("x<|a|>y")
        #expect(prompt.tokens == [1] + plain("x") + [2] + plain("y"))
        #expect(!prompt.primedReasoning)
        #expect(prompt.snapshotPoints.isEmpty)
        #expect(try render("<|a|>y").tokens == [2] + plain("y"))
        // The cache keeps the state at the start of the last line that holds text.
        #expect(try render("ab\ncd").snapshotPoints == [4])
        #expect(try render("ab\ncd\n\n").snapshotPoints == [4])
        #expect(try render("ab\n").snapshotPoints.isEmpty)
    }

    /// Reads each of `special` as one token, numbered from 1,000, and every other scalar as one token.
    private struct SpecialTokenizer: PromptTokenizer {
        let special: [String]
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            var tokens: [Int] = []
            var rest = Substring(text)
            while let next = rest.unicodeScalars.first {
                if let index = special.firstIndex(where: rest.hasPrefix) {
                    tokens.append(1000 + index)
                    rest = rest.dropFirst(special[index].count)
                } else {
                    tokens.append(Int(next.value))
                    rest = Substring(rest.unicodeScalars.dropFirst())
                }
            }
            return tokens
        }
        func convertTokenToId(_ token: String) -> Int? { special.firstIndex(of: token).map { 1000 + $0 } }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
    }

    /// Makes a renderer for a checkpoint of `modelType` whose tokenizer has the tokens `special`.
    private static func renderer(modelType: String, special: [String]) throws -> PromptRenderer {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-fim-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try Data("{{ messages }}".utf8).write(to: folder.appendingPathComponent("chat_template.jinja"))
        try Data("{\"model_type\":\"\(modelType)\"}".utf8).write(to: folder.appendingPathComponent("config.json"))
        return try PromptRenderer(
            modelDirectory: folder, tokenizer: SpecialTokenizer(special: special), modelName: "Alpha")
    }

    /// A `suffix` puts the model's tokens around both texts, and the answer then ends at the tokens that follow a gap.
    @Test func putsTheSuffixInThePrompt() throws {
        let special = ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|file_sep|>"]
        let renderer = try Self.renderer(modelType: "qwen3_5", special: special)
        /// The tokens of plain `text`.
        func plain(_ text: String) -> [Int] { text.unicodeScalars.map { Int($0.value) } }

        let request = try Self.parse(#"{"model":"m","prompt":"ab\ncd","suffix":"ef\ngh"}"#)
        let prompt = try renderer.render(request)
        #expect(prompt.tokens == [1000] + plain("ab\ncd") + [1001] + plain("ef\ngh") + [1002])
        #expect(prompt.endTokens == [1000, 1001, 1002, 1003])
        // The start of the line with the cursor, and not the last line of the text after it.
        #expect(prompt.snapshotPoints == [4])

        // An editor that writes the tokens itself gets the same prompt.
        var written = request
        written.rawPrompt = "<|fim_prefix|>ab\ncd<|fim_suffix|>ef\ngh<|fim_middle|>"
        written.rawSuffix = nil
        let same = try renderer.render(written)
        #expect(same.tokens == prompt.tokens)
        #expect(same.endTokens == prompt.endTokens)
        #expect(same.snapshotPoints == prompt.snapshotPoints)

        written.rawPrompt = "ab"
        #expect(try renderer.render(written).endTokens.isEmpty)
    }

    /// A model that cannot complete in the middle gives a 400 with its name: a family without the tokens, and a tokenizer that lacks one.
    @Test(arguments: [
        ("llama", ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"]),
        ("qwen3_5", ["<|fim_prefix|>", "<|fim_suffix|>"]),
    ])
    func refusesTheSuffixWithoutTheTokens(modelType: String, special: [String]) throws {
        let renderer = try Self.renderer(modelType: modelType, special: special)
        let request = try Self.parse(#"{"model":"m","prompt":"a","suffix":"b"}"#)
        let error = #expect(throws: APIError.self) { try renderer.render(request) }
        #expect(error?.status == 400)
        #expect(error?.message.contains("suffix") == true)
        #expect(error?.message.contains("Alpha") == true)
    }

    /// Sends two pieces and the end through a response, and returns the JSON objects it wrote.
    private static func frames(stream: Bool, logprobs: Bool, finish: GenerationSummary.Finish) async throws
        -> [OrderedJSON]
    {
        let (outbound, sink) = NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>.makeTestingWriter()
        let response = CompletionResponse(
            writer: ResponseWriter(outbound: outbound), model: "test", stream: stream, includeUsage: true,
            includeLogprobs: logprobs)
        if stream { await response.start() }
        if logprobs {
            await response.event(
                .contentWithLogprobs(
                    "é<think>",
                    [
                        TokenLogProbability(token: "\u{FFFD}", logprob: -1, bytes: nil),
                        TokenLogProbability(token: "\u{FFFD}", logprob: -2, bytes: nil),
                        TokenLogProbability(
                            token: "<think>", logprob: -3, bytes: nil,
                            topLogprobs: [TopTokenLogProbability(token: "x", logprob: -0.5, bytes: nil)]),
                    ]))
            await response.event(
                .contentWithLogprobs("ab", [TokenLogProbability(token: "ab", logprob: -4, bytes: nil)]))
        } else {
            await response.event(.content("é<think>"))
            await response.event(.content("ab"))
        }
        let summary = GenerationSummary(promptTokens: 2, generatedTokens: 3, finish: finish, reusedTokens: 1)
        #expect(await response.finish(summary) == (finish == .stop ? "stop" : "length"))
        var frames: [OrderedJSON] = []
        var isDone = false
        for await part in sink {
            if case .end = part { break }
            guard case .body(.byteBuffer(let buffer)) = part else { continue }
            let body = String(buffer: buffer)
            if body == "data: [DONE]\n\n" {
                isDone = true
            } else {
                frames.append(try OrderedJSON.parse(stream ? String(body.dropFirst(6)) : body))
            }
        }
        #expect(isDone == stream)
        return frames
    }

    /// Streamed and single responses hold the same text, usage and finish reason, in objects of the same type.
    @Test(arguments: [true, false], [GenerationSummary.Finish.stop, .length, .loop])
    func writesTheText(stream: Bool, finish: GenerationSummary.Finish) async throws {
        let frames = try await Self.frames(stream: stream, logprobs: false, finish: finish)
        #expect(frames.allSatisfy { $0["object"]?.string == "text_completion" })
        #expect(frames.allSatisfy { $0["id"]?.string?.hasPrefix("cmpl-") == true })
        let choices = frames.compactMap { $0["choices"]?.array?.first }
        #expect(choices.compactMap { $0["text"]?.string }.joined() == "é<think>ab")
        #expect(choices.allSatisfy { $0["logprobs"] == .null })
        #expect(choices.last?["finish_reason"]?.string == (finish == .stop ? "stop" : "length"))
        #expect(choices.last?["oiu_stop_detail"]?.string == (finish == .loop ? "loop" : nil))
        #expect(frames.last?["usage"]?["total_tokens"]?.int == 5)
        #expect(frames.last?["usage"]?["prompt_tokens_details"]?["cached_tokens"]?.int == 1)
    }

    /// The older shape has one list per property, and the offsets point into the whole text, also in a stream.
    @Test(arguments: [true, false])
    func writesTheOlderLogprobs(stream: Bool) async throws {
        let frames = try await Self.frames(stream: stream, logprobs: true, finish: .stop)
        let lists = frames.compactMap { $0["choices"]?.array?.first?["logprobs"] }
        /// Joins one of the lists over all frames.
        func joined(_ name: String) -> [OrderedJSON] { lists.flatMap { $0[name]?.array ?? [] } }
        #expect(joined("tokens").compactMap(\.string) == ["\u{FFFD}", "\u{FFFD}", "<think>", "ab"])
        #expect(joined("token_logprobs").count == 4)
        #expect(joined("text_offset").compactMap(\.int) == [0, 0, 0, 8])
        let candidates = joined("top_logprobs")
        #expect(candidates.count == 4)
        #expect(candidates[2]["x"] != nil)
        #expect(candidates[2]["<think>"] != nil)
    }

    /// The route reaches the engine with the raw text, and a refused field gives a 400 before the engine starts.
    @Test func servesTheRoute() async throws {
        let engine = FakeHostedEngine(script: [.content("one"), .content(" END two")])
        let daemon = try await TestDaemon.start(queueSize: 8, engine: engine)
        let refused = try await daemon.post(
            path: "/v1/completions", body: #"{"model":"Alpha","prompt":"a","suffix":"b","stream":true}"#)
        #expect(await refused.waitFor("400 Bad Request"))
        #expect(await refused.waitFor("suffix"))
        await refused.close()
        #expect(engine.started.withLockedValue { $0 } == 0)

        let single = try await daemon.post(
            path: "/v1/completions", body: #"{"model":"Alpha","prompt":"a","stop":"END"}"#)
        #expect(await single.waitFor("\"text\":\"one \""))
        #expect(single.text.contains("\"finish_reason\":\"stop\""))
        await single.close()
        #expect(engine.lastRequest.withLockedValue { $0?.rawPrompt } == "a")
        #expect(engine.lastMaxTokens.withLockedValue { $0 } == 16)

        let streamed = try await daemon.post(
            path: "/v1/completions", body: #"{"model":"Alpha","prompt":"a","stream":true}"#)
        #expect(await streamed.waitFor("data: [DONE]"))
        #expect(streamed.text.contains("text/event-stream"))
        await streamed.close()
        #expect(Server.normalizedMetricEndpoint("/v1/completions") == "/v1/completions")
        await daemon.stop()
    }
}
