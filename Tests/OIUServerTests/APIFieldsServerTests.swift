import Foundation
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUProtocol
@testable import OIUServer

/// End-to-end HTTP server tests for `api-fields.md` using `FakeHostedEngine`:
/// stop sequences split across three tokens across all APIs, refused fields returning 400 before
/// headers, default `max_output_tokens`, `GET /v1/models/{id}`, `HEAD /health`, 503 stopping
/// health, `/v1/models` capabilities, Anthropic `message_start` cache_read_input_tokens, and loop stops.
struct APIFieldsServerTests {
    /// A stop sequence split across three tokens stops cleanly without leaking any stop-string text,
    /// returning `stop` on Chat Completions, `stop_sequence` with the matched text on Anthropic
    /// Messages, and `completed` on OpenAI Responses.
    @Test func stopSequenceSplitAcrossThreeTokensWorksAcrossAllThreeAPIs() async throws {
        let engine = FakeHostedEngine(script: [
            .content("prefix "),
            .content("EN"),
            .content("D_"),
            .content("NOW trailing"),
        ])
        let daemon = try await TestDaemon.start(queueSize: 8, engine: engine)
        defer { Task { await daemon.stop() } }

        // OpenAI Chat Completions (non-streaming)
        let chat = try await daemon.post(
            path: "/v1/chat/completions",
            body: #"{"model":"Alpha","stream":false,"stop":"END_NOW","messages":[{"role":"user","content":"hi"}]}"#)
        #expect(await chat.waitFor("200 OK"))
        #expect(await chat.waitFor("\"finish_reason\":\"stop\""))
        #expect(chat.text.contains("\"content\":\"prefix \""))
        #expect(!chat.text.contains("END_NOW"))
        #expect(!chat.text.contains("trailing"))
        await chat.close()

        // Anthropic Messages (streaming)
        let anthropic = try await daemon.post(
            path: "/v1/messages",
            body:
                #"{"model":"Alpha","max_tokens":32,"stream":true,"stop_sequences":["END_NOW"],"messages":[{"role":"user","content":"hi"}]}"#
        )
        #expect(await anthropic.waitFor("event: message_stop"))
        #expect(anthropic.text.contains("\"stop_reason\":\"stop_sequence\""))
        #expect(anthropic.text.contains("\"stop_sequence\":\"END_NOW\""))
        #expect(anthropic.text.contains("\"text\":\"prefix \""))
        #expect(!anthropic.text.contains("trailing"))
        await anthropic.close()

        // OpenAI Responses (non-streaming)
        let responses = try await daemon.post(
            path: "/v1/responses",
            body: #"{"model":"Alpha","stream":false,"stop":["END_NOW"],"input":"hi"}"#)
        #expect(await responses.waitFor("200 OK"))
        #expect(await responses.waitFor("\"status\":\"completed\""))
        #expect(responses.text.contains("\"text\":\"prefix \""))
        #expect(!responses.text.contains("END_NOW"))
        await responses.close()

        await daemon.stop()
    }

    /// Unsupported request fields return HTTP 400 before starting a stream across all three APIs.
    @Test func refusedFieldsReturn400BeforeStreamingStarts() async throws {
        let engine = FakeHostedEngine()
        let daemon = try await TestDaemon.start(queueSize: 8, engine: engine)

        let chat = try await daemon.post(
            path: "/v1/chat/completions",
            body: #"{"model":"Alpha","stream":true,"n":2,"messages":[{"role":"user","content":"hi"}]}"#)
        #expect(await chat.waitFor("400 Bad Request"))
        await chat.close()

        let anthropic = try await daemon.post(
            path: "/v1/messages",
            body:
                #"{"model":"Alpha","max_tokens":16,"stream":true,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"hi"}]}"#
        )
        #expect(await anthropic.waitFor("400 Bad Request"))
        await anthropic.close()

        let responses = try await daemon.post(
            path: "/v1/responses",
            body: #"{"model":"Alpha","stream":true,"tool_choice":"required","input":"hi"}"#)
        #expect(await responses.waitFor("400 Bad Request"))
        await responses.close()

        #expect(engine.started.withLockedValue { $0 } == 0)
        await daemon.stop()
    }

    /// Verifies `GET /v1/models` capabilities, `GET /v1/models/{id}`, `HEAD /health`, stopping
    /// `/health` 503, default `max_output_tokens`, Anthropic `message_start` cache reuse, and loop stop mapping.
    @Test func healthModelsCapabilitiesDefaultOutputLimitAndAnthropicMessageStart() async throws {
        let engine = FakeHostedEngine(
            script: [.content("hello")],
            simulatedReusedTokens: 4,
            simulatedFinish: .loop)
        let daemon = try await TestDaemon.start(queueSize: 8, engine: engine)

        // HEAD /health returns 200 with Content-Length and empty body.
        let headHealth = try await RawConnection(
            path: daemon.socket, request: "HEAD /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        #expect(await headHealth.waitFor("200 OK"))
        #expect(headHealth.text.lowercased().contains("content-length:"))
        let headParts = headHealth.text.components(separatedBy: "\r\n\r\n")
        #expect(headParts.count == 2 && headParts[1].isEmpty)
        await headHealth.close()

        // GET /v1/models includes capabilities, and GET /v1/models/{id} returns one model or 404.
        let list = try await daemon.get(path: "/v1/models")
        #expect(await list.waitFor("\"capabilities\""))
        #expect(list.text.contains("\"max_model_len\""))
        #expect(list.text.contains("\"embeddings\":false"))
        await list.close()

        let single = try await daemon.get(path: "/v1/models/Alpha")
        #expect(await single.waitFor("200 OK"))
        #expect(single.text.contains("\"id\":\"Alpha\""))
        #expect(single.text.contains("\"capabilities\""))
        await single.close()

        let missing = try await daemon.get(path: "/v1/models/NoSuchModel")
        #expect(await missing.waitFor("404 Not Found"))
        #expect(missing.text.contains("model_not_found"))
        await missing.close()

        // Without explicit max_tokens, default max_output_tokens (16384) applies.
        let chatNoLimit = try await daemon.post(
            path: "/v1/chat/completions",
            body: #"{"model":"Alpha","stream":false,"seed":99,"top_k":30,"messages":[{"role":"user","content":"hi"}]}"#)
        #expect(await chatNoLimit.waitFor("\"finish_reason\":\"length\""))
        #expect(engine.lastMaxTokens.withLockedValue { $0 } == Configuration().maxOutputTokens)
        #expect(engine.lastRequest.withLockedValue { $0 }?.seed == 99)
        #expect(engine.lastRequest.withLockedValue { $0 }?.topK == 30)
        await chatNoLimit.close()

        // Anthropic streaming message_start reports expected cache_read_input_tokens from memoryPlan,
        // and loop finish maps to stop_reason "max_tokens".
        let anthropic = try await daemon.post(
            path: "/v1/messages",
            body:
                #"{"model":"Alpha","max_tokens":32,"stream":true,"messages":[{"role":"user","content":"hello world"}]}"#
        )
        #expect(await anthropic.waitFor("event: message_stop"))
        let startRange = try #require(anthropic.text.range(of: "event: message_start\ndata: "))
        let startLine = String(anthropic.text[startRange.upperBound...].prefix { $0 != "\n" })
        let startJSON = try OrderedJSON.parse(Data(startLine.utf8))
        #expect(startJSON["message"]?["usage"]?["cache_read_input_tokens"]?.int == 4)
        #expect(anthropic.text.contains("\"stop_reason\":\"max_tokens\""))
        await anthropic.close()

        // Once stopping begins, /health returns 503 {"status": "stopping"}.
        daemon.server.stoppingOnRequest.withLockedValue { $0 = true }
        let stoppingHealth = try await daemon.get(path: "/health")
        #expect(await stoppingHealth.waitFor("503 Service Unavailable"))
        #expect(stoppingHealth.text.contains("\"status\":\"stopping\""))
        await stoppingHealth.close()

        await daemon.stop()
    }
}
