import Foundation
import Testing

@testable import OIUProtocol

/// Unit tests for `api-fields.md` protocol parsing, refusals, text-only content flattening,
/// and rolling stop-sequence matching.
struct APIFieldsTests {
    /// A stop string split across three tokens is detected without emitting any part of the stop string.
    @Test func stopSequenceFilterDetectsSplitAcrossThreeTokens() {
        var filter = StopSequenceFilter(sequences: ["</done>", "STOP"])
        var emitted = ""
        let first = filter.append("hello ")
        emitted += first.emit
        #expect(first.matched == nil)
        #expect(emitted == "hello ")

        let second = filter.append("ST")
        emitted += second.emit
        #expect(second.matched == nil)
        // "ST" is held because it prefixes "STOP".
        #expect(emitted == "hello ")

        let third = filter.append("O")
        emitted += third.emit
        #expect(third.matched == nil)
        #expect(emitted == "hello ")

        let fourth = filter.append("P trailing")
        emitted += fourth.emit
        #expect(fourth.matched == "STOP")
        #expect(emitted == "hello ")
        #expect(filter.flush().isEmpty)
    }

    /// Trailing buffered prefix flushes when generation ends without completing a stop string.
    @Test func stopSequenceFilterFlushesPartialPrefixOnNormalEnd() {
        var filter = StopSequenceFilter(sequences: ["STOP"])
        let first = filter.append("answer ST")
        #expect(first.emit == "answer ")
        #expect(first.matched == nil)
        #expect(filter.flush() == "ST")
    }

    /// Parses honoured sampling, penalty, seed, stop, and thinking budget fields across all three APIs.
    @Test func parsesHonouredSamplingAndStopFieldsAcrossAllAPIs() throws {
        let chatBody = #"""
            {
              "model": "m",
              "messages": [
                {"role": "system", "content": [{"type": "text", "text": "Part 1. "}, {"type": "text", "text": "Part 2."}]},
                {"role": "user", "content": "hi"}
              ],
              "stop": ["END", "STOP"],
              "seed": 42,
              "top_k": 40,
              "min_p": 0.05,
              "presence_penalty": 1.2,
              "frequency_penalty": 0.4,
              "repetition_penalty": 1.1,
              "n": 1,
              "logprobs": false,
              "response_format": {"type": "text"},
              "tool_choice": "auto"
            }
            """#
        let chat = try ChatRequest.parse(Data(chatBody.utf8))
        #expect(chat.stopSequences == ["END", "STOP"])
        #expect(chat.seed == 42)
        #expect(chat.topK == 40)
        #expect(chat.minP == 0.05)
        #expect(chat.presencePenalty == 1.2)
        #expect(chat.frequencyPenalty == 0.4)
        #expect(chat.repetitionPenalty == 1.1)
        // Text-only content array is flattened into one string.
        #expect(chat.messages[0]["content"]?.string == "Part 1. Part 2.")

        let singleStop = try ChatRequest.parse(
            Data(#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stop":"DONE"}"#.utf8))
        #expect(singleStop.stopSequences == ["DONE"])

        let anthropicBody = #"""
            {
              "model": "m",
              "max_tokens": 128,
              "messages": [{"role": "user", "content": "hi"}],
              "stop_sequences": ["<END>"],
              "top_k": 20,
              "min_p": 0.1,
              "presence_penalty": 0.5,
              "frequency_penalty": -0.5,
              "repetition_penalty": 1.05,
              "thinking": {"type": "enabled", "budget_tokens": 64},
              "tool_choice": {"type": "auto"}
            }
            """#
        let anthropic = try AnthropicRequest.parse(Data(anthropicBody.utf8))
        #expect(anthropic.stopSequences == ["<END>"])
        #expect(anthropic.topK == 20)
        #expect(anthropic.minP == 0.1)
        #expect(anthropic.presencePenalty == 0.5)
        #expect(anthropic.frequencyPenalty == -0.5)
        #expect(anthropic.repetitionPenalty == 1.05)
        #expect(anthropic.thinkingBudgetTokens == 64)

        let responsesBody = #"""
            {
              "model": "m",
              "input": "hi",
              "stop": "HALT",
              "seed": 7,
              "top_k": 50,
              "min_p": 0.02,
              "presence_penalty": 0.3,
              "frequency_penalty": 0.2,
              "repetition_penalty": 1.15,
              "text": {"format": {"type": "text"}},
              "tool_choice": "auto"
            }
            """#
        let responses = try ResponsesRequest.parse(Data(responsesBody.utf8))
        #expect(responses.stopSequences == ["HALT"])
        #expect(responses.seed == 7)
        #expect(responses.topK == 50)
        #expect(responses.minP == 0.02)
        #expect(responses.presencePenalty == 0.3)
        #expect(responses.frequencyPenalty == 0.2)
        #expect(responses.repetitionPenalty == 1.15)
    }

    /// Accepts valid `logprobs` and `top_logprobs` (0...20) and refuses invalid combinations with HTTP 400.
    @Test func parsesAndValidatesChatLogprobs() throws {
        let enabled = try ChatRequest.parse(
            Data(#"{"model":"m","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":5}"#.utf8))
        #expect(enabled.logprobs == true)
        #expect(enabled.topLogprobs == 5)

        let zeroTop = try ChatRequest.parse(
            Data(#"{"model":"m","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":0}"#.utf8))
        #expect(zeroTop.logprobs == true)
        #expect(zeroTop.topLogprobs == 0)

        let invalidLogprobBodies = [
            #"{"model":"m","messages":[{"role":"user","content":"hi"}],"top_logprobs":3}"#,
            #"{"model":"m","messages":[{"role":"user","content":"hi"}],"logprobs":false,"top_logprobs":3}"#,
            #"{"model":"m","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":-1}"#,
            #"{"model":"m","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":21}"#,
        ]
        for body in invalidLogprobBodies {
            let error = #expect(throws: APIError.self) {
                _ = try ChatRequest.parse(Data(body.utf8))
            }
            #expect(error?.status == 400)
            #expect(error?.message.contains("top_logprobs") == true)
        }
    }

    /// Accepts valid Responses `top_logprobs` (`0...20`) and `include: ["message.output_text.logprobs"]` and refuses invalid values with HTTP 400.
    @Test func parsesAndValidatesResponsesLogprobs() throws {
        let withTop = try ResponsesRequest.parse(Data(#"{"model":"m","input":"hi","top_logprobs":5}"#.utf8))
        #expect(withTop.logprobs == true)
        #expect(withTop.topLogprobs == 5)

        let withIncludeOnly = try ResponsesRequest.parse(
            Data(#"{"model":"m","input":"hi","include":["message.output_text.logprobs"]}"#.utf8))
        #expect(withIncludeOnly.logprobs == true)
        #expect(withIncludeOnly.topLogprobs == 0)

        let withBoth = try ResponsesRequest.parse(
            Data(#"{"model":"m","input":"hi","include":["message.output_text.logprobs"],"top_logprobs":3}"#.utf8))
        #expect(withBoth.logprobs == true)
        #expect(withBoth.topLogprobs == 3)

        let invalidBodies = [
            (#"{"model":"m","input":"hi","top_logprobs":-1}"#, "top_logprobs"),
            (#"{"model":"m","input":"hi","top_logprobs":21}"#, "top_logprobs"),
            (#"{"model":"m","input":"hi","include":"message.output_text.logprobs"}"#, "include"),
        ]
        for (body, expectedField) in invalidBodies {
            let error = #expect(throws: APIError.self) {
                _ = try ResponsesRequest.parse(Data(body.utf8))
            }
            #expect(error?.status == 400)
            #expect(error?.message.contains(expectedField) == true)
        }
    }

    /// Parses structured outputs (`json_object`, `json_schema` with `$ref`) and forced `tool_choice` across all three APIs.
    @Test func parsesStructuredOutputsAndForcedToolChoiceAcrossAPIs() throws {
        let chatJSON = try ChatRequest.parse(
            Data(
                #"{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#
                    .utf8))
        #expect(chatJSON.structuredOutput == .jsonObject)

        let chatSchema = try ChatRequest.parse(
            Data(
                ##"{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"reply","strict":true,"schema":{"$defs":{"Tag":{"type":"string","enum":["ok","err"]}},"type":"object","properties":{"status":{"$ref":"#/$defs/Tag"}},"required":["status"],"additionalProperties":false}}}}"##
                    .utf8))
        if case .jsonSchema(let name, _, let strict) = chatSchema.structuredOutput {
            #expect(name == "reply")
            #expect(strict == true)
        } else {
            Issue.record("Expected jsonSchema structured output")
        }

        let chatNamed = try ChatRequest.parse(
            Data(
                #"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}],"tool_choice":{"type":"function","function":{"name":"bash"}}}"#
                    .utf8))
        #expect(chatNamed.toolChoice == .named("bash"))

        let chatRequired = try ChatRequest.parse(
            Data(
                #"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}],"tool_choice":"required"}"#
                    .utf8))
        #expect(chatRequired.toolChoice == .required)

        let responsesSchema = try ResponsesRequest.parse(
            Data(
                #"{"model":"m","input":"hi","tools":[{"type":"function","name":"bash"}],"tool_choice":{"type":"function","name":"bash"},"text":{"format":{"type":"json_object"}}}"#
                    .utf8))
        #expect(responsesSchema.toolChoice == .named("bash"))
        #expect(responsesSchema.structuredOutput == .jsonObject)

        let anthropicAny = try AnthropicRequest.parse(
            Data(
                #"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"bash","input_schema":{"type":"object"}}],"tool_choice":{"type":"any"}}"#
                    .utf8))
        #expect(anthropicAny.toolChoice == .required)

        let anthropicTool = try AnthropicRequest.parse(
            Data(
                #"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"bash","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"bash"}}"#
                    .utf8))
        #expect(anthropicTool.toolChoice == .named("bash"))
    }

    /// Refuses unsupported or invalid fields with HTTP 400 naming the rejected field across all three APIs.
    @Test func refusesUnsupportedFieldsWith400AcrossAllAPIs() {
        let chatRejections: [(String, String)] = [
            (#"{"model":"m","messages":[{"role":"user","content":"hi"}],"n":2}"#, "n"),
            (#"{"model":"m","messages":[{"role":"user","content":"hi"}],"top_logprobs":3}"#, "top_logprobs"),
            (
                #"{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"xml"}}"#,
                "response_format"
            ),
            (
                #"{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{}}}"#,
                "response_format"
            ),
            (#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}"#, "tool_choice"),
            (
                #"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":{"type":"function","function":{"name":"missing"}}}"#,
                "tool_choice"
            ),
        ]
        for (body, expectedField) in chatRejections {
            let error = #expect(throws: APIError.self) {
                _ = try ChatRequest.parse(Data(body.utf8))
            }
            #expect(error?.status == 400)
            #expect(error?.message.contains(expectedField) == true)
        }

        let anthropicRejections: [String] = [
            #"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"any"}}"#,
            #"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"tool","name":"missing"}}"#,
        ]
        for body in anthropicRejections {
            let error = #expect(throws: APIError.self) {
                _ = try AnthropicRequest.parse(Data(body.utf8))
            }
            #expect(error?.status == 400)
            #expect(error?.message.contains("tool_choice") == true)
        }

        let responsesRejections: [(String, String)] = [
            (#"{"model":"m","input":"hi","top_logprobs":21}"#, "top_logprobs"),
            (#"{"model":"m","input":"hi","text":{"format":{"type":"xml"}}}"#, "text.format"),
            (#"{"model":"m","input":"hi","tool_choice":"required"}"#, "tool_choice"),
            (#"{"model":"m","input":"hi","tool_choice":{"type":"function","name":"missing"}}"#, "tool_choice"),
        ]
        for (body, expectedField) in responsesRejections {
            let error = #expect(throws: APIError.self) {
                _ = try ResponsesRequest.parse(Data(body.utf8))
            }
            #expect(error?.status == 400)
            #expect(error?.message.contains(expectedField) == true)
        }
    }
}
