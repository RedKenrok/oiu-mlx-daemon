import Foundation
import MLX
import MLXLMCommon
import NIOConcurrencyHelpers
import OIUPrompt
import OIUProtocol
import Testing

@testable import OIUConfig
@testable import OIUEngine

/// Unit tests for `JSONSchemaAutomaton` and real-model structured output / forced `tool_choice` checks.
struct StructuredOutputTests {
    /// Checks that the first JSON request after a load sees the end of the reasoning, and that only the texts it needs are decoded.
    @Test func firstJSONRequestSeesTheEndOfTheReasoning() throws {
        let vocabulary = ["<eos>", "<think>", "thought", "</think>", "{", "}", "word"]
        let decoded = NIOLockedValueBox<[Int]>([])
        let table = VocabularyTokenTable(eosTokenIDs: [0]) { tokenID in
            decoded.withLockedValue { $0.append(tokenID) }
            return vocabulary[tokenID]
        }
        var processor = JSONConstrainedLogitProcessor(
            table: table,
            automaton: .jsonSchema(try OrderedJSON.parse(#"{"type": "object"}"#)),
            delimiters: ReasoningDelimiters(start: "<think>", end: "</think>"),
            primedInsideReasoning: true,
            reasoningStartTokenIDs: [1])
        let logits = MLXArray(Array(repeating: Float(1), count: vocabulary.count))
        let unmasked = processor.process(logits: logits).asArray(Float.self)
        #expect(!unmasked.contains(-.infinity))
        processor.didSample(token: MLXArray(Int32(2)))
        processor.didSample(token: MLXArray(Int32(3)))
        #expect(decoded.withLockedValue { $0 } == [2, 3])
        let masked = processor.process(logits: logits).asArray(Float.self)
        #expect(masked.indices.filter { masked[$0].isFinite } == [4])
        #expect(decoded.withLockedValue { Set($0).count == $0.count })
    }

    /// Checks that a table which grows in steps finds each token once and decodes each text once.
    @Test func vocabularyTableGrowsInSteps() {
        let vocabulary = ["a", "b", "ab", "c", "ac"]
        let decoded = NIOLockedValueBox<[Int]>([])
        let table = VocabularyTokenTable(eosTokenIDs: []) { tokenID in
            decoded.withLockedValue { $0.append(tokenID) }
            return vocabulary[tokenID]
        }
        table.ensureSize(3)
        #expect(table.candidateTokenIDs(startingWithAnyOf: ["a"], limit: 3) == [0, 2])
        table.ensureSize(5)
        #expect(table.candidateTokenIDs(startingWithAnyOf: ["a"], limit: 5) == [0, 2, 4])
        #expect(decoded.withLockedValue { $0 } == [0, 1, 2, 3, 4])
    }

    /// Verifies schema compilation, required keys, `additionalProperties: false`, `enum`, `const`,
    /// `anyOf`, nested arrays, string escaping, and `$ref`/`$defs` transitions character by character.
    @Test func jsonSchemaAutomatonAcceptsValidAndRejectsInvalidJSON() throws {
        let schema = try OrderedJSON.parse(
            #"""
            {
              "$defs": {
                "Severity": {"type": "string", "enum": ["low", "high"]}
              },
              "type": "object",
              "properties": {
                "severity": {"$ref": "#/$defs/Severity"},
                "count": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}
              },
              "required": ["severity", "count"],
              "additionalProperties": false
            }
            """#)

        let validInputs = [
            #"{"severity":"low","count":0}"#,
            #"{"count":42,"severity":"high","tags":["a","b\"c"],"note":null}"#,
            #"{"severity":"high","count":-7,"note":"line1\nline2"}"#,
        ]
        for text in validInputs {
            var auto = JSONSchemaAutomaton.jsonSchema(schema)
            for ch in text {
                auto = try #require(auto.advancing(by: String(ch)), "Rejected valid char '\(ch)' in \(text)")
            }
            #expect(auto.isComplete)
        }

        let invalidInputs = [
            #"{"severity":"low"}"#,  // missing required "count"
            #"{"severity":"medium","count":1}"#,  // enum violation
            #"{"severity":"low","count":1.5}"#,  // float for integer
            #"{"severity":"low","count":1,"extra":true}"#,  // additionalProperties: false
            #"{"severity":"low","count":1,"tags":[123]}"#,  // wrong array item type
        ]
        for text in invalidInputs {
            var auto: JSONSchemaAutomaton? = JSONSchemaAutomaton.jsonSchema(schema)
            for ch in text {
                auto = auto?.advancing(by: String(ch))
                if auto == nil { break }
            }
            #expect(auto == nil || auto?.isComplete == false, "Expected invalid input to be rejected: \(text)")
        }

        // `json_object` accepts arbitrary valid JSON objects and rejects bare primitives.
        let objAuto = JSONSchemaAutomaton.jsonObject()
        let accepted = objAuto.advancing(by: #"{"nested":{"arr":[1,true,null,"ok"]}}"#)
        #expect(accepted?.isComplete == true)
        #expect(objAuto.advancing(by: "[1,2,3]") == nil)
    }

    /// Verifies `ToolArgumentsConstraintProcessor` forces the opening Hermes JSON prefix, constrains
    /// the arguments JSON against the named tool's `parameters` schema, emits the closing suffix,
    /// and terminates on EOS (both with and without a preceding `<think>...</think>` block).
    @Test func toolArgumentsConstraintProcessorEnforcesPrefixSchemaAndSuffix() throws {
        // Verify ChatRequest.toolParametersSchema extracts OpenAI function schemas cleanly.
        let toolRequestJSON = #"""
            {
              "model": "m",
              "messages": [{"role": "user", "content": "hi"}],
              "tools": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "parameters": {
                      "type": "object",
                      "properties": {
                        "city": {"type": "string", "enum": ["Amsterdam", "Utrecht"]},
                        "days": {"type": "integer"}
                      },
                      "required": ["city", "days"],
                      "additionalProperties": false
                    }
                  }
                }
              ],
              "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
            }
            """#
        let parsedRequest = try ChatRequest.parse(Data(toolRequestJSON.utf8))
        let parametersSchema = try #require(parsedRequest.toolParametersSchema(named: "get_weather"))
        #expect(parsedRequest.toolParametersSchema(named: "unknown_tool") == nil)

        // Small synthetic vocabulary covering reasoning delimiters, prefix/suffix, valid schema tokens,
        // and invalid decoy tokens (wrong enum, extra key, string where integer is required).
        let vocab = [
            "<eos>",  // 0
            "<think>",  // 1
            "thinking...",  // 2
            "</think>",  // 3
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ",  // 4
            "{",  // 5
            "\"city\":",  // 6
            "\"Amsterdam\"",  // 7
            "\"Paris\"",  // 8: violates enum
            ",\"days\":",  // 9
            "3",  // 10
            "\"three\"",  // 11: violates integer type
            ",\"extra\":true",  // 12: violates additionalProperties: false
            "}",  // 13
            "}\n</tool_call>",  // 14
        ]
        let table = VocabularyTokenTable(tokenStrings: vocab, eosTokenIDs: [0])
        var processor = ToolArgumentsConstraintProcessor(
            table: table,
            prefixTokens: [4],
            suffixTokens: [14],
            automaton: .jsonSchema(parametersSchema),
            delimiters: ReasoningDelimiters(start: "<think>", end: "</think>"),
            primedInsideReasoning: true,
            reasoningStartTokenIDs: [1])

        let flatLogits = MLXArray(Array(repeating: Float(1.0), count: vocab.count))
        let allowedIDs: (MLXArray) -> Set<Int> = { masked in
            eval(masked)
            let values = masked.asArray(Float.self)
            return Set(values.enumerated().compactMap { $0.element.isFinite ? $0.offset : nil })
        }

        // While primed inside reasoning, logits stay unconstrained until `</think>` is sampled.
        #expect(allowedIDs(processor.process(logits: flatLogits)).count == vocab.count)
        processor.didSample(token: MLXArray(Int32(2)))
        #expect(allowedIDs(processor.process(logits: flatLogits)).count == vocab.count)
        processor.didSample(token: MLXArray(Int32(3)))

        // Phase 1: forced opening prefix token (4).
        #expect(allowedIDs(processor.process(logits: flatLogits)) == [4])
        processor.didSample(token: MLXArray(Int32(4)))

        // Phase 2: JSON arguments constrained by schema.
        #expect(allowedIDs(processor.process(logits: flatLogits)) == [5])
        processor.didSample(token: MLXArray(Int32(5)))  // "{"
        #expect(allowedIDs(processor.process(logits: flatLogits)).contains(6))
        #expect(!allowedIDs(processor.process(logits: flatLogits)).contains(13))  // required keys missing
        processor.didSample(token: MLXArray(Int32(6)))  // "\"city\":"
        let cityAllowed = allowedIDs(processor.process(logits: flatLogits))
        #expect(cityAllowed.contains(7))  // "Amsterdam" allowed
        #expect(!cityAllowed.contains(8))  // "Paris" rejected by enum
        processor.didSample(token: MLXArray(Int32(7)))
        let afterCityAllowed = allowedIDs(processor.process(logits: flatLogits))
        #expect(afterCityAllowed.contains(9))  // ,"days": allowed
        #expect(!afterCityAllowed.contains(12))  // ,"extra":true rejected by additionalProperties: false
        #expect(!afterCityAllowed.contains(13))  // "}" rejected because "days" is still required
        processor.didSample(token: MLXArray(Int32(9)))
        let daysAllowed = allowedIDs(processor.process(logits: flatLogits))
        #expect(daysAllowed.contains(10))  // 3 allowed
        #expect(!daysAllowed.contains(11))  // "three" rejected (not integer)
        processor.didSample(token: MLXArray(Int32(10)))
        let afterDaysAllowed = allowedIDs(processor.process(logits: flatLogits))
        #expect(afterDaysAllowed.contains(13))  // "}" now allowed
        #expect(!afterDaysAllowed.contains(12))  // ,"extra":true still rejected
        processor.didSample(token: MLXArray(Int32(13)))  // "}" completes arguments object

        // Phase 3: forced closing suffix token (14), then Phase 4: EOS (0) only.
        #expect(allowedIDs(processor.process(logits: flatLogits)) == [14])
        processor.didSample(token: MLXArray(Int32(14)))
        #expect(allowedIDs(processor.process(logits: flatLogits)) == [0])

        // Also check family suffix mapping: Generic and Gemma 3 use Hermes JSON suffix; Qwen 3.5/4 and Gemma 4 do not.
        #expect(GenericFamily().forcedJSONToolArgumentsSuffix == "}\n</tool_call>")
        #expect(GemmaFamily(isGemma4: false).forcedJSONToolArgumentsSuffix == "}\n</tool_call>")
        #expect(GemmaFamily(isGemma4: true).forcedJSONToolArgumentsSuffix == nil)
        #expect(Qwen35Family().forcedJSONToolArgumentsSuffix == nil)
        #expect(Qwen4Family().forcedJSONToolArgumentsSuffix == nil)
        #expect(Qwen35Family().supportsQwenXMLToolSchema)
        #expect(Qwen4Family().supportsQwenXMLToolSchema)
        #expect(!GenericFamily().supportsQwenXMLToolSchema)
    }

    /// The forced prefix ends the constraint: later tokens stay free, and their values are not read from the GPU.
    @Test func forcedPrefixProcessorStopsReadingTokensWhenDone() {
        var processor = ForcedPrefixLogitProcessor(
            prefixTokens: [2, 1], tokenizer: CutOffToolCallHandlerTests.ScalarTokenizer(),
            delimiters: nil, primedInsideReasoning: false)
        let logits = MLXArray([Float](repeating: 1, count: 4))
        for forced in [2, 1] {
            #expect(processor.process(logits: logits).argMax().item(Int.self) == forced)
            processor.didSample(token: MLXArray(Int32(forced)))
        }
        #expect(processor.process(logits: logits).asArray(Float.self) == [1, 1, 1, 1])
        // Two values cannot be read as one token, so this would stop the test if the processor still read it.
        processor.didSample(token: MLXArray([Int32(0), 3]))
        #expect(processor.process(logits: logits).asArray(Float.self) == [1, 1, 1, 1])
    }

    /// The wrapper around the whole prompt lets the penalties decide whether drafts are checked together.
    @Test func wholePromptProcessorKeepsDraftReplayOfPenalties() {
        let prompt = MLXArray([Int32(1), 2])
        let penalty = PresencePenaltyContext(presencePenalty: 1.5, presenceContextSize: 20)
        #expect(WholePromptProcessor(inner: penalty, wholePrompt: prompt).supportsDraftReplay)
        let forced = ForcedPrefixLogitProcessor(
            prefixTokens: [1], tokenizer: CutOffToolCallHandlerTests.ScalarTokenizer(),
            delimiters: nil, primedInsideReasoning: false)
        var wrapped = WholePromptProcessor(inner: forced, wholePrompt: prompt)
        #expect(!wrapped.supportsDraftReplay)
        // Nothing is left to force after the prefix.
        wrapped.didSample(token: MLXArray(Int32(1)))
        #expect(wrapped.supportsDraftReplay)
    }

    /// Verifies `QwenXMLToolArgumentsProcessor` enforces parameter tags, required keys, raw string
    /// enums, JSON-typed integers, closing `</function>\n</tool_call>`, and first-scalar bucket lookup.
    @Test func qwenXMLToolArgumentsProcessorAndFirstScalarFiltering() throws {
        let schema = try OrderedJSON.parse(
            #"""
            {
              "type": "object",
              "properties": {
                "city": {"type": "string", "enum": ["Amsterdam", "Rotterdam"]},
                "days": {"type": "integer"}
              },
              "required": ["city", "days"],
              "additionalProperties": false
            }
            """#)

        // Verify `JSONSchemaAutomaton.allowedFirstScalars()` narrows structural states to small buckets.
        let rootAuto = JSONSchemaAutomaton.jsonSchema(schema)
        let rootScalars = try #require(rootAuto.allowedFirstScalars())
        #expect(rootScalars.contains("{"))
        #expect(!rootScalars.contains("a"))
        let afterOpen = try #require(rootAuto.advancing(by: "{"))
        let keyScalars = try #require(afterOpen.allowedFirstScalars())
        #expect(keyScalars.contains("\""))
        #expect(!keyScalars.contains("}"))  // required keys missing

        let compiled = try #require(QwenXMLToolArgumentsProcessor.compileParameters(from: schema))
        #expect(compiled.order == ["city", "days"])
        #expect(compiled.required == ["city", "days"])

        let vocab = [
            "<eos>",  // 0
            "<tool_call>\n<function=get_weather>\n",  // 1
            "<parameter=city>\n",  // 2
            "<parameter=days>\n",  // 3
            "<parameter=unknown>\n",  // 4: invalid parameter
            "Amsterdam",  // 5: valid enum
            "Paris",  // 6: invalid enum
            "5",  // 7: valid integer digit
            "\n",  // 8: terminates integer
            "abc",  // 9: invalid integer
            "\n</parameter>\n",  // 10
            "</parameter>\n",  // 11
            "</function>",  // 12
            "\n</tool_call>",  // 13
            "</tool_call>",  // 14
        ]
        let table = VocabularyTokenTable(tokenStrings: vocab, eosTokenIDs: [0])
        var processor = QwenXMLToolArgumentsProcessor(
            table: table,
            prefixTokens: [1],
            closeParamWithNewlineTokens: [10],
            closeParamDirectTokens: [11],
            closeToolWithNewlineTokens: [13],
            closeToolDirectTokens: [14],
            propertyOrder: compiled.order,
            propertySpecs: compiled.specs,
            requiredKeys: compiled.required,
            delimiters: ReasoningDelimiters(start: "<think>", end: "</think>"),
            primedInsideReasoning: false,
            reasoningStartTokenIDs: [])

        let flatLogits = MLXArray(Array(repeating: Float(1.0), count: vocab.count))
        let allowedIDs: (MLXArray) -> Set<Int> = { masked in
            eval(masked)
            let values = masked.asArray(Float.self)
            return Set(values.enumerated().compactMap { $0.element.isFinite ? $0.offset : nil })
        }

        // Prefix forced.
        #expect(allowedIDs(processor.process(logits: flatLogits)) == [1])
        processor.didSample(token: MLXArray(Int32(1)))

        // Expect tag: city or days allowed; unknown and </function> rejected while required keys are missing.
        let firstTagAllowed = allowedIDs(processor.process(logits: flatLogits))
        #expect(firstTagAllowed.contains(2))
        #expect(firstTagAllowed.contains(3))
        #expect(!firstTagAllowed.contains(4))
        #expect(!firstTagAllowed.contains(12))
        processor.didSample(token: MLXArray(Int32(2)))  // <parameter=city>\n

        // Enum value: Amsterdam allowed, Paris rejected.
        let cityAllowed = allowedIDs(processor.process(logits: flatLogits))
        #expect(cityAllowed.contains(5))
        #expect(!cityAllowed.contains(6))
        processor.didSample(token: MLXArray(Int32(5)))  // Amsterdam

        // Forced close parameter: \n</parameter>\n.
        #expect(allowedIDs(processor.process(logits: flatLogits)) == [10])
        processor.didSample(token: MLXArray(Int32(10)))

        // Second tag: days required, city already seen, </function> still forbidden.
        let secondTagAllowed = allowedIDs(processor.process(logits: flatLogits))
        #expect(secondTagAllowed.contains(3))
        #expect(!secondTagAllowed.contains(2))
        #expect(!secondTagAllowed.contains(12))
        processor.didSample(token: MLXArray(Int32(3)))  // <parameter=days>\n

        // Integer value: "5" allowed, "abc" rejected; then "\n" finishes integer -> direct "</parameter>\n".
        let daysAllowed = allowedIDs(processor.process(logits: flatLogits))
        #expect(daysAllowed.contains(7))
        #expect(!daysAllowed.contains(9))
        processor.didSample(token: MLXArray(Int32(7)))  // 5
        #expect(allowedIDs(processor.process(logits: flatLogits)).contains(8))  // \n completes number
        processor.didSample(token: MLXArray(Int32(8)))  // \n
        #expect(allowedIDs(processor.process(logits: flatLogits)) == [11])  // </parameter>\n
        processor.didSample(token: MLXArray(Int32(11)))

        // All required keys seen: </function> now allowed -> forced \n</tool_call> -> EOS (0).
        let closeAllowed = allowedIDs(processor.process(logits: flatLogits))
        #expect(closeAllowed.contains(12))
        processor.didSample(token: MLXArray(Int32(12)))  // </function>
        #expect(allowedIDs(processor.process(logits: flatLogits)) == [13])  // \n</tool_call>
        processor.didSample(token: MLXArray(Int32(13)))
        #expect(allowedIDs(processor.process(logits: flatLogits)) == [0])  // <eos>
    }

    /// Verifies that top-level `integer` and `number` JSON schemas allow both more digits and
    /// immediate EOS once a valid number has started, while rejecting EOS before digits appear.
    @Test func topLevelNumberSchemaAllowsBothDigitsAndImmediateEOS() throws {
        let schema = try OrderedJSON.parse(#"{"type": "integer"}"#)
        let vocab = ["<eos>", "-", "4", "2", "abc"]
        let table = VocabularyTokenTable(tokenStrings: vocab, eosTokenIDs: [0])
        var processor = JSONConstrainedLogitProcessor(
            table: table,
            automaton: .jsonSchema(schema),
            delimiters: nil,
            primedInsideReasoning: false,
            reasoningStartTokenIDs: [])
        let flatLogits = MLXArray(Array(repeating: Float(1.0), count: vocab.count))
        let allowedIDs: (MLXArray) -> Set<Int> = { masked in
            eval(masked)
            return Set(masked.asArray(Float.self).enumerated().compactMap { $0.element.isFinite ? $0.offset : nil })
        }

        // Before any digit: sign and digits allowed, EOS and non-digits forbidden.
        let initial = allowedIDs(processor.process(logits: flatLogits))
        #expect(initial.contains(1) && initial.contains(2) && initial.contains(3))
        #expect(!initial.contains(0) && !initial.contains(4))

        // After "-": digits allowed, EOS still forbidden.
        processor.didSample(token: MLXArray(Int32(1)))
        let afterSign = allowedIDs(processor.process(logits: flatLogits))
        #expect(afterSign.contains(2) && afterSign.contains(3))
        #expect(!afterSign.contains(0) && !afterSign.contains(1))

        // After "-4": both continuation digits ("2") AND immediate EOS (0) are allowed.
        processor.didSample(token: MLXArray(Int32(2)))
        let afterFirstDigit = allowedIDs(processor.process(logits: flatLogits))
        #expect(afterFirstDigit.contains(0))
        #expect(afterFirstDigit.contains(2) && afterFirstDigit.contains(3))
        #expect(!afterFirstDigit.contains(1) && !afterFirstDigit.contains(4))
    }

    /// Runs real-model constrained generation on `OIU_TEST_MODEL` verifying valid `json_object`,
    /// strict `json_schema` conformance, and guaranteed named `tool_choice` invocation. The answers must be the same with and without drafts.
    @Test func realModelStructuredOutputsAndForcedToolChoice() async throws {
        guard let modelPath = ProcessInfo.processInfo.environment["OIU_TEST_MODEL"], !modelPath.isEmpty else {
            return
        }
        let drafted = try await constrainedAnswers(modelPath: modelPath, mtp: true)
        let plain = try await constrainedAnswers(modelPath: modelPath, mtp: false)
        #expect(drafted.json == plain.json)
        #expect(drafted.arguments == plain.arguments)
    }

    /// Checks one answer with a JSON schema and one forced tool call, and returns the text of both.
    private func constrainedAnswers(modelPath: String, mtp: Bool) async throws -> (json: String, arguments: String) {
        let cacheDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("oiu-struct-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: cacheDirectory) }

        var configuration = Configuration()
        configuration.model = modelPath
        configuration.cacheDirectory = cacheDirectory.path
        configuration.diskCache = .zero
        configuration.contextWindow = 4096
        configuration.memoryGuard = .off
        configuration.drafting = mtp ? ["mtp", "copy"] : ["copy"]

        let engine = try await Engine.load(configuration)
        let renderer = engine.renderer

        // 1. Strict `json_schema` with enum + integer + additionalProperties: false.
        let schemaBody = #"""
            {
              "model": "test",
              "temperature": 0,
              "max_tokens": 64,
              "reasoning_effort": "none",
              "messages": [
                {"role": "user", "content": "Return a JSON object with city set to Amsterdam and score set to 9."}
              ],
              "response_format": {
                "type": "json_schema",
                "json_schema": {
                  "name": "city_score",
                  "strict": true,
                  "schema": {
                    "type": "object",
                    "properties": {
                      "city": {"type": "string", "enum": ["Amsterdam", "Rotterdam"]},
                      "score": {"type": "integer"}
                    },
                    "required": ["city", "score"],
                    "additionalProperties": false
                  }
                }
              }
            }
            """#
        let schemaRequest = try ChatRequest.parse(Data(schemaBody.utf8))
        let schemaPrompt = try renderer.render(schemaRequest)
        let collectedSchemaText = NIOLockedValueBox("")
        _ = try await engine.generate(prompt: schemaPrompt, request: schemaRequest, maxTokens: 64) { event in
            if case .content(let piece) = event {
                collectedSchemaText.withLockedValue { $0.append(piece) }
            }
        }
        let schemaJSON = try OrderedJSON.parse(collectedSchemaText.withLockedValue { $0 })
        #expect(schemaJSON["city"]?.string == "Amsterdam" || schemaJSON["city"]?.string == "Rotterdam")
        #expect(schemaJSON["score"]?.int != nil)
        #expect(schemaJSON.object?.count == 2)

        // 2. Forced named `tool_choice` guarantees a schema-conforming tool call to the named tool.
        let toolBody = #"""
            {
              "model": "test",
              "temperature": 0,
              "max_tokens": 96,
              "reasoning_effort": "none",
              "messages": [
                {"role": "user", "content": "Check the weather in Amsterdam for 3 days."}
              ],
              "tools": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                      "type": "object",
                      "properties": {
                        "city": {"type": "string", "enum": ["Amsterdam", "Rotterdam"]},
                        "days": {"type": "integer"}
                      },
                      "required": ["city", "days"],
                      "additionalProperties": false
                    }
                  }
                }
              ],
              "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
            }
            """#
        let toolRequest = try ChatRequest.parse(Data(toolBody.utf8))
        let toolPrompt = try renderer.render(toolRequest)
        let toolCapture = NIOLockedValueBox<(names: [String], arguments: String)>(([], ""))
        _ = try await engine.generate(prompt: toolPrompt, request: toolRequest, maxTokens: 96) { event in
            switch event {
            case .toolCall(let name, let args):
                toolCapture.withLockedValue {
                    $0.names.append(name)
                    $0.arguments = args
                }
            case .toolCallStart(_, _, let name):
                toolCapture.withLockedValue { $0.names.append(name) }
            case .toolCallArgumentsDelta(_, let delta):
                toolCapture.withLockedValue { $0.arguments.append(delta) }
            default:
                break
            }
        }
        let captured = toolCapture.withLockedValue { $0 }
        #expect(captured.names.contains("get_weather"))
        let parsedArgs = try OrderedJSON.parse(captured.arguments)
        #expect(parsedArgs["city"]?.string == "Amsterdam" || parsedArgs["city"]?.string == "Rotterdam")
        #expect(parsedArgs["days"]?.int != nil)
        return (collectedSchemaText.withLockedValue { $0 }, captured.arguments)
    }
}
