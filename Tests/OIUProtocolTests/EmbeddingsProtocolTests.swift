import Foundation
import Testing

@testable import OIUProtocol

/// Verifies OpenAI `POST /v1/embeddings` request parsing, validation, and float/base64 response formatting.
struct EmbeddingsProtocolTests {
    /// Parses a single string input with default float encoding format.
    @Test func parsesSingleStringInput() throws {
        let body = Data(#"{"model":"embed-1","input":"hello world"}"#.utf8)
        let request = try EmbeddingsRequest.parse(body)
        #expect(request.model == "embed-1")
        #expect(request.inputs == [.text("hello world")])
        #expect(request.encodingFormat == .float)
        #expect(request.dimensions == nil)
    }

    /// Parses string arrays, token arrays, and nested token-array batches with optional dimensions and base64 format.
    @Test func parsesBatchAndTokenInputsWithOptions() throws {
        let stringBatch = try EmbeddingsRequest.parse(
            Data(#"{"model":"e","input":["a","b"],"encoding_format":"base64","dimensions":64,"user":"u"}"#.utf8))
        #expect(stringBatch.inputs == [.text("a"), .text("b")])
        #expect(stringBatch.encodingFormat == .base64)
        #expect(stringBatch.dimensions == 64)

        let singleTokens = try EmbeddingsRequest.parse(Data(#"{"model":"e","input":[10,20,30]}"#.utf8))
        #expect(singleTokens.inputs == [.tokens([10, 20, 30])])

        let batchTokens = try EmbeddingsRequest.parse(Data(#"{"model":"e","input":[[1,2],[3,4,5]]}"#.utf8))
        #expect(batchTokens.inputs == [.tokens([1, 2]), .tokens([3, 4, 5])])
    }

    /// Refuses unknown fields, empty inputs, invalid encoding formats, and non-positive dimensions with HTTP 400.
    @Test func refusesInvalidInputsAndUnsupportedFields() {
        let badPayloads = [
            #"{"model":"e","input":""}"#,
            #"{"model":"e","input":[]}"#,
            #"{"model":"e","input":["ok",""]}"#,
            #"{"model":"e","input":[[1],[]]}"#,
            #"{"model":"e","input":"hi","encoding_format":"int8"}"#,
            #"{"model":"e","input":"hi","dimensions":0}"#,
            #"{"model":"e","input":"hi","extra_field":true}"#,
            #"{"input":"hi"}"#,
        ]
        for payload in badPayloads {
            #expect(throws: APIError.self) {
                _ = try EmbeddingsRequest.parse(Data(payload.utf8))
            }
        }
    }

    /// Encodes embedding vectors as JSON float arrays and little-endian IEEE 754 float32 base64 strings.
    @Test func formatsFloatAndBase64Responses() throws {
        let vectors: [[Float]] = [[0.5, -1.0], [2.0, 0.25]]

        let floatResponse = EmbeddingsResponse.format(
            model: "embed-1", vectors: vectors, encodingFormat: .float, promptTokens: 7)
        let floatData = Data(floatResponse.serialized.utf8)
        let floatJSON = try #require(JSONSerialization.jsonObject(with: floatData) as? [String: Any])
        #expect(floatJSON["object"] as? String == "list")
        #expect(floatJSON["model"] as? String == "embed-1")
        let floatItems = try #require(floatJSON["data"] as? [[String: Any]])
        #expect(floatItems.count == 2)
        #expect(floatItems[0]["index"] as? Int == 0)
        #expect(floatItems[1]["index"] as? Int == 1)
        let usage = try #require(floatJSON["usage"] as? [String: Any])
        #expect(usage["prompt_tokens"] as? Int == 7)
        #expect(usage["total_tokens"] as? Int == 7)

        let base64Response = EmbeddingsResponse.format(
            model: "embed-1", vectors: vectors, encodingFormat: .base64, promptTokens: 7)
        let base64Data = Data(base64Response.serialized.utf8)
        let base64JSON = try #require(JSONSerialization.jsonObject(with: base64Data) as? [String: Any])
        let base64Items = try #require(base64JSON["data"] as? [[String: Any]])
        let encodedFirst = try #require(base64Items[0]["embedding"] as? String)
        let rawBytes = try #require(Data(base64Encoded: encodedFirst))
        #expect(rawBytes.count == 8)
        let decodedFirst = rawBytes.withUnsafeBytes { buffer -> [Float] in
            (0..<2).map { index in
                Float(bitPattern: buffer.loadUnaligned(fromByteOffset: index * 4, as: UInt32.self).littleEndian)
            }
        }
        #expect(decodedFirst == [0.5, -1.0])
    }
}
