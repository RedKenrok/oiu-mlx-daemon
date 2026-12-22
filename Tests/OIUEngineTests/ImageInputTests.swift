import CoreGraphics
import Foundation
import ImageIO
import MLX
import MLXLMCommon
import Testing
import UniformTypeIdentifiers

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// Verifies inline image parsing across all three API formats, size and URL refusals, cache key
/// separation, SSD target-state persistence, and copy-proposer skipping of image tokens.
struct ImageInputTests {
    /// Creates a minimal valid PNG image filled with a single RGB color.
    static func makePNG(red: CGFloat, green: CGFloat, blue: CGFloat) throws -> Data {
        let width = 8
        let height = 8
        let space = CGColorSpaceCreateDeviceRGB()
        guard
            let context = CGContext(
                data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: space,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { throw APIError.server("Could not create test CGContext.") }
        context.setFillColor(red: red, green: green, blue: blue, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        guard let image = context.makeImage() else { throw APIError.server("Could not create test CGImage.") }
        let output = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(output, UTType.png.identifier as CFString, 1, nil)
        else { throw APIError.server("Could not create PNG destination.") }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw APIError.server("Could not finalize PNG.")
        }
        return output as Data
    }

    /// Parses valid inline images across Chat Completions, Anthropic Messages (user + tool_result),
    /// and OpenAI Responses (user + function_call_output).
    @Test func parsesInlineImagesAcrossAllThreeAPIs() throws {
        let png = try Self.makePNG(red: 1, green: 0, blue: 0)
        let base64 = png.base64EncodedString()
        let dataURL = "data:image/png;base64,\(base64)"

        // OpenAI Chat Completions user message with image_url.
        let chatBody = Data(
            """
            {"model":"m","messages":[{"role":"user","content":[
              {"type":"text","text":"Describe this:"},
              {"type":"image_url","image_url":{"url":"\(dataURL)","detail":"high"}}
            ]}]}
            """.utf8)
        let chat = try ChatRequest.parse(chatBody)
        #expect(chat.images.count == 1)
        #expect(chat.images[0].mediaType == "image/png")
        #expect(chat.images[0].retainedMemoryBytes == png.count)
        #expect(chat.images[0].originalWidth > 0 && chat.images[0].originalHeight > 0)
        let chatParts = try #require(chat.messages[0]["content"]?.array)
        #expect(chatParts.count == 2)
        #expect(chatParts[1]["type"]?.string == "image")

        // Anthropic Messages user message + tool_result containing inline base64 images.
        let anthropicBody = Data(
            """
            {"model":"m","max_tokens":64,"messages":[
              {"role":"user","content":[
                {"type":"text","text":"Look:"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"\(base64)"}}
              ]},
              {"role":"assistant","content":[
                {"type":"tool_use","id":"call_1","name":"bash","input":{"cmd":"cat a.png"}}
              ]},
              {"role":"user","content":[
                {"type":"tool_result","tool_use_id":"call_1","content":[
                  {"type":"text","text":"output"},
                  {"type":"image","source":{"type":"base64","media_type":"image/png","data":"\(base64)"}}
                ]}
              ]}
            ]}
            """.utf8)
        let anthropic = try AnthropicRequest.parse(anthropicBody)
        #expect(anthropic.images.count == 2)
        let toolContent = try #require(anthropic.messages[2]["content"]?.array)
        #expect(toolContent.count == 2)
        #expect(toolContent[1]["type"]?.string == "image")

        // OpenAI Responses user message + function_call_output containing input_image.
        let responsesBody = Data(
            """
            {"model":"m","input":[
              {"role":"user","content":[
                {"type":"input_text","text":"Look:"},
                {"type":"input_image","image_url":"\(dataURL)","detail":"high"}
              ]},
              {"type":"function_call","call_id":"call_1","name":"bash","arguments":"{\\"cmd\\":\\"cat a.png\\"}"},
              {"type":"function_call_output","call_id":"call_1","output":[
                {"type":"input_text","text":"output"},
                {"type":"input_image","image_url":"\(dataURL)"}
              ]}
            ]}
            """.utf8)
        let responses = try ResponsesRequest.parse(responsesBody)
        #expect(responses.images.count == 2)
        let outputParts = try #require(responses.messages[2]["content"]?.array)
        #expect(outputParts.count == 2)
        #expect(outputParts[1]["type"]?.string == "image")
    }

    /// Refuses remote http/https URLs, oversized payloads, invalid MIME types, and corrupt bytes with HTTP 400.
    @Test func refusesRemoteURLsOversizedAndCorruptImages() throws {
        // Remote URLs refused across all three APIs.
        let remoteChat = Data(
            #"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}"#
                .utf8)
        let remoteAnthropic = Data(
            #"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]}"#
                .utf8)
        let remoteResponses = Data(
            #"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"http://example.com/a.png"}]}]}"#
                .utf8)
        for body in [remoteChat] {
            #expect(throws: APIError.self) { _ = try ChatRequest.parse(body) }
        }
        #expect(throws: APIError.self) { _ = try AnthropicRequest.parse(remoteAnthropic) }
        #expect(throws: APIError.self) { _ = try ResponsesRequest.parse(remoteResponses) }

        // Oversized image names the 20 MiB limit.
        let oversized = Data(repeating: 0x41, count: InlineImage.maxImageBytes + 1)
        do {
            _ = try InlineImage.fromBytes(oversized, mediaType: "image/png")
            Issue.record("Expected oversized image to throw.")
        } catch let error as APIError {
            #expect(error.status == 400)
            #expect(error.message.contains("20 MiB"))
        }

        // Unsupported media type and corrupt image bytes fail with HTTP 400.
        #expect(throws: APIError.self) { _ = try InlineImage.fromBytes(Data([1, 2, 3]), mediaType: "image/bmp") }
        #expect(throws: APIError.self) { _ = try InlineImage.fromBytes(Data([1, 2, 3]), mediaType: "image/png") }

        // Assistant messages cannot contain image_url parts.
        let png = try Self.makePNG(red: 0, green: 1, blue: 0)
        let assistantImage = Data(
            #"{"model":"m","messages":[{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,\#(png.base64EncodedString())"}}]}]}"#
                .utf8)
        #expect(throws: APIError.self) { _ = try ChatRequest.parse(assistantImage) }
    }

    /// Produces distinct negative cache keys per image and keeps ContextCopyProposer from copying across them.
    @Test func imageCacheKeysSeparateImagesAndSkipCopyProposer() throws {
        let red = try InlineImage.fromBytes(try Self.makePNG(red: 1, green: 0, blue: 0), mediaType: "image/png")
        let blue = try InlineImage.fromBytes(try Self.makePNG(red: 0, green: 0, blue: 1), mediaType: "image/png")
        #expect(red.sha256 != blue.sha256)

        let redKeys = (0..<16).map { red.cacheKey(patchIndex: $0) }
        let blueKeys = (0..<16).map { blue.cacheKey(patchIndex: $0) }
        #expect(redKeys.allSatisfy { $0 < 0 })
        #expect(blueKeys.allSatisfy { $0 < 0 })
        #expect(redKeys != blueKeys)

        #if !OIU_REQUIRED_PATCHES_ONLY
            // ContextCopyProposer never proposes when the tail sits on negative image keys, and stops
            // before negative keys when proposing text.
            let repeatedText = [10, 11, 12, 13, 14, 15, 16, 17]
            let proposer = ContextCopyProposer(
                context: repeatedText + redKeys + [99, 100] + repeatedText, minimumMatch: 6)
            #expect(proposer.propose(limit: 7).isEmpty)

            let textAfterText = ContextCopyProposer(
                context: repeatedText + [40, 41] + redKeys + repeatedText, minimumMatch: 6)
            #expect(textAfterText.propose(limit: 7) == [40, 41])
        #endif
    }

    /// Persists and restores `LMOutput.State` arrays (such as VLM M-RoPE ropeDeltas) through DiskCache point files.
    @Test func diskCachePersistsTargetStateAndSeparatesDifferentImages() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "vlm-state-test", limit: 1 << 24)

        let red = try InlineImage.fromBytes(try Self.makePNG(red: 1, green: 0, blue: 0), mediaType: "image/png")
        let blue = try InlineImage.fromBytes(try Self.makePNG(red: 0, green: 0, blue: 1), mediaType: "image/png")
        let redKeys = [1, 2, red.cacheKey(patchIndex: 0), red.cacheKey(patchIndex: 1), 3, 4]
        let blueKeys = [1, 2, blue.cacheKey(patchIndex: 0), blue.cacheKey(patchIndex: 1), 3, 4]

        let layer = KVCacheSimple()
        let keysTensor = MLXArray.zeros([1, 2, 6, 4], dtype: .float16)
        let valuesTensor = MLXArray.ones([1, 2, 6, 4], dtype: .float16)
        _ = layer.update(keys: keysTensor, values: valuesTensor)
        eval(layer.state)

        let entry = PromptCache.Entry(layers: [layer])
        entry.tokens = redKeys
        var state = LMOutput.State()
        let deltaKey = LMOutput.Key<MLXArray>("qwen35.ropeDeltas")
        state[deltaKey] = MLXArray([-4 as Int32]).reshaped(1, 1)
        entry.states[6] = state
        entry.takeSnapshot()
        try disk.write(entry)

        let reopened = try DiskCache(cacheDirectory: directory.path, fingerprint: "vlm-state-test", limit: 1 << 24)
        let redName = try #require(reopened.records.first { $0.value.tokens == redKeys }?.key)
        let loaded = try reopened.load(redName, length: 6, fresh: [KVCacheSimple()], snapshotLayers: [])
        let restoredDelta = try #require(loaded.states[6]?[deltaKey])
        #expect(restoredDelta.asArray(Int32.self) == [-4])

        // Blue prompt has a different image hash, so it cannot reuse the red entry past token index 2.
        let blueRecord = reopened.records[redName]
        #expect(blueRecord != nil)
        let usable = PromptCache.reusableLength(
            entryTokens: blueRecord!.tokens, restorableLengths: blueRecord!.resumableLengths, prompt: blueKeys)
        #expect(usable == 0)
    }

    /// Ensures snapshot intervals never cut inside an image's expanded placeholder token span.
    @Test func resumePointsNeverSplitAnImageRange() {
        let prompt = RenderedPrompt(
            tokens: Array(0..<200),
            cacheKeys: Array(0..<200),
            imageRanges: [40..<120],
            primedReasoning: false,
            resumeLength: 190,
            snapshotPoints: [20, 190])
        let points = Engine.resumePoints(prompt, interval: 50)
        #expect(!points.contains(50))
        #expect(!points.contains(100))
        #expect(points.contains(120))
        #expect(points.contains(150))
        #expect(points.contains(190))
    }
}
