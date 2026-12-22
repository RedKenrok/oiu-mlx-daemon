import Foundation

/// LibFuzzer entry point exercising oiu's network-facing and streaming parsers without crashing.
@_cdecl("LLVMFuzzerTestOneInput")
public func fuzzOneInput(_ start: UnsafePointer<UInt8>, _ count: Int) -> CInt {
    let data = Data(bytes: start, count: count)
    switch ProcessInfo.processInfo.environment["OIU_FUZZ_TARGET"] ?? "all" {
    case "ordered_json":
        _ = try? OrderedJSON.parse(data)
    case "chat_request":
        _ = try? ChatRequest.parse(data)
    case "anthropic_request":
        _ = try? AnthropicRequest.parse(data, requireMaxTokens: true)
    case "responses_request":
        _ = try? ResponsesRequest.parse(data)
    case "data_url":
        _ = try? InlineImage.parseDataURL(String(decoding: data, as: UTF8.self))
    case "streaming_tool_call":
        fuzzStreamingToolCall(data)
    default:
        _ = try? OrderedJSON.parse(data)
        _ = try? ChatRequest.parse(data)
        _ = try? AnthropicRequest.parse(data, requireMaxTokens: true)
        _ = try? ResponsesRequest.parse(data)
        _ = try? InlineImage.parseDataURL(String(decoding: data, as: UTF8.self))
        fuzzStreamingToolCall(data)
    }
    return 0
}

/// Feeds decoded bytes into `StreamingToolCallParser` using data-driven chunk boundaries and finishes cleanly.
private func fuzzStreamingToolCall(_ data: Data) {
    let text = String(decoding: data, as: UTF8.self)
    var parser = StreamingToolCallParser(idGenerator: { "call_fuzz" })
    if text.isEmpty {
        _ = parser.finish()
        return
    }
    let chunkSize = max(1, Int((data.first ?? 1) & 0x0F) + 1)
    var index = text.startIndex
    while index < text.endIndex {
        let next = text.index(index, offsetBy: chunkSize, limitedBy: text.endIndex) ?? text.endIndex
        _ = parser.feed(String(text[index..<next]))
        index = next
    }
    _ = parser.finish()
}
