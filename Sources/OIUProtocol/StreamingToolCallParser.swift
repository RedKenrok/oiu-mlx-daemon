import Foundation

/// Incrementally parses Qwen XML (`<tool_call><function=NAME><parameter=KEY>...</parameter></function></tool_call>`)
/// and Hermes JSON (`<tool_call>{"name": "NAME", "arguments": {...}}</tool_call>`) tool calls from streamed
/// text chunks, emitting `.toolCallStart`, `.toolCallArgumentsDelta`, and `.toolCallFinish` as tokens arrive.
/// Falls back to plain `.content` if a `<tool_call>` block header is malformed so no generated text is ever dropped.
public struct StreamingToolCallParser: Sendable {
    /// Whether a parameter schema expects a JSON string (streamed immediately) or a raw JSON scalar/container.
    public enum ParameterKind: Sendable, Equatable {
        case string
        case rawJSON
    }

    private enum State {
        case normal
        case header(buffer: String)
        case xmlExpectParam(index: Int, toolName: String, firstParam: Bool, buffer: String)
        case xmlStringParam(
            index: Int, toolName: String, leadingNewlinePending: Bool, lookahead: String)
        case xmlStringParamConfirmClose(
            index: Int, toolName: String, beforeClose: String, afterClose: String)
        case xmlRawParam(index: Int, toolName: String, confirmed: String, buffer: String)
        case xmlRawParamConfirmClose(
            index: Int, toolName: String, confirmed: String, beforeClose: String, afterClose: String)
        case xmlAfterFunction(index: Int, buffer: String)
        case jsonArgs(index: Int, started: Bool, depth: Int, inString: Bool, escaped: Bool, buffer: String)
        case jsonAfterArgs(index: Int, buffer: String)
        case jsonBuffered(buffer: String)
    }

    static let openTag = "<tool_call>"
    private static let closeTag = "</tool_call>"
    private static let closeParamTag = "</parameter>"
    private static let closeFunctionTag = "</function>"
    private static let maxHeaderBytes = 256
    private static let maxBufferedJSONBytes = 16 * 1024 * 1024

    private let parameterKinds: [String: [String: ParameterKind]]
    private let idGenerator: @Sendable () -> String
    private var state: State = .normal
    private var normalHoldback = ""
    private var nextToolIndex = 0

    /// Builds a streaming parser with optional per-tool parameter schemas extracted from `tools`.
    public init(
        tools: [OrderedJSON]? = nil,
        idGenerator: @escaping @Sendable () -> String = { "call_" + randomHex(24) }
    ) {
        self.parameterKinds = Self.extractParameterKinds(from: tools)
        self.idGenerator = idGenerator
    }

    /// Whether the text so far ends inside a tool call, after its opening tag.
    var isInsideCall: Bool {
        if case .normal = state { return false }
        return true
    }

    /// Feeds one text chunk and returns every complete content or tool-call event ready to emit immediately.
    public mutating func feed(_ chunk: String) -> [EngineEvent] {
        guard !chunk.isEmpty else { return [] }
        var events: [EngineEvent] = []
        var pending = chunk
        while !pending.isEmpty {
            switch state {
            case .normal:
                let combined = normalHoldback + pending
                normalHoldback = ""
                pending = ""
                if let range = combined.range(of: Self.openTag) {
                    let prefix = String(combined[..<range.lowerBound])
                    if !prefix.isEmpty {
                        events.append(.content(prefix))
                    }
                    state = .header(buffer: "")
                    pending = String(combined[range.upperBound...])
                } else {
                    let holdLength = Self.trailingPrefixLength(of: combined, matching: Self.openTag)
                    if holdLength > 0 {
                        let splitIndex = combined.index(combined.endIndex, offsetBy: -holdLength)
                        let safe = String(combined[..<splitIndex])
                        if !safe.isEmpty {
                            events.append(.content(safe))
                        }
                        normalHoldback = String(combined[splitIndex...])
                    } else if !combined.isEmpty {
                        events.append(.content(combined))
                    }
                }

            case .header(var buffer):
                buffer.append(pending)
                pending = ""
                if let parsed = Self.parseXMLFunctionHeader(buffer) {
                    let index = nextToolIndex
                    nextToolIndex += 1
                    events.append(.toolCallStart(index: index, id: idGenerator(), name: parsed.name))
                    events.append(.toolCallArgumentsDelta(index: index, delta: "{"))
                    state = .xmlExpectParam(index: index, toolName: parsed.name, firstParam: true, buffer: "")
                    pending = parsed.remainder
                } else if let parsed = Self.parseJSONHeader(buffer) {
                    let index = nextToolIndex
                    nextToolIndex += 1
                    events.append(.toolCallStart(index: index, id: idGenerator(), name: parsed.name))
                    state = .jsonArgs(
                        index: index, started: false, depth: 0, inString: false, escaped: false, buffer: "")
                    pending = parsed.remainder
                } else if Self.startsJSONArgumentsBeforeName(buffer) {
                    // Reversed Hermes JSON key order (`"arguments"` before `"name"`): buffer the
                    // full JSON object until `</tool_call>` so we know the tool name before emitting.
                    state = .jsonBuffered(buffer: "")
                    pending = buffer
                } else if buffer.contains(Self.closeTag) || buffer.utf8.count > Self.maxHeaderBytes {
                    // Malformed tool-call block: flush raw text as visible content and return to normal mode.
                    events.append(.content(Self.openTag + buffer))
                    state = .normal
                } else {
                    state = .header(buffer: buffer)
                }

            case .xmlExpectParam(let index, let toolName, let firstParam, var buffer):
                buffer.append(pending)
                pending = ""
                let trimmed = Self.dropLeadingWhitespace(buffer)
                if trimmed.isEmpty {
                    state = .xmlExpectParam(index: index, toolName: toolName, firstParam: firstParam, buffer: "")
                } else if trimmed.hasPrefix("<parameter=") {
                    if let gt = trimmed.firstIndex(of: ">") {
                        let paramName = String(
                            trimmed[trimmed.index(trimmed.startIndex, offsetBy: "<parameter=".count)..<gt]
                        ).trimmingCharacters(in: .whitespacesAndNewlines)
                        let remainder = String(trimmed[trimmed.index(after: gt)...])
                        let keyPrefix = (firstParam ? "" : ",") + Self.jsonStringLiteral(paramName) + ":"
                        let kind = parameterKinds[toolName]?[paramName] ?? .string
                        switch kind {
                        case .string:
                            events.append(.toolCallArgumentsDelta(index: index, delta: keyPrefix + "\""))
                            state = .xmlStringParam(
                                index: index, toolName: toolName, leadingNewlinePending: true, lookahead: "")
                        case .rawJSON:
                            events.append(.toolCallArgumentsDelta(index: index, delta: keyPrefix))
                            state = .xmlRawParam(index: index, toolName: toolName, confirmed: "", buffer: "")
                        }
                        pending = remainder
                    } else {
                        state = .xmlExpectParam(
                            index: index, toolName: toolName, firstParam: firstParam, buffer: trimmed)
                    }
                } else if trimmed.hasPrefix(Self.closeFunctionTag) {
                    events.append(.toolCallArgumentsDelta(index: index, delta: "}"))
                    let remainder = String(trimmed.dropFirst(Self.closeFunctionTag.count))
                    state = .xmlAfterFunction(index: index, buffer: "")
                    pending = remainder
                } else if trimmed.hasPrefix(Self.closeTag) {
                    events.append(.toolCallArgumentsDelta(index: index, delta: "}"))
                    events.append(.toolCallFinish(index: index))
                    state = .normal
                    pending = String(trimmed.dropFirst(Self.closeTag.count))
                } else if Self.isPrefixOfAny(
                    trimmed, candidates: ["<parameter=", Self.closeFunctionTag, Self.closeTag])
                {
                    state = .xmlExpectParam(index: index, toolName: toolName, firstParam: firstParam, buffer: trimmed)
                } else {
                    // Unexpected text inside XML function block: close JSON cleanly and resume normal text.
                    events.append(.toolCallArgumentsDelta(index: index, delta: "}"))
                    events.append(.toolCallFinish(index: index))
                    state = .normal
                    pending = trimmed
                }

            case .xmlStringParam(let index, let toolName, var leadingNewlinePending, var lookahead):
                lookahead.append(pending)
                pending = ""
                if leadingNewlinePending, let first = lookahead.first {
                    if first == "\n" {
                        lookahead.removeFirst()
                    }
                    leadingNewlinePending = false
                }
                if let closeRange = lookahead.range(of: Self.closeParamTag) {
                    let beforeClose = String(lookahead[..<closeRange.lowerBound])
                    let afterClose = String(lookahead[closeRange.upperBound...])
                    state = .xmlStringParamConfirmClose(
                        index: index, toolName: toolName, beforeClose: beforeClose, afterClose: "")
                    pending = afterClose
                } else {
                    // Hold back at most `"\n</parameter>".count` characters so a split closing tag
                    // or the newline right before `</parameter>` is never emitted early.
                    let holdCount = Self.closeParamTag.count + 1
                    if lookahead.count > holdCount {
                        let split = lookahead.index(lookahead.endIndex, offsetBy: -holdCount)
                        let safe = String(lookahead[..<split])
                        lookahead = String(lookahead[split...])
                        let encoded = Self.jsonEscapeFragment(safe)
                        if !encoded.isEmpty {
                            events.append(.toolCallArgumentsDelta(index: index, delta: encoded))
                        }
                    }
                    state = .xmlStringParam(
                        index: index, toolName: toolName,
                        leadingNewlinePending: leadingNewlinePending, lookahead: lookahead)
                }

            case .xmlStringParamConfirmClose(let index, let toolName, let beforeClose, var afterClose):
                afterClose.append(pending)
                pending = ""
                let trimmed = Self.dropLeadingWhitespace(afterClose)
                if trimmed.hasPrefix("<parameter=") || trimmed.hasPrefix(Self.closeFunctionTag)
                    || trimmed.hasPrefix(Self.closeTag)
                {
                    var valuePart = beforeClose
                    if valuePart.hasSuffix("\n") {
                        valuePart.removeLast()
                    }
                    let encoded = Self.jsonEscapeFragment(valuePart) + "\""
                    events.append(.toolCallArgumentsDelta(index: index, delta: encoded))
                    state = .xmlExpectParam(index: index, toolName: toolName, firstParam: false, buffer: "")
                    pending = afterClose
                } else if trimmed.isEmpty
                    || Self.isPrefixOfAny(trimmed, candidates: ["<parameter=", Self.closeFunctionTag, Self.closeTag])
                {
                    state = .xmlStringParamConfirmClose(
                        index: index, toolName: toolName, beforeClose: beforeClose, afterClose: afterClose)
                } else {
                    // A literal `</parameter>` inside string content (not followed by XML structure):
                    // emit it as escaped string data and keep reading the parameter value.
                    let encoded = Self.jsonEscapeFragment(beforeClose + Self.closeParamTag)
                    if !encoded.isEmpty {
                        events.append(.toolCallArgumentsDelta(index: index, delta: encoded))
                    }
                    state = .xmlStringParam(
                        index: index, toolName: toolName, leadingNewlinePending: false, lookahead: "")
                    pending = afterClose
                }

            case .xmlRawParam(let index, let toolName, let confirmed, var buffer):
                buffer.append(pending)
                pending = ""
                if let closeRange = buffer.range(of: Self.closeParamTag) {
                    let beforeClose = String(buffer[..<closeRange.lowerBound])
                    let afterClose = String(buffer[closeRange.upperBound...])
                    state = .xmlRawParamConfirmClose(
                        index: index, toolName: toolName, confirmed: confirmed,
                        beforeClose: beforeClose, afterClose: "")
                    pending = afterClose
                } else {
                    state = .xmlRawParam(index: index, toolName: toolName, confirmed: confirmed, buffer: buffer)
                }

            case .xmlRawParamConfirmClose(let index, let toolName, let confirmed, let beforeClose, var afterClose):
                afterClose.append(pending)
                pending = ""
                let trimmed = Self.dropLeadingWhitespace(afterClose)
                if trimmed.hasPrefix("<parameter=") || trimmed.hasPrefix(Self.closeFunctionTag)
                    || trimmed.hasPrefix(Self.closeTag)
                {
                    let raw = (confirmed + beforeClose).trimmingCharacters(in: .whitespacesAndNewlines)
                    let emitted: String
                    if !raw.isEmpty, let parsed = try? OrderedJSON.parse(raw) {
                        emitted = parsed.serialized
                    } else {
                        emitted = Self.jsonStringLiteral(raw)
                    }
                    events.append(.toolCallArgumentsDelta(index: index, delta: emitted))
                    state = .xmlExpectParam(index: index, toolName: toolName, firstParam: false, buffer: "")
                    pending = afterClose
                } else if trimmed.isEmpty
                    || Self.isPrefixOfAny(trimmed, candidates: ["<parameter=", Self.closeFunctionTag, Self.closeTag])
                {
                    state = .xmlRawParamConfirmClose(
                        index: index, toolName: toolName, confirmed: confirmed,
                        beforeClose: beforeClose, afterClose: afterClose)
                } else {
                    state = .xmlRawParam(
                        index: index, toolName: toolName,
                        confirmed: confirmed + beforeClose + Self.closeParamTag, buffer: "")
                    pending = afterClose
                }

            case .xmlAfterFunction(let index, var buffer):
                buffer.append(pending)
                pending = ""
                let trimmed = Self.dropLeadingWhitespace(buffer)
                if trimmed.isEmpty {
                    state = .xmlAfterFunction(index: index, buffer: "")
                } else if trimmed.hasPrefix(Self.closeTag) {
                    events.append(.toolCallFinish(index: index))
                    state = .normal
                    pending = String(trimmed.dropFirst(Self.closeTag.count))
                } else if Self.closeTag.hasPrefix(trimmed) {
                    state = .xmlAfterFunction(index: index, buffer: trimmed)
                } else {
                    events.append(.toolCallFinish(index: index))
                    state = .normal
                    pending = trimmed
                }

            case .jsonArgs(let index, var started, var depth, var inString, var escaped, var buffer):
                let input = buffer + pending
                buffer = ""
                pending = ""
                var emitted = ""
                var finishedAt: String.Index?
                var cursor = input.startIndex
                while cursor < input.endIndex {
                    let ch = input[cursor]
                    let next = input.index(after: cursor)
                    if !started {
                        if ch.isWhitespace {
                            cursor = next
                            continue
                        }
                        if ch == "{" {
                            started = true
                            depth = 1
                            emitted.append(ch)
                            cursor = next
                            continue
                        }
                        // Non-object JSON arguments fallback: close empty object and emit remainder.
                        emitted.append("{}")
                        finishedAt = cursor
                        break
                    }
                    emitted.append(ch)
                    if inString {
                        if escaped {
                            escaped = false
                        } else if ch == "\\" {
                            escaped = true
                        } else if ch == "\"" {
                            inString = false
                        }
                    } else {
                        if ch == "\"" {
                            inString = true
                        } else if ch == "{" {
                            depth += 1
                        } else if ch == "}" {
                            depth -= 1
                            if depth == 0 {
                                finishedAt = next
                                break
                            }
                        }
                    }
                    cursor = next
                }
                if !emitted.isEmpty {
                    events.append(.toolCallArgumentsDelta(index: index, delta: emitted))
                }
                if let finishedAt {
                    state = .jsonAfterArgs(index: index, buffer: "")
                    pending = String(input[finishedAt...])
                } else {
                    state = .jsonArgs(
                        index: index, started: started, depth: depth, inString: inString, escaped: escaped, buffer: "")
                }

            case .jsonAfterArgs(let index, var buffer):
                buffer.append(pending)
                pending = ""
                if let closeRange = buffer.range(of: Self.closeTag) {
                    events.append(.toolCallFinish(index: index))
                    state = .normal
                    pending = String(buffer[closeRange.upperBound...])
                } else if buffer.utf8.count > 64 {
                    events.append(.toolCallFinish(index: index))
                    state = .normal
                    pending = buffer
                } else {
                    state = .jsonAfterArgs(index: index, buffer: buffer)
                }

            case .jsonBuffered(var buffer):
                buffer.append(pending)
                pending = ""
                if let closeRange = buffer.range(of: Self.closeTag) {
                    let rawBody = String(buffer[..<closeRange.lowerBound])
                    let remainder = String(buffer[closeRange.upperBound...])
                    events.append(contentsOf: emitBufferedJSONToolCall(rawBody, fallbackSuffix: Self.closeTag))
                    state = .normal
                    pending = remainder
                } else if buffer.utf8.count > Self.maxBufferedJSONBytes {
                    events.append(.content(Self.openTag + buffer))
                    state = .normal
                } else {
                    state = .jsonBuffered(buffer: buffer)
                }
            }
        }
        return events
    }

    /// Flushes any buffered partial text when generation ends, and closes an open tool call when the model ended the response itself.
    ///
    /// `cutOff` says that something else ended the generation, such as the token limit. The rest of an open call is then unknown, so the call gets no closing text and no `.toolCallFinish`: half a command must not become valid JSON.
    public mutating func finish(cutOff: Bool = false) -> [EngineEvent] {
        var events: [EngineEvent] = []
        if cutOff {
            switch state {
            case .normal, .header: break
            case .jsonBuffered(let buffer):
                // No call has started for the client yet, so the text is still plain content.
                events.append(.content(Self.openTag + buffer))
                state = .normal
                return events
            default:
                state = .normal
                return events
            }
        }
        switch state {
        case .normal:
            if !normalHoldback.isEmpty {
                events.append(.content(normalHoldback))
                normalHoldback = ""
            }
        case .header(let buffer):
            events.append(.content(Self.openTag + buffer))
        case .xmlExpectParam(let index, _, _, _):
            events.append(.toolCallArgumentsDelta(index: index, delta: "}"))
            events.append(.toolCallFinish(index: index))
        case .xmlStringParam(let index, _, _, var lookahead):
            if lookahead.hasSuffix("\n") { lookahead.removeLast() }
            events.append(.toolCallArgumentsDelta(index: index, delta: Self.jsonEscapeFragment(lookahead) + "\"}"))
            events.append(.toolCallFinish(index: index))
        case .xmlStringParamConfirmClose(let index, _, var beforeClose, let afterClose):
            let trimmed = Self.dropLeadingWhitespace(afterClose)
            if trimmed.isEmpty {
                if beforeClose.hasSuffix("\n") { beforeClose.removeLast() }
                events.append(
                    .toolCallArgumentsDelta(index: index, delta: Self.jsonEscapeFragment(beforeClose) + "\"}"))
            } else {
                var full = beforeClose + Self.closeParamTag + afterClose
                if full.hasSuffix("\n") { full.removeLast() }
                events.append(.toolCallArgumentsDelta(index: index, delta: Self.jsonEscapeFragment(full) + "\"}"))
            }
            events.append(.toolCallFinish(index: index))
        case .xmlRawParam(let index, _, let confirmed, let buffer):
            let raw = (confirmed + buffer).trimmingCharacters(in: .whitespacesAndNewlines)
            let value =
                (!raw.isEmpty && (try? OrderedJSON.parse(raw)) != nil) ? raw : Self.jsonStringLiteral(raw)
            events.append(.toolCallArgumentsDelta(index: index, delta: value + "}"))
            events.append(.toolCallFinish(index: index))
        case .xmlRawParamConfirmClose(let index, _, let confirmed, let beforeClose, let afterClose):
            let trimmed = Self.dropLeadingWhitespace(afterClose)
            let rawSource =
                trimmed.isEmpty
                ? (confirmed + beforeClose) : (confirmed + beforeClose + Self.closeParamTag + afterClose)
            let raw = rawSource.trimmingCharacters(in: .whitespacesAndNewlines)
            let value =
                (!raw.isEmpty && (try? OrderedJSON.parse(raw)) != nil) ? raw : Self.jsonStringLiteral(raw)
            events.append(.toolCallArgumentsDelta(index: index, delta: value + "}"))
            events.append(.toolCallFinish(index: index))
        case .xmlAfterFunction(let index, _), .jsonAfterArgs(let index, _):
            events.append(.toolCallFinish(index: index))
        case .jsonArgs(let index, let started, _, _, _, _):
            if !started {
                events.append(.toolCallArgumentsDelta(index: index, delta: "{}"))
            }
            events.append(.toolCallFinish(index: index))
        case .jsonBuffered(let buffer):
            events.append(contentsOf: emitBufferedJSONToolCall(buffer, fallbackSuffix: ""))
        }
        state = .normal
        return events
    }

    /// Parses a buffered Hermes JSON tool call (such as `"arguments"` before `"name"`), falling back
    /// to plain `.content` when the buffered body is not a valid tool-call JSON object.
    private mutating func emitBufferedJSONToolCall(_ rawBody: String, fallbackSuffix: String) -> [EngineEvent] {
        let trimmed = rawBody.trimmingCharacters(in: .whitespacesAndNewlines)
        if let parsed = try? OrderedJSON.parse(trimmed),
            let object = parsed.object,
            let name = object["name"]?.string,
            !name.isEmpty
        {
            let index = nextToolIndex
            nextToolIndex += 1
            let argumentsJSON: String
            if let arguments = object["arguments"] {
                if case .string(let rawArgs) = arguments, (try? OrderedJSON.parse(rawArgs)) != nil {
                    argumentsJSON = rawArgs
                } else {
                    argumentsJSON = arguments.serialized
                }
            } else {
                argumentsJSON = "{}"
            }
            return [
                .toolCallStart(index: index, id: idGenerator(), name: name),
                .toolCallArgumentsDelta(index: index, delta: argumentsJSON),
                .toolCallFinish(index: index),
            ]
        }
        return [.content(Self.openTag + rawBody + fallbackSuffix)]
    }

    /// True when `buffer` begins a JSON object whose `"arguments"` key appears before `"name"`.
    private static func startsJSONArgumentsBeforeName(_ buffer: String) -> Bool {
        let trimmed = dropLeadingWhitespace(buffer)
        guard trimmed.hasPrefix("{"), let argsRange = trimmed.range(of: "\"arguments\"") else { return false }
        let afterArgs = dropLeadingWhitespace(String(trimmed[argsRange.upperBound...]))
        guard afterArgs.hasPrefix(":") else { return false }
        let prefix = String(trimmed[..<argsRange.lowerBound])
        return prefix.range(of: "\"name\"") == nil
    }

    /// Parses `<function=NAME>` at the start of a Qwen XML tool call header.
    private static func parseXMLFunctionHeader(_ buffer: String) -> (name: String, remainder: String)? {
        let trimmed = dropLeadingWhitespace(buffer)
        guard trimmed.hasPrefix("<function="), let gt = trimmed.firstIndex(of: ">") else { return nil }
        let name = String(trimmed[trimmed.index(trimmed.startIndex, offsetBy: "<function=".count)..<gt])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return nil }
        return (name, String(trimmed[trimmed.index(after: gt)...]))
    }

    /// Parses `{"name": "NAME", "arguments":` at the start of a Hermes JSON tool call header.
    private static func parseJSONHeader(_ buffer: String) -> (name: String, remainder: String)? {
        let trimmed = dropLeadingWhitespace(buffer)
        guard trimmed.hasPrefix("{") else { return nil }
        guard let argsRange = trimmed.range(of: "\"arguments\"") else { return nil }
        let afterArgsKey = dropLeadingWhitespace(String(trimmed[argsRange.upperBound...]))
        guard afterArgsKey.hasPrefix(":") else { return nil }
        let remainder = String(afterArgsKey.dropFirst())
        // Extract `"name"` value from the JSON prefix before `"arguments"`.
        let prefix = String(trimmed[..<argsRange.lowerBound])
        guard let nameKey = prefix.range(of: "\"name\"") else { return nil }
        let afterNameKey = dropLeadingWhitespace(String(prefix[nameKey.upperBound...]))
        guard afterNameKey.hasPrefix(":") else { return nil }
        let afterColon = dropLeadingWhitespace(String(afterNameKey.dropFirst()))
        guard afterColon.hasPrefix("\"") else { return nil }
        var escaped = false
        var name = ""
        var cursor = afterColon.index(after: afterColon.startIndex)
        while cursor < afterColon.endIndex {
            let ch = afterColon[cursor]
            if escaped {
                name.append(ch)
                escaped = false
            } else if ch == "\\" {
                escaped = true
            } else if ch == "\"" {
                return name.isEmpty ? nil : (name, remainder)
            } else {
                name.append(ch)
            }
            cursor = afterColon.index(after: cursor)
        }
        return nil
    }

    /// Extracts per-tool parameter kinds (`.string` vs `.rawJSON`) from OpenAI or flat tool schemas.
    private static func extractParameterKinds(from tools: [OrderedJSON]?) -> [String: [String: ParameterKind]] {
        guard let tools else { return [:] }
        var map: [String: [String: ParameterKind]] = [:]
        for tool in tools {
            let name = tool["function"]?["name"]?.string ?? tool["name"]?.string
            let params = tool["function"]?["parameters"] ?? tool["parameters"] ?? tool["input_schema"]
            guard let name, let properties = params?["properties"]?.object else { continue }
            var toolMap: [String: ParameterKind] = [:]
            for (paramName, schema) in properties {
                let type = schema["type"]?.string
                if type == "integer" || type == "number" || type == "boolean" || type == "array" || type == "object" {
                    toolMap[paramName] = .rawJSON
                } else {
                    toolMap[paramName] = .string
                }
            }
            map[name] = toolMap
        }
        return map
    }

    /// Returns the longest suffix length of `text` that is a strict prefix of `target`.
    private static func trailingPrefixLength(of text: String, matching target: String) -> Int {
        let maxLen = min(text.count, target.count - 1)
        guard maxLen > 0 else { return 0 }
        for length in stride(from: maxLen, through: 1, by: -1) {
            let start = text.index(text.endIndex, offsetBy: -length)
            if target.hasPrefix(text[start...]) {
                return length
            }
        }
        return 0
    }

    /// Returns true if `value` is a prefix of at least one string in `candidates`.
    private static func isPrefixOfAny(_ value: String, candidates: [String]) -> Bool {
        candidates.contains { $0.hasPrefix(value) }
    }

    /// Drops leading ASCII/Unicode whitespace from `value`.
    private static func dropLeadingWhitespace(_ value: String) -> String {
        String(value.drop(while: \.isWhitespace))
    }

    /// Encodes `value` as a complete JSON string literal including surrounding quotes.
    private static func jsonStringLiteral(_ value: String) -> String {
        "\"" + jsonEscapeFragment(value) + "\""
    }

    /// JSON-escapes a string fragment without surrounding quotes so fragments stream safely across chunks.
    private static func jsonEscapeFragment(_ value: String) -> String {
        var result = ""
        result.reserveCapacity(value.count)
        for scalar in value.unicodeScalars {
            switch scalar {
            case "\"": result.append("\\\"")
            case "\\": result.append("\\\\")
            case "\n": result.append("\\n")
            case "\r": result.append("\\r")
            case "\t": result.append("\\t")
            case "\u{08}": result.append("\\b")
            case "\u{0C}": result.append("\\f")
            case let control where control.value < 0x20:
                result.append(String(format: "\\u%04x", control.value))
            default:
                result.unicodeScalars.append(scalar)
            }
        }
        return result
    }
}
