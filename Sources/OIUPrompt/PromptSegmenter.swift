import Foundation
import OIUProtocol

/// One piece of a rendered prompt, with how the tokenizer must read it.
///
/// Control pieces are the chat protocol itself, so special-token strings in them
/// become special tokens. Data pieces are what users, tools and the model wrote,
/// so special-token strings in them stay plain text, and no token joins a data
/// piece to its neighbours.
struct PromptSegment: Equatable {
    let range: Range<String.Index>
    let control: Bool
}

/// Splits any rendered chat prompt into control and data pieces by rendering the
/// chat template a second time with unique random markers in place of message
/// data strings, then matching the real rendered text against the control pieces
/// and expected data values.
///
/// Works for every model family and template without hardcoding template prose.
/// Image content items stay untouched so the template emits image placeholders
/// inside control pieces, while literal `<|image_pad|>`, `<|im_end|>` or `<think>`
/// inside user, tool or assistant text stay inside data pieces. If a template
/// transforms or drops markers in an unexpected way, returns nil so the caller
/// logs the fallback and encodes in one pass.
enum PromptSegmenter {
    /// Replaces message data strings in `request` with random markers, renders
    /// the marked request via `render`, and maps the resulting boundaries onto
    /// `text`. Returns nil when the template alters data in an unrecognized way.
    static func segments(
        of text: String,
        request: ChatRequest,
        render: (ChatRequest) throws -> String
    ) -> [PromptSegment]? {
        let nonce = randomHex(16)
        let prefix = "__OIU_SEG_\(nonce)_"
        // Refuse the vanishingly unlikely case where the prompt already holds the random prefix.
        guard !text.contains(prefix) else { return nil }

        var originals: [String: String] = [:]
        var nextIdentifier = 0
        func makeMarker(for original: String) -> String? {
            // Leave empty and whitespace-only strings untouched so Jinja truthiness checks
            // such as `{% if message.content %}` or `{% if content|trim %}` take the same
            // branch in both renders. Pure whitespace cannot contain special tokens.
            guard !trimmed(original).isEmpty else { return nil }
            let marker = "\(prefix)\(nextIdentifier)__"
            nextIdentifier += 1
            originals[marker] = original
            return marker
        }

        var marked = request
        marked.messages = request.messages.map { replaceMessageData($0, makeMarker: makeMarker) }
        if originals.isEmpty {
            guard !text.isEmpty else { return [] }
            return [PromptSegment(range: text.startIndex..<text.endIndex, control: true)]
        }

        guard let markedText = try? render(marked) else { return nil }
        guard let parts = splitMarkedText(markedText, prefix: prefix, originals: originals) else {
            return nil
        }
        return align(text: text, controls: parts.controls, markers: parts.markers, originals: originals)
    }

    /// Replaces data strings inside one message (content, reasoning, and tool-call arguments)
    /// while leaving roles, metadata, and image/video items untouched.
    private static func replaceMessageData(
        _ message: OrderedJSON, makeMarker: (String) -> String?
    ) -> OrderedJSON {
        guard var object = message.object else { return message }
        if let content = object["content"] {
            object["content"] = replaceContent(content, makeMarker: makeMarker)
        }
        if let reasoning = object["reasoning_content"] {
            object["reasoning_content"] = replaceContent(reasoning, makeMarker: makeMarker)
        }
        if let reasoning = object["reasoning"] {
            object["reasoning"] = replaceContent(reasoning, makeMarker: makeMarker)
        }
        if case .array(let calls) = object["tool_calls"] {
            object["tool_calls"] = .array(calls.map { replaceToolCall($0, makeMarker: makeMarker) })
        }
        return .object(object)
    }

    /// Replaces text strings inside a message's content or reasoning field while leaving image items intact.
    private static func replaceContent(
        _ value: OrderedJSON, makeMarker: (String) -> String?
    ) -> OrderedJSON {
        switch value {
        case .string(let text):
            return makeMarker(text).map(OrderedJSON.string) ?? value
        case .array(let items):
            return .array(
                items.map { item in
                    if case .string(let text) = item {
                        return makeMarker(text).map(OrderedJSON.string) ?? item
                    }
                    guard var object = item.object else { return item }
                    let type = object["type"]
                    if type == nil || type == .null || type?.string == "text",
                        case .string(let text) = object["text"],
                        let marker = makeMarker(text)
                    {
                        object["text"] = .string(marker)
                        return .object(object)
                    }
                    return item
                })
        default:
            return value
        }
    }

    /// Replaces string argument values inside one assistant tool call so untrusted text inside
    /// echoed tool-call arguments cannot inject special tokens. When `arguments` is a JSON-encoded
    /// string, replaces string leaves inside the parsed JSON and re-serializes so any downstream
    /// adapter or template that parses JSON arguments still receives valid JSON.
    private static func replaceToolCall(
        _ call: OrderedJSON, makeMarker: (String) -> String?
    ) -> OrderedJSON {
        guard var object = call.object else { return call }
        if var function = object["function"]?.object {
            if let arguments = function["arguments"] {
                function["arguments"] = replaceToolCallArguments(arguments, makeMarker: makeMarker)
            }
            object["function"] = .object(function)
            return .object(object)
        }
        if let arguments = object["arguments"] {
            object["arguments"] = replaceToolCallArguments(arguments, makeMarker: makeMarker)
        }
        return .object(object)
    }

    /// Replaces string leaves in tool-call `arguments`, preserving valid JSON when `arguments` is a JSON string.
    private static func replaceToolCallArguments(
        _ arguments: OrderedJSON, makeMarker: (String) -> String?
    ) -> OrderedJSON {
        if case .string(let raw) = arguments, let parsed = try? OrderedJSON.parse(raw) {
            return .string(replaceJSONStrings(parsed, makeMarker: makeMarker).serialized)
        }
        return replaceJSONStrings(arguments, makeMarker: makeMarker)
    }

    /// Recursively replaces string leaves inside a JSON value with markers.
    private static func replaceJSONStrings(
        _ value: OrderedJSON, makeMarker: (String) -> String?
    ) -> OrderedJSON {
        switch value {
        case .string(let text):
            return makeMarker(text).map(OrderedJSON.string) ?? value
        case .array(let items):
            return .array(items.map { replaceJSONStrings($0, makeMarker: makeMarker) })
        case .object(let dictionary):
            var replaced = OrderedObject()
            for (key, item) in dictionary {
                replaced[key] = replaceJSONStrings(item, makeMarker: makeMarker)
            }
            return .object(replaced)
        default:
            return value
        }
    }

    /// Splits `markedText` into `controls` (`markers.count + 1` elements) and `markers`.
    /// Returns nil if any prefix occurrence is not a complete known marker.
    private static func splitMarkedText(
        _ markedText: String, prefix: String, originals: [String: String]
    ) -> (controls: [String], markers: [String])? {
        var controls: [String] = []
        var markers: [String] = []
        var cursor = markedText.startIndex
        while let start = markedText[cursor...].range(of: prefix)?.lowerBound {
            controls.append(String(markedText[cursor..<start]))
            let digitsStart = markedText.index(start, offsetBy: prefix.count)
            guard let endRange = markedText[digitsStart...].range(of: "__") else { return nil }
            let marker = String(markedText[start..<endRange.upperBound])
            guard originals[marker] != nil else { return nil }
            markers.append(marker)
            cursor = endRange.upperBound
        }
        controls.append(String(markedText[cursor...]))
        return (controls, markers)
    }

    /// Aligns the real rendered `text` against the alternating `controls` and `markers`.
    /// Never searches forward for a control delimiter inside data, so special tokens or
    /// control strings pasted into user text cannot end a data piece early.
    private static func align(
        text: String, controls: [String], markers: [String], originals: [String: String]
    ) -> [PromptSegment]? {
        var segments: [PromptSegment] = []
        var cursor = text.startIndex

        guard matchControl(controls[0], in: text, cursor: &cursor, segments: &segments) else {
            return nil
        }

        for index in markers.indices {
            guard let original = originals[markers[index]] else { return nil }
            let nextControl = controls[index + 1]
            let isLast = index == markers.count - 1
            let variants = DataVariant.ordered(followedByEmptyControl: nextControl.isEmpty && !isLast)

            var matchedEnd: String.Index?
            // Usually the first variant matches, so each one is built only when it is needed.
            for variant in variants {
                let candidate = variant.text(of: original)
                guard text.utf8[cursor...].starts(with: candidate.utf8) else { continue }
                let afterData = text.utf8.index(cursor, offsetBy: candidate.utf8.count)
                guard text.utf8[afterData...].starts(with: nextControl.utf8) else { continue }
                if isLast {
                    let afterControl = text.utf8.index(afterData, offsetBy: nextControl.utf8.count)
                    guard afterControl == text.endIndex else { continue }
                }
                matchedEnd = afterData
                break
            }
            guard let dataEnd = matchedEnd else { return nil }
            if cursor < dataEnd {
                segments.append(PromptSegment(range: cursor..<dataEnd, control: false))
            }
            cursor = dataEnd
            guard matchControl(nextControl, in: text, cursor: &cursor, segments: &segments) else {
                return nil
            }
        }
        guard cursor == text.endIndex else { return nil }
        return segments
    }

    /// Turns the body of each Qwen XML tool call into one data piece, from after `<tool_call>\n` up to `</tool_call>`.
    ///
    /// Qwen4's own encoder reads the body in one go, and the model writes it that way. With a cut around each argument, a value that ends with a newline would give two newline tokens instead of one, so the prompt would differ from what the model wrote. Only control pieces are searched for the tags, so tags inside an argument cannot end the body early. The examples in the tool instructions stay as they are, because they open and close within one control piece.
    static func joiningToolCallBodies(_ segments: [PromptSegment], in text: String) -> [PromptSegment] {
        let opening = "<tool_call>\n"
        var joined: [PromptSegment] = []
        var bodyStart: String.Index?
        for segment in segments {
            var range = segment.range
            if let start = bodyStart {
                guard segment.control, let close = text[range].range(of: "</tool_call>") else { continue }
                joined.append(PromptSegment(range: start..<close.lowerBound, control: false))
                bodyStart = nil
                range = close.lowerBound..<range.upperBound
            }
            if segment.control, let last = text[range].range(of: opening + "<function=", options: .backwards),
                text[last.upperBound..<range.upperBound].range(of: "</tool_call>") == nil
            {
                let start = text.index(last.lowerBound, offsetBy: opening.count)
                bodyStart = start
                range = range.lowerBound..<start
            }
            joined.append(PromptSegment(range: range, control: segment.control))
        }
        // A body that never closes is not a tool call, so the pieces stay as they were.
        return bodyStart == nil ? joined : segments
    }

    /// Matches `expected` literally at `cursor`, appending a control segment when non-empty.
    private static func matchControl(
        _ expected: String, in text: String, cursor: inout String.Index, segments: inout [PromptSegment]
    ) -> Bool {
        guard text.utf8[cursor...].starts(with: expected.utf8) else { return false }
        let end = text.utf8.index(cursor, offsetBy: expected.utf8.count)
        if cursor < end {
            segments.append(PromptSegment(range: cursor..<end, control: true))
        }
        cursor = end
        return true
    }

    /// The ways in which a template may write a data string.
    private enum DataVariant {
        case original, trimmed, trimmedLeading, trimmedTrailing
        case jsonInterior, jsonQuoted, trimmedJSONInterior, trimmedJSONQuoted

        /// The variants in the order in which they are tried. With no control text to mark the end, the longer ones come first.
        static func ordered(followedByEmptyControl: Bool) -> [DataVariant] {
            let plain: [DataVariant] =
                followedByEmptyControl
                ? [.original, .trimmedLeading, .trimmedTrailing, .trimmed]
                : [.original, .trimmed, .trimmedLeading, .trimmedTrailing]
            return plain + [.jsonInterior, .jsonQuoted, .trimmedJSONInterior, .trimmedJSONQuoted]
        }

        /// Writes `original` in this way.
        func text(of original: String) -> String {
            switch self {
            case .original: original
            case .trimmed: PromptSegmenter.trimmed(original)
            case .trimmedLeading: PromptSegmenter.trimmed(original, trailing: false)
            case .trimmedTrailing: PromptSegmenter.trimmed(original, leading: false)
            case .jsonInterior: String(OrderedJSON.string(original).serialized.dropFirst().dropLast())
            case .jsonQuoted: OrderedJSON.string(original).serialized
            case .trimmedJSONInterior: DataVariant.jsonInterior.text(of: PromptSegmenter.trimmed(original))
            case .trimmedJSONQuoted: DataVariant.jsonQuoted.text(of: PromptSegmenter.trimmed(original))
            }
        }
    }

    /// Trims whitespace and newlines as Jinja's `trim` filter does.
    static func trimmed(_ text: String, leading: Bool = true, trailing: Bool = true) -> String {
        let scalars = text.unicodeScalars
        var start = scalars.startIndex
        var end = scalars.endIndex
        let set = CharacterSet.whitespacesAndNewlines
        if leading {
            while start < end, set.contains(scalars[start]) { start = scalars.index(after: start) }
        }
        if trailing {
            while start < end, set.contains(scalars[scalars.index(before: end)]) { end = scalars.index(before: end) }
        }
        return String(scalars[start..<end])
    }
}
