import Foundation
import MLX
import MLXLMCommon
import OIUConfig
import OIUProtocol

/// `LogitProcessor` that combines a forced Hermes JSON tool-call opening prefix, schema-constrained
/// JSON arguments validated by `JSONSchemaAutomaton`, a forced closing suffix (`}\n</tool_call>`),
/// and EOS termination, while leaving any preceding reasoning block unconstrained.
struct ToolArgumentsConstraintProcessor: LogitProcessor {
    private enum Phase: Equatable {
        case prefix(index: Int)
        case arguments
        case suffix(index: Int)
        case done
    }

    private let table: VocabularyTokenTable
    private let prefixTokens: [Int]
    private let suffixTokens: [Int]
    private var automaton: JSONSchemaAutomaton
    private var reasoningGate: ReasoningGate
    private let reasoningStartTokenIDs: Set<Int>
    private let maskCache = AutomatonTokenMaskCache()
    private var phase: Phase

    /// Creates a schema-constrained tool-arguments processor for a forced named tool call.
    init(
        table: VocabularyTokenTable,
        prefixTokens: [Int],
        suffixTokens: [Int],
        automaton: JSONSchemaAutomaton,
        delimiters: ReasoningDelimiters?,
        primedInsideReasoning: Bool,
        reasoningStartTokenIDs: Set<Int>
    ) {
        self.table = table
        self.prefixTokens = prefixTokens
        self.suffixTokens = suffixTokens
        self.automaton = automaton
        self.reasoningGate = ReasoningGate(delimiters: delimiters, primedInside: primedInsideReasoning)
        self.reasoningStartTokenIDs = reasoningStartTokenIDs
        if !prefixTokens.isEmpty {
            self.phase = .prefix(index: 0)
        } else if automaton.isComplete {
            self.phase = suffixTokens.isEmpty ? .done : .suffix(index: 0)
        } else {
            self.phase = .arguments
        }
    }

    mutating func prompt(_ prompt: MLXArray) {}

    /// Enforces the current phase (opening prefix, schema-valid JSON arguments, closing suffix, or EOS).
    func process(logits: MLXArray) -> MLXArray {
        if reasoningGate.isActiveReasoning {
            return logits
        }
        let vocabSize = logits.dim(-1)
        table.ensureSize(vocabSize)
        let originalShape = logits.shape
        let originalType = logits.dtype

        switch phase {
        case .prefix(let index):
            guard index < prefixTokens.count else { return logits }
            let target = prefixTokens[index]
            guard target >= 0, target < vocabSize else { return logits }
            return JSONConstrainedLogitProcessor.keepOnly(
                tokenIDs: [target], in: logits, shape: originalShape, dtype: originalType)

        case .arguments:
            if automaton.isComplete {
                if let firstSuffix = suffixTokens.first, firstSuffix >= 0, firstSuffix < vocabSize {
                    return JSONConstrainedLogitProcessor.keepOnly(
                        tokenIDs: [firstSuffix], in: logits, shape: originalShape, dtype: originalType)
                }
                let allowedEOS = table.eosTokenIDs.filter { $0 >= 0 && $0 < vocabSize }
                if !allowedEOS.isEmpty {
                    return JSONConstrainedLogitProcessor.keepOnly(
                        tokenIDs: Array(allowedEOS), in: logits, shape: originalShape, dtype: originalType)
                }
                return logits
            }
            let validIDs = JSONConstrainedLogitProcessor.resolveValidTokenIDs(
                for: automaton,
                logits: logits,
                table: table,
                maskCache: maskCache,
                allowEOSOnComplete: false,
                reasoningStartTokenIDs: reasoningStartTokenIDs)
            guard !validIDs.isEmpty else { return logits }
            return JSONConstrainedLogitProcessor.keepOnly(
                tokenIDs: validIDs, in: logits, shape: originalShape, dtype: originalType)

        case .suffix(let index):
            guard index < suffixTokens.count else { return logits }
            let target = suffixTokens[index]
            guard target >= 0, target < vocabSize else { return logits }
            return JSONConstrainedLogitProcessor.keepOnly(
                tokenIDs: [target], in: logits, shape: originalShape, dtype: originalType)

        case .done:
            let allowedEOS = table.eosTokenIDs.filter { $0 >= 0 && $0 < vocabSize }
            if !allowedEOS.isEmpty {
                return JSONConstrainedLogitProcessor.keepOnly(
                    tokenIDs: Array(allowedEOS), in: logits, shape: originalShape, dtype: originalType)
            }
            return logits
        }
    }

    /// Advances the reasoning gate, prefix/suffix cursors, or JSON arguments automaton after sampling.
    mutating func didSample(token: MLXArray) {
        let tokenID = token.item(Int.self)
        if reasoningGate.isActiveReasoning {
            table.ensureSize(tokenID + 1)
            if tokenID >= 0, tokenID < table.tokenStrings.count {
                _ = reasoningGate.consume(table.tokenStrings[tokenID])
            }
            return
        }
        switch phase {
        case .prefix(let index):
            let next = index + 1
            if next < prefixTokens.count {
                phase = .prefix(index: next)
            } else if automaton.isComplete {
                phase = suffixTokens.isEmpty ? .done : .suffix(index: 0)
            } else {
                phase = .arguments
            }

        case .arguments:
            table.ensureSize(tokenID + 1)
            guard tokenID >= 0, tokenID < table.tokenStrings.count else { return }
            let piece = table.tokenStrings[tokenID]
            if let next = automaton.advancing(by: piece) {
                automaton = next
                if automaton.isComplete {
                    phase = suffixTokens.isEmpty ? .done : .suffix(index: 0)
                }
            }

        case .suffix(let index):
            let next = index + 1
            phase = next < suffixTokens.count ? .suffix(index: next) : .done

        case .done:
            break
        }
    }
}

/// `LogitProcessor` that enforces Qwen XML tool calls (`<tool_call>\n<function=NAME>\n<parameter=KEY>\n...\n</parameter>\n</function>\n</tool_call>`)
/// against a named tool's `parameters` JSON Schema: constraining parameter names, required parameters,
/// string `enum`/`const` choices, and JSON-typed non-string values (`integer`, `number`, `boolean`,
/// `null`, `array`, `object`), while leaving preceding `<think>` reasoning unconstrained.
struct QwenXMLToolArgumentsProcessor: LogitProcessor {
    /// How one declared parameter's inner value is constrained inside `<parameter=KEY>...</parameter>`.
    enum ParameterValueSpec {
        case freeString
        case rawEnum([String])
        case jsonValue(JSONSchemaAutomaton)
    }

    private enum Phase {
        case prefix(index: Int)
        case expectTag(buffer: String, seenKeys: Set<String>)
        case rawEnumValue(
            key: String, choices: [String], leadingNewlinePending: Bool, buffer: String, seenKeys: Set<String>)
        case jsonParameterValue(
            key: String, automaton: JSONSchemaAutomaton, leadingNewlinePending: Bool, lastWasNewline: Bool,
            seenKeys: Set<String>)
        case freeStringValue(key: String, tail: String, seenKeys: Set<String>)
        case closeParameter(tokens: [Int], index: Int, seenKeys: Set<String>)
        case closingSuffix(tokens: [Int], index: Int)
        case done
    }

    private let table: VocabularyTokenTable
    private let prefixTokens: [Int]
    private let closeParamWithNewlineTokens: [Int]
    private let closeParamDirectTokens: [Int]
    private let closeToolWithNewlineTokens: [Int]
    private let closeToolDirectTokens: [Int]
    private let propertyOrder: [String]
    private let propertySpecs: [String: ParameterValueSpec]
    private let requiredKeys: Set<String>
    private var reasoningGate: ReasoningGate
    private let reasoningStartTokenIDs: Set<Int>
    private let maskCache = AutomatonTokenMaskCache()
    private var phase: Phase

    /// Extracts Qwen XML parameter specs from `parametersSchema`, returning `nil` when no `properties` are declared.
    static func compileParameters(
        from parametersSchema: OrderedJSON
    ) -> (order: [String], specs: [String: ParameterValueSpec], required: Set<String>)? {
        let resolvedRoot = JSONSchemaAutomaton.resolveNode(parametersSchema, root: parametersSchema)
        guard let rootObj = resolvedRoot.object,
            let rawProps = rootObj["properties"]?.object,
            !rawProps.isEmpty
        else { return nil }

        var order: [String] = []
        var specs: [String: ParameterValueSpec] = [:]
        for (key, rawSpec) in rawProps {
            order.append(key)
            specs[key] = classifyParameter(rawSpec, root: parametersSchema)
        }
        let required = Set(
            (rootObj["required"]?.array?.compactMap(\.string) ?? []).filter { specs[$0] != nil })
        return (order, specs, required)
    }

    /// Classifies one property schema as a raw string, raw string enum/const, or JSON-typed value.
    private static func classifyParameter(_ node: OrderedJSON, root: OrderedJSON) -> ParameterValueSpec {
        let resolved = JSONSchemaAutomaton.resolveNode(node, root: root)
        guard let obj = resolved.object else { return .freeString }
        if let constString = obj["const"]?.string {
            return .rawEnum([constString])
        }
        if let enumArray = obj["enum"]?.array, !enumArray.isEmpty {
            let strings = enumArray.compactMap(\.string)
            if strings.count == enumArray.count {
                return .rawEnum(strings)
            }
            return .jsonValue(.jsonSchema(resolved))
        }
        let typeName = obj["type"]?.string
        if typeName == "string" {
            return .freeString
        }
        if let typeName, ["integer", "number", "boolean", "null", "array", "object"].contains(typeName) {
            return .jsonValue(.jsonSchema(resolved))
        }
        if obj["properties"] != nil || obj["items"] != nil || obj["anyOf"] != nil || obj["oneOf"] != nil {
            return .jsonValue(.jsonSchema(resolved))
        }
        return .freeString
    }

    /// Creates a Qwen XML schema-constrained tool-arguments processor.
    init(
        table: VocabularyTokenTable,
        prefixTokens: [Int],
        closeParamWithNewlineTokens: [Int],
        closeParamDirectTokens: [Int],
        closeToolWithNewlineTokens: [Int],
        closeToolDirectTokens: [Int],
        propertyOrder: [String],
        propertySpecs: [String: ParameterValueSpec],
        requiredKeys: Set<String>,
        delimiters: ReasoningDelimiters?,
        primedInsideReasoning: Bool,
        reasoningStartTokenIDs: Set<Int>
    ) {
        self.table = table
        self.prefixTokens = prefixTokens
        self.closeParamWithNewlineTokens = closeParamWithNewlineTokens
        self.closeParamDirectTokens = closeParamDirectTokens
        self.closeToolWithNewlineTokens = closeToolWithNewlineTokens
        self.closeToolDirectTokens = closeToolDirectTokens
        self.propertyOrder = propertyOrder
        self.propertySpecs = propertySpecs
        self.requiredKeys = requiredKeys
        self.reasoningGate = ReasoningGate(delimiters: delimiters, primedInside: primedInsideReasoning)
        self.reasoningStartTokenIDs = reasoningStartTokenIDs
        self.phase = prefixTokens.isEmpty ? .expectTag(buffer: "", seenKeys: []) : .prefix(index: 0)
    }

    mutating func prompt(_ prompt: MLXArray) {}

    /// Enforces the current Qwen XML phase (prefix, tag choice, typed parameter value, close tags, or EOS).
    func process(logits: MLXArray) -> MLXArray {
        if reasoningGate.isActiveReasoning {
            return logits
        }
        let vocabSize = logits.dim(-1)
        table.ensureSize(vocabSize)
        let originalShape = logits.shape
        let originalType = logits.dtype
        let limit = min(vocabSize, table.tokenStrings.count)
        guard limit > 0 else { return logits }

        switch phase {
        case .prefix(let index):
            guard index < prefixTokens.count else { return logits }
            let target = prefixTokens[index]
            guard target >= 0, target < vocabSize else { return logits }
            return JSONConstrainedLogitProcessor.keepOnly(
                tokenIDs: [target], in: logits, shape: originalShape, dtype: originalType)

        case .expectTag(let buffer, let seenKeys):
            let candidates = tagTargets(seenKeys: seenKeys)
            let validIDs = matchingPrefixTokenIDs(
                buffer: buffer,
                targets: candidates,
                allowLeadingWhitespace: buffer.isEmpty,
                logits: logits,
                limit: limit)
            guard !validIDs.isEmpty else { return logits }
            return JSONConstrainedLogitProcessor.keepOnly(
                tokenIDs: validIDs, in: logits, shape: originalShape, dtype: originalType)

        case .rawEnumValue(_, let choices, let leadingNewlinePending, let buffer, _):
            let validIDs = matchingRawEnumTokenIDs(
                buffer: buffer,
                choices: choices,
                leadingNewlinePending: leadingNewlinePending,
                logits: logits,
                limit: limit)
            guard !validIDs.isEmpty else { return logits }
            return JSONConstrainedLogitProcessor.keepOnly(
                tokenIDs: validIDs, in: logits, shape: originalShape, dtype: originalType)

        case .jsonParameterValue(_, let automaton, _, _, _):
            let validIDs = JSONConstrainedLogitProcessor.resolveValidTokenIDs(
                for: automaton,
                logits: logits,
                table: table,
                maskCache: maskCache,
                allowEOSOnComplete: false,
                reasoningStartTokenIDs: reasoningStartTokenIDs)
            guard !validIDs.isEmpty else { return logits }
            return JSONConstrainedLogitProcessor.keepOnly(
                tokenIDs: validIDs, in: logits, shape: originalShape, dtype: originalType)

        case .freeStringValue:
            // Leave free-string parameter text unconstrained except disallowing EOS and reasoning starts.
            let forbidden = table.eosTokenIDs.union(reasoningStartTokenIDs).filter { $0 >= 0 && $0 < vocabSize }
            guard !forbidden.isEmpty else { return logits }
            var masked = logits.reshaped(-1)
            let indices = MLXArray(forbidden.map(UInt32.init))
            masked[indices] = MLXArray.full([forbidden.count], values: MLXArray(-Float.infinity).asType(originalType))
            return masked.reshaped(originalShape)

        case .closeParameter(let tokens, let index, _), .closingSuffix(let tokens, let index):
            guard index < tokens.count else { return logits }
            let target = tokens[index]
            guard target >= 0, target < vocabSize else { return logits }
            return JSONConstrainedLogitProcessor.keepOnly(
                tokenIDs: [target], in: logits, shape: originalShape, dtype: originalType)

        case .done:
            let allowedEOS = table.eosTokenIDs.filter { $0 >= 0 && $0 < vocabSize }
            if !allowedEOS.isEmpty {
                return JSONConstrainedLogitProcessor.keepOnly(
                    tokenIDs: Array(allowedEOS), in: logits, shape: originalShape, dtype: originalType)
            }
            return logits
        }
    }

    /// Advances the Qwen XML state machine after one token is sampled.
    mutating func didSample(token: MLXArray) {
        let tokenID = token.item(Int.self)
        if reasoningGate.isActiveReasoning {
            table.ensureSize(tokenID + 1)
            if tokenID >= 0, tokenID < table.tokenStrings.count {
                _ = reasoningGate.consume(table.tokenStrings[tokenID])
            }
            return
        }
        table.ensureSize(tokenID + 1)
        let piece = (tokenID >= 0 && tokenID < table.tokenStrings.count) ? table.tokenStrings[tokenID] : ""

        switch phase {
        case .prefix(let index):
            let next = index + 1
            if next < prefixTokens.count {
                phase = .prefix(index: next)
            } else {
                phase = .expectTag(buffer: "", seenKeys: [])
            }

        case .expectTag(let buffer, let seenKeys):
            var combined = buffer + piece
            if buffer.isEmpty {
                combined = String(combined.drop(while: { $0 == " " || $0 == "\n" || $0 == "\r" || $0 == "\t" }))
            }
            if combined.hasPrefix("</function>") {
                let remainder = String(combined.dropFirst("</function>".count))
                if remainder.contains("</tool_call>") {
                    phase = .done
                } else if remainder.hasPrefix("\n") {
                    phase =
                        closeToolDirectTokens.isEmpty ? .done : .closingSuffix(tokens: closeToolDirectTokens, index: 0)
                } else {
                    phase =
                        closeToolWithNewlineTokens.isEmpty
                        ? .done : .closingSuffix(tokens: closeToolWithNewlineTokens, index: 0)
                }
                return
            }
            for key in propertyOrder where !seenKeys.contains(key) {
                let openTag = "<parameter=\(key)>"
                if combined.hasPrefix(openTag) {
                    let afterTag = String(combined.dropFirst(openTag.count))
                    enterParameter(key: key, initialText: afterTag, seenKeys: seenKeys)
                    return
                }
            }
            phase = .expectTag(buffer: combined, seenKeys: seenKeys)

        case .rawEnumValue(let key, let choices, var leadingNewlinePending, var buffer, let seenKeys):
            var incoming = piece
            if leadingNewlinePending {
                if incoming.hasPrefix("\n") {
                    incoming.removeFirst()
                    leadingNewlinePending = false
                } else if !incoming.isEmpty {
                    leadingNewlinePending = false
                }
            }
            // If an exact shorter enum choice is closed by a newline or `</parameter>`, close the parameter.
            if choices.contains(buffer), incoming.hasPrefix("\n") || incoming.hasPrefix("</parameter>") {
                if incoming.contains("</parameter>") {
                    phase = .expectTag(buffer: "", seenKeys: seenKeys.union([key]))
                } else {
                    phase = makeCloseParameterPhase(direct: true, seenKeys: seenKeys.union([key]))
                }
                return
            }
            buffer.append(incoming)
            if choices.contains(buffer) {
                let hasLonger = choices.contains { $0 != buffer && $0.hasPrefix(buffer) }
                if !hasLonger {
                    phase = makeCloseParameterPhase(direct: false, seenKeys: seenKeys.union([key]))
                    return
                }
            }
            phase = .rawEnumValue(
                key: key, choices: choices, leadingNewlinePending: leadingNewlinePending,
                buffer: buffer, seenKeys: seenKeys)

        case .jsonParameterValue(let key, let automaton, let leadingNewlinePending, _, let seenKeys):
            let updatedNewlinePending = leadingNewlinePending && piece.isEmpty
            let lastWasNewline = piece.hasSuffix("\n")
            if let next = automaton.advancing(by: piece) {
                if next.isComplete {
                    phase = makeCloseParameterPhase(direct: lastWasNewline, seenKeys: seenKeys.union([key]))
                } else {
                    phase = .jsonParameterValue(
                        key: key, automaton: next, leadingNewlinePending: updatedNewlinePending,
                        lastWasNewline: lastWasNewline, seenKeys: seenKeys)
                }
            }

        case .freeStringValue(let key, var tail, let seenKeys):
            tail.append(piece)
            if let range = tail.range(of: "</parameter>") {
                let after = String(tail[range.upperBound...])
                let nextSeen = seenKeys.union([key])
                let trimmed = String(after.drop(while: { $0 == " " || $0 == "\n" || $0 == "\r" || $0 == "\t" }))
                if trimmed.hasPrefix("</function>") {
                    let rem = String(trimmed.dropFirst("</function>".count))
                    phase =
                        rem.contains("</tool_call>")
                        ? .done
                        : (rem.hasPrefix("\n")
                            ? (closeToolDirectTokens.isEmpty
                                ? .done : .closingSuffix(tokens: closeToolDirectTokens, index: 0))
                            : (closeToolWithNewlineTokens.isEmpty
                                ? .done : .closingSuffix(tokens: closeToolWithNewlineTokens, index: 0)))
                } else {
                    phase = .expectTag(buffer: trimmed, seenKeys: nextSeen)
                }
                return
            }
            if tail.count > 24 {
                tail = String(tail.suffix(24))
            }
            phase = .freeStringValue(key: key, tail: tail, seenKeys: seenKeys)

        case .closeParameter(let tokens, let index, let seenKeys):
            let next = index + 1
            if next < tokens.count {
                phase = .closeParameter(tokens: tokens, index: next, seenKeys: seenKeys)
            } else {
                phase = .expectTag(buffer: "", seenKeys: seenKeys)
            }

        case .closingSuffix(let tokens, let index):
            let next = index + 1
            phase = next < tokens.count ? .closingSuffix(tokens: tokens, index: next) : .done

        case .done:
            break
        }
    }

    /// Transitions into the parameter-value phase for `key`, consuming any text emitted on the same token as `<parameter=key>`.
    private mutating func enterParameter(key: String, initialText: String, seenKeys: Set<String>) {
        let spec = propertySpecs[key] ?? .freeString
        switch spec {
        case .freeString:
            var tail = initialText
            if let range = tail.range(of: "</parameter>") {
                let after = String(tail[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                phase = .expectTag(buffer: after, seenKeys: seenKeys.union([key]))
            } else {
                if tail.count > 24 { tail = String(tail.suffix(24)) }
                phase = .freeStringValue(key: key, tail: tail, seenKeys: seenKeys)
            }

        case .rawEnum(let choices):
            var rest = initialText
            var leadingNewlinePending = true
            if rest.hasPrefix("\n") {
                rest.removeFirst()
                leadingNewlinePending = false
            } else if !rest.isEmpty {
                leadingNewlinePending = false
            }
            if choices.contains(rest), !choices.contains(where: { $0 != rest && $0.hasPrefix(rest) }) {
                phase = makeCloseParameterPhase(direct: false, seenKeys: seenKeys.union([key]))
            } else {
                phase = .rawEnumValue(
                    key: key, choices: choices, leadingNewlinePending: leadingNewlinePending,
                    buffer: rest, seenKeys: seenKeys)
            }

        case .jsonValue(let initialAutomaton):
            let advanced =
                initialText.isEmpty
                ? initialAutomaton : (initialAutomaton.advancing(by: initialText) ?? initialAutomaton)
            if advanced.isComplete {
                phase = makeCloseParameterPhase(direct: initialText.hasSuffix("\n"), seenKeys: seenKeys.union([key]))
            } else {
                phase = .jsonParameterValue(
                    key: key, automaton: advanced, leadingNewlinePending: initialText.isEmpty,
                    lastWasNewline: initialText.hasSuffix("\n"), seenKeys: seenKeys)
            }
        }
    }

    /// Builds a `.closeParameter` transition using `</parameter>\n` when a trailing newline was already emitted.
    private func makeCloseParameterPhase(direct: Bool, seenKeys: Set<String>) -> Phase {
        let tokens = direct ? closeParamDirectTokens : closeParamWithNewlineTokens
        return tokens.isEmpty
            ? .expectTag(buffer: "", seenKeys: seenKeys) : .closeParameter(tokens: tokens, index: 0, seenKeys: seenKeys)
    }

    /// Legal tag prefixes at `.expectTag`: all unseen declared parameters, plus `</function>` once required keys are satisfied.
    private func tagTargets(seenKeys: Set<String>) -> [String] {
        var targets: [String] = []
        for key in propertyOrder where !seenKeys.contains(key) {
            targets.append("<parameter=\(key)>")
            targets.append("<parameter=\(key)>\n")
        }
        if requiredKeys.isSubset(of: seenKeys) {
            targets.append("</function>")
            targets.append("</function>\n")
            targets.append("</function>\n</tool_call>")
        }
        return targets
    }

    /// Returns token IDs whose text advances `buffer` toward at least one string in `targets`.
    private func matchingPrefixTokenIDs(
        buffer: String,
        targets: [String],
        allowLeadingWhitespace: Bool,
        logits: MLXArray,
        limit: Int
    ) -> [Int] {
        var leadingScalars: Set<UnicodeScalar> = []
        if allowLeadingWhitespace {
            leadingScalars.formUnion(["\n", " "])
        }
        for target in targets where target.hasPrefix(buffer) {
            let suffix = target.dropFirst(buffer.count)
            if let first = suffix.unicodeScalars.first {
                leadingScalars.insert(first)
            }
        }
        let isValid: (Int) -> Bool = { tokenID in
            if table.eosTokenIDs.contains(tokenID) || reasoningStartTokenIDs.contains(tokenID) { return false }
            let piece = table.tokenStrings[tokenID]
            guard !piece.isEmpty else { return false }
            var combined = buffer + piece
            if allowLeadingWhitespace {
                combined = String(combined.drop(while: { $0 == " " || $0 == "\n" || $0 == "\r" || $0 == "\t" }))
                if combined.isEmpty { return piece.count <= 2 }
            }
            return targets.contains { $0.hasPrefix(combined) }
        }
        return filterCandidates(leadingScalars: leadingScalars, logits: logits, limit: limit, isValid: isValid)
    }

    /// Returns token IDs that advance a raw string enum parameter value (tolerating one opening `\n`).
    private func matchingRawEnumTokenIDs(
        buffer: String,
        choices: [String],
        leadingNewlinePending: Bool,
        logits: MLXArray,
        limit: Int
    ) -> [Int] {
        let exactMatch = choices.contains(buffer)
        var leadingScalars: Set<UnicodeScalar> = []
        if leadingNewlinePending {
            leadingScalars.insert("\n")
        }
        if exactMatch {
            leadingScalars.formUnion(["\n", "<"])
        }
        for choice in choices where choice.hasPrefix(buffer) {
            let suffix = choice.dropFirst(buffer.count)
            if let first = suffix.unicodeScalars.first {
                leadingScalars.insert(first)
            }
        }
        let isValid: (Int) -> Bool = { tokenID in
            if table.eosTokenIDs.contains(tokenID) || reasoningStartTokenIDs.contains(tokenID) { return false }
            let piece = table.tokenStrings[tokenID]
            guard !piece.isEmpty else { return false }
            var incoming = piece
            if leadingNewlinePending, incoming.hasPrefix("\n") {
                incoming.removeFirst()
                if incoming.isEmpty { return true }
            }
            if exactMatch, incoming == "\n" || incoming.hasPrefix("</parameter>") {
                return true
            }
            let combined = buffer + incoming
            return choices.contains { $0.hasPrefix(combined) }
        }
        return filterCandidates(leadingScalars: leadingScalars, logits: logits, limit: limit, isValid: isValid)
    }

    /// Checks top-256 logits first, then falls back to `table.candidateTokenIDs(startingWithAnyOf:)`.
    private func filterCandidates(
        leadingScalars: Set<UnicodeScalar>,
        logits: MLXArray,
        limit: Int,
        isValid: (Int) -> Bool
    ) -> [Int] {
        let flat = logits.reshaped(-1).asType(.float32)
        eval(flat)
        let values = flat.asArray(Float.self)
        let topCandidates = JSONConstrainedLogitProcessor.topIndices(values: values, count: min(256, limit))
        var validIDs: [Int] = []
        validIDs.reserveCapacity(32)
        for tokenID in topCandidates where isValid(tokenID) {
            validIDs.append(tokenID)
        }
        if !validIDs.isEmpty { return validIDs }
        let bucket = table.candidateTokenIDs(startingWithAnyOf: leadingScalars, limit: limit)
        for tokenID in bucket where isValid(tokenID) {
            validIDs.append(tokenID)
        }
        return validIDs
    }
}
