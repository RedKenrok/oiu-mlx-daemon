import Foundation
import OIUProtocol

/// Deterministic incremental recognizer for `json_object` and the core JSON Schema subset
/// (`type`, `properties`, `required`, `additionalProperties`, `enum`, `const`, `items`, `anyOf`, `oneOf`, `$ref`/`$defs`).
public struct JSONSchemaAutomaton: Sendable, Hashable {
    /// Compiled JSON Schema node.
    indirect enum SchemaSpec: Sendable, Hashable {
        case anyJSON
        case object(properties: [String: SchemaSpec], required: Set<String>, additionalProperties: Bool)
        case array(items: SchemaSpec)
        case string
        case integer
        case number
        case boolean
        case null
        case literal(String)
        case union([SchemaSpec])
    }

    private enum NumberPhase: Sendable, Hashable {
        case start
        case afterSign
        case zero
        case intDigits
        case dotStart
        case fracDigits
        case expStart
        case expSign
        case expDigits
    }

    private enum ObjectPhase: Sendable, Hashable {
        case expectKeyOrClose
        case readingKey(current: String, escaped: Bool, unicodeRemaining: Int)
        case expectColon(key: String)
        case afterValue
        case expectNextKey
    }

    private enum ArrayPhase: Sendable, Hashable {
        case expectItemOrClose
        case afterItem
    }

    private enum Frame: Sendable, Hashable {
        case value(SchemaSpec)
        case stringBody(escaped: Bool, unicodeRemaining: Int)
        case literal(target: String, offset: Int)
        case number(integerOnly: Bool, phase: NumberPhase)
        case object(
            properties: [String: SchemaSpec],
            required: Set<String>,
            additionalProperties: Bool,
            seenKeys: Set<String>,
            phase: ObjectPhase)
        case array(items: SchemaSpec, phase: ArrayPhase)
    }

    /// Parallel active branches (more than one only when evaluating `anyOf` / `oneOf` / multi-type schemas).
    private struct Branch: Sendable, Hashable {
        var stack: [Frame]
        var consecutiveWhitespace: Int = 0
        var isComplete: Bool { stack.isEmpty }
    }

    private var branches: [Branch]
    private static let maxConsecutiveWhitespace = 4

    /// Builds an automaton accepting any valid RFC 8259 JSON object (`response_format: json_object`).
    public static func jsonObject() -> JSONSchemaAutomaton {
        let root: SchemaSpec = .object(properties: [:], required: [], additionalProperties: true)
        return JSONSchemaAutomaton(branches: [Branch(stack: [.value(root)])])
    }

    /// Compiles a JSON Schema `OrderedJSON` object into an incremental automaton.
    public static func jsonSchema(_ schema: OrderedJSON) -> JSONSchemaAutomaton {
        let compiled = compile(schema, root: schema, depth: 0)
        return JSONSchemaAutomaton(branches: [Branch(stack: [.value(compiled)])])
    }

    /// True when at least one active branch has completed the root JSON value cleanly and closed it.
    public var isComplete: Bool {
        branches.contains(where: \.isComplete)
    }

    /// True when at least one active branch represents a syntactically complete root JSON value
    /// that may legally terminate at EOS (including a top-level number that can either end
    /// immediately or continue with more digits).
    public var canFinish: Bool {
        branches.contains { branch in
            if branch.stack.isEmpty { return true }
            if branch.stack.count == 1, case .number(_, let phase) = branch.stack[0] {
                return phase == .zero || phase == .intDigits || phase == .fracDigits || phase == .expDigits
            }
            return false
        }
    }

    /// Advances the automaton by every character in `text`, returning `nil` if no branch remains valid.
    public func advancing(by text: String) -> JSONSchemaAutomaton? {
        guard !text.isEmpty else { return self }
        var current = branches
        for scalar in text.unicodeScalars {
            var nextBranches: [Branch] = []
            for branch in current {
                nextBranches.append(contentsOf: Self.step(branch, scalar: scalar))
            }
            if nextBranches.isEmpty { return nil }
            // Deduplicate identical branch states to avoid exponential blowup in nested unions.
            if nextBranches.count > 1 {
                var deduped: [Branch] = []
                for branch in nextBranches where !deduped.contains(branch) {
                    deduped.append(branch)
                }
                current = deduped
            } else {
                current = nextBranches
            }
        }
        return JSONSchemaAutomaton(branches: current)
    }

    /// Follows local `#/` `$ref` links up to 16 hops and returns the resolved JSON Schema node.
    static func resolveNode(_ node: OrderedJSON, root: OrderedJSON, depth: Int = 0) -> OrderedJSON {
        guard depth <= 16, let object = node.object, let ref = object["$ref"]?.string,
            let target = ChatRequest.resolveJSONPointer(ref, in: root)
        else { return node }
        return resolveNode(target, root: root, depth: depth + 1)
    }

    /// Returns the finite set of Unicode scalars that can legally begin the next token, or `nil`
    /// when any printable scalar is permitted (such as inside an unconstrained JSON string).
    func allowedFirstScalars() -> Set<UnicodeScalar>? {
        var result: Set<UnicodeScalar> = []
        for branch in branches {
            guard let branchScalars = Self.allowedFirstScalars(for: branch.stack) else {
                return nil
            }
            result.formUnion(branchScalars)
        }
        return result
    }

    private static let whitespaceScalars: Set<UnicodeScalar> = [" ", "\n", "\r", "\t"]
    private static let digitScalars: Set<UnicodeScalar> = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    private static let hexScalars: Set<UnicodeScalar> = [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "a", "b", "c", "d", "e", "f", "A", "B", "C", "D", "E", "F",
    ]
    private static let escapeScalars: Set<UnicodeScalar> = ["\"", "\\", "/", "b", "f", "n", "r", "t", "u"]

    /// Computes legal next scalars for a single branch stack, or `nil` when unrestricted.
    private static func allowedFirstScalars(for stack: [Frame]) -> Set<UnicodeScalar>? {
        guard let top = stack.last else {
            return whitespaceScalars
        }
        switch top {
        case .value(let spec):
            var allowed = whitespaceScalars
            allowed.formUnion(firstScalars(for: spec))
            return allowed

        case .stringBody(let escaped, let unicodeRemaining):
            if unicodeRemaining > 0 { return hexScalars }
            if escaped { return escapeScalars }
            return nil

        case .literal(let target, let offset):
            let scalars = target.unicodeScalars
            guard offset < scalars.count else { return [] }
            let index = scalars.index(scalars.startIndex, offsetBy: offset)
            return [scalars[index]]

        case .number(let integerOnly, let phase):
            var allowed: Set<UnicodeScalar> = []
            let canFinish = (phase == .zero || phase == .intDigits || phase == .fracDigits || phase == .expDigits)
            switch phase {
            case .start:
                allowed.insert("-")
                allowed.formUnion(digitScalars)
            case .afterSign, .dotStart, .expSign:
                allowed.formUnion(digitScalars)
            case .zero:
                if !integerOnly {
                    allowed.formUnion([".", "e", "E"])
                }
            case .intDigits:
                allowed.formUnion(digitScalars)
                if !integerOnly {
                    allowed.formUnion([".", "e", "E"])
                }
            case .fracDigits:
                allowed.formUnion(digitScalars)
                allowed.formUnion(["e", "E"])
            case .expStart:
                allowed.formUnion(["+", "-"])
                allowed.formUnion(digitScalars)
            case .expDigits:
                allowed.formUnion(digitScalars)
            }
            if canFinish {
                guard let parentAllowed = allowedFirstScalars(for: Array(stack.dropLast())) else { return nil }
                allowed.formUnion(parentAllowed)
            }
            return allowed

        case .object(let properties, let required, let additionalProperties, let seenKeys, let phase):
            switch phase {
            case .expectKeyOrClose:
                var allowed = whitespaceScalars
                let hasUnseen = additionalProperties || properties.keys.contains { !seenKeys.contains($0) }
                if hasUnseen { allowed.insert("\"") }
                if required.isSubset(of: seenKeys) { allowed.insert("}") }
                return allowed
            case .expectNextKey:
                var allowed = whitespaceScalars
                allowed.insert("\"")
                return allowed
            case .readingKey(let current, let escaped, let unicodeRemaining):
                if unicodeRemaining > 0 { return hexScalars }
                if escaped { return escapeScalars }
                guard !additionalProperties else { return nil }
                var allowed: Set<UnicodeScalar> = []
                for key in properties.keys where !seenKeys.contains(key) {
                    if key == current {
                        allowed.insert("\"")
                    } else if key.hasPrefix(current) {
                        let suffix = key.dropFirst(current.count)
                        if let nextScalar = suffix.unicodeScalars.first {
                            allowed.insert(nextScalar)
                            if nextScalar == "\"" || nextScalar == "\\" {
                                allowed.insert("\\")
                            }
                        }
                    }
                }
                return allowed
            case .expectColon:
                var allowed = whitespaceScalars
                allowed.insert(":")
                return allowed
            case .afterValue:
                var allowed = whitespaceScalars
                let hasUnseen = additionalProperties || properties.keys.contains { !seenKeys.contains($0) }
                if hasUnseen { allowed.insert(",") }
                if required.isSubset(of: seenKeys) { allowed.insert("}") }
                return allowed
            }

        case .array(let items, let phase):
            switch phase {
            case .expectItemOrClose:
                var allowed = whitespaceScalars
                allowed.insert("]")
                allowed.formUnion(firstScalars(for: items))
                return allowed
            case .afterItem:
                var allowed = whitespaceScalars
                allowed.formUnion([",", "]"])
                return allowed
            }
        }
    }

    /// Returns the set of non-whitespace scalars that can start a JSON value matching `spec`.
    private static func firstScalars(for spec: SchemaSpec) -> Set<UnicodeScalar> {
        switch spec {
        case .anyJSON:
            var all: Set<UnicodeScalar> = ["{", "[", "\"", "-", "t", "f", "n"]
            all.formUnion(digitScalars)
            return all
        case .union(let options):
            var combined: Set<UnicodeScalar> = []
            for option in options { combined.formUnion(firstScalars(for: option)) }
            return combined
        case .object:
            return ["{"]
        case .array:
            return ["["]
        case .string:
            return ["\""]
        case .integer, .number:
            var nums = digitScalars
            nums.insert("-")
            return nums
        case .boolean:
            return ["t", "f"]
        case .null:
            return ["n"]
        case .literal(let target):
            return target.unicodeScalars.first.map { [$0] } ?? []
        }
    }

    /// Compiles one JSON Schema node with local `#/` `$ref` resolution.
    private static func compile(_ node: OrderedJSON, root: OrderedJSON, depth: Int) -> SchemaSpec {
        guard depth <= 16, let object = node.object else { return .anyJSON }
        if let ref = object["$ref"]?.string, let target = ChatRequest.resolveJSONPointer(ref, in: root) {
            return compile(target, root: root, depth: depth + 1)
        }
        if let constValue = object["const"] {
            return .literal(constValue.serialized)
        }
        if let enumValues = object["enum"]?.array, !enumValues.isEmpty {
            let literals = enumValues.map { SchemaSpec.literal($0.serialized) }
            return literals.count == 1 ? literals[0] : .union(literals)
        }
        for unionKey in ["anyOf", "oneOf"] {
            if let variants = object[unionKey]?.array, !variants.isEmpty {
                let compiled = variants.map { compile($0, root: root, depth: depth + 1) }
                return compiled.count == 1 ? compiled[0] : .union(compiled)
            }
        }
        if let typeList = object["type"]?.array, !typeList.isEmpty {
            let variants = typeList.compactMap(\.string).map {
                compileSingleType($0, object: object, root: root, depth: depth)
            }
            if !variants.isEmpty {
                return variants.count == 1 ? variants[0] : .union(variants)
            }
        }
        if let singleType = object["type"]?.string {
            return compileSingleType(singleType, object: object, root: root, depth: depth)
        }
        if object["properties"] != nil {
            return compileSingleType("object", object: object, root: root, depth: depth)
        }
        if object["items"] != nil {
            return compileSingleType("array", object: object, root: root, depth: depth)
        }
        return .anyJSON
    }

    /// Compiles one concrete JSON Schema `type` name alongside its sibling keywords.
    private static func compileSingleType(
        _ typeName: String, object: OrderedObject, root: OrderedJSON, depth: Int
    ) -> SchemaSpec {
        switch typeName {
        case "object":
            var properties: [String: SchemaSpec] = [:]
            if let rawProps = object["properties"]?.object {
                for (key, value) in rawProps {
                    properties[key] = compile(value, root: root, depth: depth + 1)
                }
            }
            let required = Set(object["required"]?.array?.compactMap(\.string) ?? [])
            let additionalProperties: Bool
            if let rawAdd = object["additionalProperties"]?.bool {
                additionalProperties = rawAdd
            } else {
                additionalProperties = true
            }
            return .object(
                properties: properties, required: required, additionalProperties: additionalProperties)
        case "array":
            let itemSpec = object["items"].map { compile($0, root: root, depth: depth + 1) } ?? .anyJSON
            return .array(items: itemSpec)
        case "string":
            return .string
        case "integer":
            return .integer
        case "number":
            return .number
        case "boolean":
            return .boolean
        case "null":
            return .null
        default:
            return .anyJSON
        }
    }

    /// Advances one `Branch` by one Unicode scalar, returning all valid successor branches.
    private static func step(_ branch: Branch, scalar: UnicodeScalar) -> [Branch] {
        var b = branch
        guard let top = b.stack.popLast() else {
            // After root completion, allow at most a trailing newline or space before EOS.
            if isJSONWhitespace(scalar), b.consecutiveWhitespace < 2 {
                b.consecutiveWhitespace += 1
                return [b]
            }
            return []
        }

        switch top {
        case .value(let spec):
            if isJSONWhitespace(scalar) {
                guard b.consecutiveWhitespace < maxConsecutiveWhitespace else { return [] }
                b.consecutiveWhitespace += 1
                b.stack.append(.value(spec))
                return [b]
            }
            b.consecutiveWhitespace = 0
            return startValue(spec, branch: b, scalar: scalar)

        case .stringBody(let escaped, let unicodeRemaining):
            b.consecutiveWhitespace = 0
            if unicodeRemaining > 0 {
                guard isHexDigit(scalar) else { return [] }
                b.stack.append(.stringBody(escaped: false, unicodeRemaining: unicodeRemaining - 1))
                return [b]
            }
            if escaped {
                switch scalar {
                case "\"", "\\", "/", "b", "f", "n", "r", "t":
                    b.stack.append(.stringBody(escaped: false, unicodeRemaining: 0))
                    return [b]
                case "u":
                    b.stack.append(.stringBody(escaped: false, unicodeRemaining: 4))
                    return [b]
                default:
                    return []
                }
            }
            if scalar == "\\" {
                b.stack.append(.stringBody(escaped: true, unicodeRemaining: 0))
                return [b]
            }
            if scalar == "\"" {
                return [b]
            }
            if scalar.value < 0x20 { return [] }
            b.stack.append(.stringBody(escaped: false, unicodeRemaining: 0))
            return [b]

        case .literal(let target, let offset):
            b.consecutiveWhitespace = 0
            let scalars = target.unicodeScalars
            let index = scalars.index(scalars.startIndex, offsetBy: offset)
            guard index < scalars.endIndex, scalars[index] == scalar else { return [] }
            let nextOffset = offset + 1
            if nextOffset < scalars.count {
                b.stack.append(.literal(target: target, offset: nextOffset))
            }
            return [b]

        case .number(let integerOnly, let phase):
            return stepNumber(branch: b, integerOnly: integerOnly, phase: phase, scalar: scalar)

        case .object(let properties, let required, let additionalProperties, let seenKeys, let phase):
            return stepObject(
                branch: b, properties: properties, required: required,
                additionalProperties: additionalProperties, seenKeys: seenKeys, phase: phase, scalar: scalar)

        case .array(let items, let phase):
            return stepArray(branch: b, items: items, phase: phase, scalar: scalar)
        }
    }

    /// Starts matching `spec` with its first non-whitespace character `scalar`.
    private static func startValue(_ spec: SchemaSpec, branch: Branch, scalar: UnicodeScalar) -> [Branch] {
        switch spec {
        case .anyJSON:
            let expanded: SchemaSpec = .union([
                .object(properties: [:], required: [], additionalProperties: true),
                .array(items: .anyJSON),
                .string,
                .number,
                .boolean,
                .null,
            ])
            return startValue(expanded, branch: branch, scalar: scalar)
        case .union(let options):
            return options.flatMap { startValue($0, branch: branch, scalar: scalar) }
        case .object(let properties, let required, let additionalProperties):
            guard scalar == "{" else { return [] }
            var next = branch
            next.stack.append(
                .object(
                    properties: properties, required: required,
                    additionalProperties: additionalProperties, seenKeys: [], phase: .expectKeyOrClose))
            return [next]
        case .array(let items):
            guard scalar == "[" else { return [] }
            var next = branch
            next.stack.append(.array(items: items, phase: .expectItemOrClose))
            return [next]
        case .string:
            guard scalar == "\"" else { return [] }
            var next = branch
            next.stack.append(.stringBody(escaped: false, unicodeRemaining: 0))
            return [next]
        case .integer:
            return stepNumber(branch: branch, integerOnly: true, phase: .start, scalar: scalar)
        case .number:
            return stepNumber(branch: branch, integerOnly: false, phase: .start, scalar: scalar)
        case .boolean:
            var results: [Branch] = []
            for lit in ["true", "false"] {
                results.append(contentsOf: startValue(.literal(lit), branch: branch, scalar: scalar))
            }
            return results
        case .null:
            return startValue(.literal("null"), branch: branch, scalar: scalar)
        case .literal(let target):
            guard let first = target.unicodeScalars.first, first == scalar else { return [] }
            var next = branch
            if target.unicodeScalars.count > 1 {
                next.stack.append(.literal(target: target, offset: 1))
            }
            return [next]
        }
    }

    /// Advances a JSON number frame, re-dispatching delimiter scalars to the parent container when complete.
    private static func stepNumber(
        branch: Branch, integerOnly: Bool, phase: NumberPhase, scalar: UnicodeScalar
    ) -> [Branch] {
        var b = branch
        b.consecutiveWhitespace = 0
        let canFinish = (phase == .zero || phase == .intDigits || phase == .fracDigits || phase == .expDigits)
        switch phase {
        case .start:
            if scalar == "-" {
                b.stack.append(.number(integerOnly: integerOnly, phase: .afterSign))
                return [b]
            } else if scalar == "0" {
                b.stack.append(.number(integerOnly: integerOnly, phase: .zero))
                return [b]
            } else if scalar >= "1" && scalar <= "9" {
                b.stack.append(.number(integerOnly: integerOnly, phase: .intDigits))
                return [b]
            }
            return []
        case .afterSign:
            if scalar == "0" {
                b.stack.append(.number(integerOnly: integerOnly, phase: .zero))
                return [b]
            } else if scalar >= "1" && scalar <= "9" {
                b.stack.append(.number(integerOnly: integerOnly, phase: .intDigits))
                return [b]
            }
            return []
        case .zero:
            if !integerOnly, scalar == "." {
                b.stack.append(.number(integerOnly: false, phase: .dotStart))
                return [b]
            }
            if !integerOnly, scalar == "e" || scalar == "E" {
                b.stack.append(.number(integerOnly: false, phase: .expStart))
                return [b]
            }
        case .intDigits:
            if isDigit(scalar) {
                b.stack.append(.number(integerOnly: integerOnly, phase: .intDigits))
                return [b]
            }
            if !integerOnly, scalar == "." {
                b.stack.append(.number(integerOnly: false, phase: .dotStart))
                return [b]
            }
            if !integerOnly, scalar == "e" || scalar == "E" {
                b.stack.append(.number(integerOnly: false, phase: .expStart))
                return [b]
            }
        case .dotStart:
            guard isDigit(scalar) else { return [] }
            b.stack.append(.number(integerOnly: false, phase: .fracDigits))
            return [b]
        case .fracDigits:
            if isDigit(scalar) {
                b.stack.append(.number(integerOnly: false, phase: .fracDigits))
                return [b]
            }
            if scalar == "e" || scalar == "E" {
                b.stack.append(.number(integerOnly: false, phase: .expStart))
                return [b]
            }
        case .expStart:
            if scalar == "+" || scalar == "-" {
                b.stack.append(.number(integerOnly: false, phase: .expSign))
                return [b]
            }
            if isDigit(scalar) {
                b.stack.append(.number(integerOnly: false, phase: .expDigits))
                return [b]
            }
            return []
        case .expSign:
            guard isDigit(scalar) else { return [] }
            b.stack.append(.number(integerOnly: false, phase: .expDigits))
            return [b]
        case .expDigits:
            if isDigit(scalar) {
                b.stack.append(.number(integerOnly: false, phase: .expDigits))
                return [b]
            }
        }
        // If the number is already syntactically complete, pass the delimiter scalar up to the parent frame.
        if canFinish {
            return step(b, scalar: scalar)
        }
        return []
    }

    /// Advances an object frame, enforcing `properties`, `required`, and `additionalProperties`.
    private static func stepObject(
        branch: Branch,
        properties: [String: SchemaSpec],
        required: Set<String>,
        additionalProperties: Bool,
        seenKeys: Set<String>,
        phase: ObjectPhase,
        scalar: UnicodeScalar
    ) -> [Branch] {
        var b = branch
        switch phase {
        case .expectKeyOrClose:
            if isJSONWhitespace(scalar) {
                guard b.consecutiveWhitespace < maxConsecutiveWhitespace else { return [] }
                b.consecutiveWhitespace += 1
                b.stack.append(
                    .object(
                        properties: properties, required: required,
                        additionalProperties: additionalProperties, seenKeys: seenKeys, phase: phase))
                return [b]
            }
            b.consecutiveWhitespace = 0
            if scalar == "}" {
                return required.isSubset(of: seenKeys) ? [b] : []
            }
            if scalar == "\"" {
                let allowedUnseen = properties.keys.filter { !seenKeys.contains($0) }
                if !additionalProperties && allowedUnseen.isEmpty { return [] }
                b.stack.append(
                    .object(
                        properties: properties, required: required,
                        additionalProperties: additionalProperties, seenKeys: seenKeys,
                        phase: .readingKey(current: "", escaped: false, unicodeRemaining: 0)))
                return [b]
            }
            return []

        case .expectNextKey:
            if isJSONWhitespace(scalar) {
                guard b.consecutiveWhitespace < maxConsecutiveWhitespace else { return [] }
                b.consecutiveWhitespace += 1
                b.stack.append(
                    .object(
                        properties: properties, required: required,
                        additionalProperties: additionalProperties, seenKeys: seenKeys, phase: phase))
                return [b]
            }
            b.consecutiveWhitespace = 0
            if scalar == "\"" {
                let allowedUnseen = properties.keys.filter { !seenKeys.contains($0) }
                if !additionalProperties && allowedUnseen.isEmpty { return [] }
                b.stack.append(
                    .object(
                        properties: properties, required: required,
                        additionalProperties: additionalProperties, seenKeys: seenKeys,
                        phase: .readingKey(current: "", escaped: false, unicodeRemaining: 0)))
                return [b]
            }
            return []

        case .readingKey(var current, let escaped, let unicodeRemaining):
            b.consecutiveWhitespace = 0
            if unicodeRemaining > 0 {
                guard isHexDigit(scalar) else { return [] }
                current.unicodeScalars.append(scalar)
                b.stack.append(
                    .object(
                        properties: properties, required: required,
                        additionalProperties: additionalProperties, seenKeys: seenKeys,
                        phase: .readingKey(current: current, escaped: false, unicodeRemaining: unicodeRemaining - 1)))
                return [b]
            }
            if escaped {
                switch scalar {
                case "\"", "\\", "/", "b", "f", "n", "r", "t":
                    current.unicodeScalars.append(scalar)
                    b.stack.append(
                        .object(
                            properties: properties, required: required,
                            additionalProperties: additionalProperties, seenKeys: seenKeys,
                            phase: .readingKey(current: current, escaped: false, unicodeRemaining: 0)))
                    return [b]
                case "u":
                    current.unicodeScalars.append(scalar)
                    b.stack.append(
                        .object(
                            properties: properties, required: required,
                            additionalProperties: additionalProperties, seenKeys: seenKeys,
                            phase: .readingKey(current: current, escaped: false, unicodeRemaining: 4)))
                    return [b]
                default:
                    return []
                }
            }
            if scalar == "\"" {
                guard !seenKeys.contains(current) else { return [] }
                if !additionalProperties && properties[current] == nil {
                    return []
                }
                b.stack.append(
                    .object(
                        properties: properties, required: required,
                        additionalProperties: additionalProperties, seenKeys: seenKeys,
                        phase: .expectColon(key: current)))
                return [b]
            }
            if scalar == "\\" {
                if !additionalProperties {
                    // Reject escapes if no allowed property key contains one.
                    let allowedUnseen = properties.keys.filter { !seenKeys.contains($0) && $0.hasPrefix(current) }
                    if allowedUnseen.isEmpty { return [] }
                }
                b.stack.append(
                    .object(
                        properties: properties, required: required,
                        additionalProperties: additionalProperties, seenKeys: seenKeys,
                        phase: .readingKey(current: current, escaped: true, unicodeRemaining: 0)))
                return [b]
            }
            if scalar.value < 0x20 { return [] }
            current.unicodeScalars.append(scalar)
            if !additionalProperties {
                let hasMatchingPrefix = properties.keys.contains {
                    !seenKeys.contains($0) && $0.hasPrefix(current)
                }
                if !hasMatchingPrefix { return [] }
            }
            b.stack.append(
                .object(
                    properties: properties, required: required,
                    additionalProperties: additionalProperties, seenKeys: seenKeys,
                    phase: .readingKey(current: current, escaped: false, unicodeRemaining: 0)))
            return [b]

        case .expectColon(let key):
            if isJSONWhitespace(scalar) {
                guard b.consecutiveWhitespace < maxConsecutiveWhitespace else { return [] }
                b.consecutiveWhitespace += 1
                b.stack.append(
                    .object(
                        properties: properties, required: required,
                        additionalProperties: additionalProperties, seenKeys: seenKeys, phase: phase))
                return [b]
            }
            b.consecutiveWhitespace = 0
            guard scalar == ":" else { return [] }
            var updatedSeen = seenKeys
            updatedSeen.insert(key)
            let valueSpec = properties[key] ?? .anyJSON
            b.stack.append(
                .object(
                    properties: properties, required: required,
                    additionalProperties: additionalProperties, seenKeys: updatedSeen, phase: .afterValue))
            b.stack.append(.value(valueSpec))
            return [b]

        case .afterValue:
            if isJSONWhitespace(scalar) {
                guard b.consecutiveWhitespace < maxConsecutiveWhitespace else { return [] }
                b.consecutiveWhitespace += 1
                b.stack.append(
                    .object(
                        properties: properties, required: required,
                        additionalProperties: additionalProperties, seenKeys: seenKeys, phase: phase))
                return [b]
            }
            b.consecutiveWhitespace = 0
            if scalar == "}" {
                return required.isSubset(of: seenKeys) ? [b] : []
            }
            if scalar == "," {
                let allowedUnseen = properties.keys.filter { !seenKeys.contains($0) }
                if !additionalProperties && allowedUnseen.isEmpty { return [] }
                b.stack.append(
                    .object(
                        properties: properties, required: required,
                        additionalProperties: additionalProperties, seenKeys: seenKeys, phase: .expectNextKey))
                return [b]
            }
            return []
        }
    }

    /// Advances an array frame.
    private static func stepArray(
        branch: Branch, items: SchemaSpec, phase: ArrayPhase, scalar: UnicodeScalar
    ) -> [Branch] {
        var b = branch
        switch phase {
        case .expectItemOrClose:
            if isJSONWhitespace(scalar) {
                guard b.consecutiveWhitespace < maxConsecutiveWhitespace else { return [] }
                b.consecutiveWhitespace += 1
                b.stack.append(.array(items: items, phase: phase))
                return [b]
            }
            b.consecutiveWhitespace = 0
            if scalar == "]" { return [b] }
            b.stack.append(.array(items: items, phase: .afterItem))
            return startValue(items, branch: b, scalar: scalar)

        case .afterItem:
            if isJSONWhitespace(scalar) {
                guard b.consecutiveWhitespace < maxConsecutiveWhitespace else { return [] }
                b.consecutiveWhitespace += 1
                b.stack.append(.array(items: items, phase: phase))
                return [b]
            }
            b.consecutiveWhitespace = 0
            if scalar == "]" { return [b] }
            if scalar == "," {
                b.stack.append(.array(items: items, phase: .afterItem))
                b.stack.append(.value(items))
                return [b]
            }
            return []
        }
    }

    private static func isJSONWhitespace(_ scalar: UnicodeScalar) -> Bool {
        scalar == " " || scalar == "\n" || scalar == "\r" || scalar == "\t"
    }

    private static func isDigit(_ scalar: UnicodeScalar) -> Bool {
        scalar >= "0" && scalar <= "9"
    }

    private static func isHexDigit(_ scalar: UnicodeScalar) -> Bool {
        (scalar >= "0" && scalar <= "9")
            || (scalar >= "a" && scalar <= "f")
            || (scalar >= "A" && scalar <= "F")
    }
}
