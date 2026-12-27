import OIUProtocol

/// Relaxed tool schemas for tool-call parsers that refuse incomplete calls.
extension Engine {
    /// Returns `tools` in which `required` no longer names the fields that accept `null`.
    ///
    /// OpenAI's strict mode has no optional fields, so clients list such a field as required and let it be `null`. A parser that refuses a call without the field would turn that call into text, and the client would take the text for the final answer. Only the parser gets this copy: the prompt keeps the client's schema, and the client decides what a missing field means.
    static func toolsAllowingMissingNullableArguments(_ tools: [OrderedJSON]) -> [OrderedJSON] {
        tools.map { tool in
            guard var object = tool.object else { return tool }
            if var function = object["function"]?.object {
                function["parameters"] = function["parameters"].map(relaxed)
                object["function"] = .object(function)
            } else {
                object["parameters"] = object["parameters"].map(relaxed)
            }
            return .object(object)
        }
    }

    /// Drops the nullable fields from the `required` list of one parameters schema.
    private static func relaxed(_ parameters: OrderedJSON) -> OrderedJSON {
        guard var object = parameters.object, let required = object["required"]?.array else { return parameters }
        object["required"] = .array(
            required.filter { name in
                guard let key = name.string, let property = object["properties"]?[key] else { return true }
                return !acceptsNull(property)
            })
        return .object(object)
    }

    /// Whether a property schema accepts `null`, in any of the usual notations.
    private static func acceptsNull(_ schema: OrderedJSON) -> Bool {
        if schema["type"] == .string("null") || schema["nullable"] == .bool(true) { return true }
        if schema["type"]?.array?.contains(.string("null")) == true { return true }
        if schema["enum"]?.array?.contains(.null) == true { return true }
        return ["anyOf", "oneOf"].contains { schema[$0]?.array?.contains(where: acceptsNull) == true }
    }
}
