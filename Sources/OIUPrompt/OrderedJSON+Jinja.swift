import Jinja
import OIUProtocol
import OrderedCollections

extension OrderedJSON {
    /// Converts this JSON value to `Jinja.Value` while preserving object key order for chat templates.
    public var jinjaValue: Jinja.Value {
        switch self {
        case .null: return .null
        case .bool(let value): return .boolean(value)
        case .int(let value): return .int(value)
        case .double(let value): return .double(value)
        case .string(let value): return .string(value)
        case .array(let values): return .array(values.map(\.jinjaValue))
        case .object(let object):
            var result = OrderedDictionary<String, Jinja.Value>()
            for (key, value) in object { result[key] = value.jinjaValue }
            return .object(result)
        }
    }
}
