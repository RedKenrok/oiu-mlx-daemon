import Foundation

/// One input item inside a `POST /v1/embeddings` request (either UTF-8 text or pre-tokenized IDs).
public enum EmbeddingInput: Equatable, Sendable {
    case text(String)
    case tokens([Int])
}

/// Parsed and validated request body for OpenAI-compatible `POST /v1/embeddings`.
public struct EmbeddingsRequest: Equatable, Sendable {
    /// Output encoding format supported by `/v1/embeddings`.
    public enum EncodingFormat: String, Equatable, Sendable {
        case float
        case base64
    }

    public let model: String
    public let inputs: [EmbeddingInput]
    public let encodingFormat: EncodingFormat
    public let dimensions: Int?

    /// Creates a validated embeddings request.
    public init(
        model: String, inputs: [EmbeddingInput], encodingFormat: EncodingFormat = .float, dimensions: Int? = nil
    ) {
        self.model = model
        self.inputs = inputs
        self.encodingFormat = encodingFormat
        self.dimensions = dimensions
    }

    /// Parses and validates a JSON request body for `POST /v1/embeddings`.
    public static func parse(_ body: Data) throws -> EmbeddingsRequest {
        let json: OrderedJSON
        do {
            json = try OrderedJSON.parse(body)
        } catch {
            throw APIError.invalidRequest("The request body is not valid JSON: \(error)")
        }
        return try parse(json)
    }

    /// Parses and validates an `OrderedJSON` object for `POST /v1/embeddings`.
    public static func parse(_ json: OrderedJSON) throws -> EmbeddingsRequest {
        guard let object = json.object else {
            throw APIError.invalidRequest("The request body must be a JSON object.")
        }
        let knownFields: Set<String> = ["model", "input", "encoding_format", "dimensions", "user"]
        for (key, _) in object where !knownFields.contains(key) {
            throw APIError.invalidRequest("Unsupported field \"\(key)\" in embeddings request.")
        }
        guard let model = object["model"]?.string, !model.isEmpty else {
            throw APIError.invalidRequest("Missing \"model\".")
        }
        guard let rawInput = object["input"], rawInput != .null else {
            throw APIError.invalidRequest("Missing \"input\".")
        }
        let inputs = try parseInputs(rawInput)

        let encodingFormat: EncodingFormat
        if let rawFormat = object["encoding_format"], rawFormat != .null {
            guard let formatString = rawFormat.string, let parsed = EncodingFormat(rawValue: formatString) else {
                throw APIError.invalidRequest("\"encoding_format\" must be \"float\" or \"base64\".")
            }
            encodingFormat = parsed
        } else {
            encodingFormat = .float
        }

        let dimensions: Int?
        if let rawDimensions = object["dimensions"], rawDimensions != .null {
            guard let count = rawDimensions.int, count >= 1 else {
                throw APIError.invalidRequest("\"dimensions\" must be an integer of at least 1.")
            }
            dimensions = count
        } else {
            dimensions = nil
        }

        return EmbeddingsRequest(
            model: model, inputs: inputs, encodingFormat: encodingFormat, dimensions: dimensions)
    }

    /// Parses OpenAI `input`: a single string, an array of strings, a token array, or an array of token arrays.
    private static func parseInputs(_ rawInput: OrderedJSON) throws -> [EmbeddingInput] {
        if let text = rawInput.string {
            guard !text.isEmpty else {
                throw APIError.invalidRequest("\"input\" must not be empty.")
            }
            return [.text(text)]
        }
        guard let array = rawInput.array, !array.isEmpty else {
            throw APIError.invalidRequest("\"input\" must be a non-empty string or array.")
        }
        if array.allSatisfy({ $0.string != nil }) {
            let texts = array.compactMap(\.string)
            guard texts.allSatisfy({ !$0.isEmpty }) else {
                throw APIError.invalidRequest("\"input\" entries must not be empty.")
            }
            return texts.map { .text($0) }
        }
        if array.allSatisfy({ $0.int != nil }) {
            let tokenIDs = array.compactMap(\.int)
            guard tokenIDs.allSatisfy({ $0 >= 0 }) else {
                throw APIError.invalidRequest("\"input\" token IDs must be non-negative integers.")
            }
            return [.tokens(tokenIDs)]
        }
        if array.allSatisfy({ $0.array != nil }) {
            var batches: [EmbeddingInput] = []
            batches.reserveCapacity(array.count)
            for item in array {
                guard let inner = item.array, !inner.isEmpty, inner.allSatisfy({ ($0.int ?? -1) >= 0 }) else {
                    throw APIError.invalidRequest("\"input\" token arrays must be non-empty non-negative integers.")
                }
                batches.append(.tokens(inner.compactMap(\.int)))
            }
            return batches
        }
        throw APIError.invalidRequest(
            "\"input\" must be a string, an array of strings, a token ID array, or an array of token ID arrays.")
    }
}

/// Formats OpenAI-compatible JSON responses for `POST /v1/embeddings`.
public enum EmbeddingsResponse {
    /// Encodes embedding vectors into an OpenAI `list` response with float arrays or base64 little-endian float32 strings.
    public static func format(
        model: String,
        vectors: [[Float]],
        encodingFormat: EmbeddingsRequest.EncodingFormat,
        promptTokens: Int
    ) -> OrderedJSON {
        let items: [OrderedJSON] = vectors.enumerated().map { index, vector in
            let embeddingValue: OrderedJSON
            switch encodingFormat {
            case .float:
                embeddingValue = .array(vector.map { .double(Double($0)) })
            case .base64:
                embeddingValue = .string(encodeBase64Float32(vector))
            }
            return .object([
                "object": "embedding",
                "index": .int(index),
                "embedding": embeddingValue,
            ])
        }
        return .object([
            "object": "list",
            "data": .array(items),
            "model": .string(model),
            "usage": .object([
                "prompt_tokens": .int(promptTokens),
                "total_tokens": .int(promptTokens),
            ]),
        ])
    }

    /// Encodes a `[Float]` vector as little-endian IEEE 754 float32 bytes in base64 (matching OpenAI's `base64` format).
    public static func encodeBase64Float32(_ values: [Float]) -> String {
        var data = Data(capacity: values.count * MemoryLayout<UInt32>.size)
        for value in values {
            var bits = value.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
        }
        return data.base64EncodedString()
    }
}
