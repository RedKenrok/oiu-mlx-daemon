import CryptoKit
import Foundation
import Hub
import OIUConfig
import Tokenizers

/// Derives a Hugging Face BPE tokenizer in memory from a checkpoint that ships `tiktoken.model` and `tokenizer_config.json` instead of `tokenizer.json`.
///
/// Checkpoints such as Qwen4-35B-A3B store their vocabulary as base64 byte sequences with ranks and render chats with Python code. oiu never reads or runs `.py` files, so this converter turns the data files into a `PreTrainedTokenizer` with `ignore_merges` enabled and optionally caches the derived JSON in the daemon's cache directory so subsequent starts skip recomputing merges.
public enum TiktokenTokenizer {
    /// Format version mixed into the derived cache key so changes to the merge algorithm invalidate stale cached files.
    private static let cacheVersion = "v1"

    /// GPT-2 byte-to-Unicode lookup table matching `swift-transformers`' `ByteLevel` pre-tokenizer and decoder.
    static let byteEncoderTable: [String] = {
        var directBytes: [UInt8] = []
        directBytes.append(contentsOf: 33...126)
        directBytes.append(contentsOf: 161...172)
        directBytes.append(contentsOf: 174...255)
        let directSet = Set(directBytes)
        var table = [String](repeating: "", count: 256)
        var extraScalar: UInt32 = 256
        for value in 0..<256 {
            let byte = UInt8(value)
            if directSet.contains(byte) {
                table[value] = String(UnicodeScalar(UInt32(byte))!)
            } else {
                table[value] = String(UnicodeScalar(extraScalar)!)
                extraScalar += 1
            }
        }
        return table
    }()

    /// One decoded vocabulary entry from a `tiktoken.model` file.
    struct Entry {
        let bytes: [UInt8]
        let rank: Int
    }

    /// Returns true when `directory` has `tiktoken.model` and no `tokenizer.json`.
    public static func hasTiktokenOnly(in directory: URL) -> Bool {
        let manager = FileManager.default
        let tokenizerJSONPath = directory.appendingPathComponent("tokenizer.json").path
        let tiktokenPath = directory.appendingPathComponent("tiktoken.model").path
        return !manager.fileExists(atPath: tokenizerJSONPath) && manager.fileExists(atPath: tiktokenPath)
    }

    /// Returns true when `directory` has either `tokenizer.json` or both `tiktoken.model` and `tokenizer_config.json`.
    public static func hasSupportedTokenizerFiles(in directory: URL) -> Bool {
        let manager = FileManager.default
        if manager.fileExists(atPath: directory.appendingPathComponent("tokenizer.json").path) {
            return true
        }
        return manager.fileExists(atPath: directory.appendingPathComponent("tiktoken.model").path)
            && manager.fileExists(atPath: directory.appendingPathComponent("tokenizer_config.json").path)
    }

    /// Loads a `Tokenizers.Tokenizer` for `directory`, using `tiktoken.model` only when `tokenizer.json` is absent.
    public static func load(
        from directory: URL, cacheDirectory: URL? = nil, includeAddedTokens: Bool = true
    ) async throws -> any Tokenizers.Tokenizer {
        if hasTiktokenOnly(in: directory) {
            return try deriveTokenizer(
                from: directory, cacheDirectory: cacheDirectory, includeAddedTokens: includeAddedTokens)
        }
        if includeAddedTokens {
            return try await AutoTokenizer.from(modelFolder: directory)
        }
        return try loadJSONTokenizerWithoutAddedTokens(from: directory)
    }

    /// Derives a `PreTrainedTokenizer` directly from `tiktoken.model` and `tokenizer_config.json`.
    public static func deriveTokenizer(
        from directory: URL, cacheDirectory: URL? = nil, includeAddedTokens: Bool = true
    ) throws -> any Tokenizers.Tokenizer {
        let tiktokenURL = directory.appendingPathComponent("tiktoken.model")
        let configURL = directory.appendingPathComponent("tokenizer_config.json")
        guard FileManager.default.fileExists(atPath: tiktokenURL.path) else {
            throw ConfigurationError(message: "missing tiktoken.model in \(directory.path)")
        }
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw ConfigurationError(message: "missing tokenizer_config.json in \(directory.path)")
        }
        let tiktokenData = try Data(contentsOf: tiktokenURL)
        let configData = try Data(contentsOf: configURL)
        guard let rawConfig = try JSONSerialization.jsonObject(with: configData) as? [NSString: Any] else {
            throw ConfigurationError(message: "tokenizer_config.json must be a JSON object")
        }
        guard let pretokenizeRegex = rawConfig["pretokenize_regex"] as? String, !pretokenizeRegex.isEmpty else {
            throw ConfigurationError(
                message:
                    "tokenizer_config.json in \(directory.lastPathComponent) is missing \"pretokenize_regex\", which is required to derive a tokenizer from tiktoken.model"
            )
        }

        let tokenizerData = try loadOrBuildTokenizerData(
            tiktokenData: tiktokenData, configData: configData, rawConfig: rawConfig,
            pretokenizeRegex: pretokenizeRegex, cacheDirectory: cacheDirectory,
            includeAddedTokens: includeAddedTokens)

        var normalizedConfig = rawConfig
        // Custom Python classes such as Qwen4Tokenizer are not registered in swift-transformers, so select its standard BPE loader explicitly.
        normalizedConfig["tokenizer_class"] = "PreTrainedTokenizer"

        return try PreTrainedTokenizer(
            tokenizerConfig: Config(normalizedConfig), tokenizerData: tokenizerData, strict: true)
    }

    /// Loads an existing `tokenizer.json` checkpoint with its `added_tokens` cleared, for `SegmentedEncoder`.
    static func loadJSONTokenizerWithoutAddedTokens(from directory: URL) throws -> any Tokenizers.Tokenizer {
        let tokenizerData = try HubApi.shared.configuration(
            fileURL: directory.appendingPathComponent("tokenizer.json"))
        let tokenizerConfig = try HubApi.shared.configuration(
            fileURL: directory.appendingPathComponent("tokenizer_config.json"))
        guard tokenizerData.dictionary() != nil, tokenizerConfig.dictionary() != nil else {
            throw ConfigurationError(message: "invalid tokenizer.json or tokenizer_config.json")
        }
        return try AutoTokenizer.from(
            tokenizerConfig: tokenizerConfig, tokenizerData: removingAddedTokens(from: tokenizerData))
    }

    /// Reads the minimum special-token ID from `tokenizer_config.json` or falls back to the `tiktoken.model` token count.
    public static func regularTokenCount(in directory: URL) -> Int? {
        if let configData = try? Data(contentsOf: directory.appendingPathComponent("tokenizer_config.json")),
            let configObject = try? JSONSerialization.jsonObject(with: configData) as? [String: Any],
            let decoder = configObject["added_tokens_decoder"] as? [String: Any]
        {
            let identifiers = decoder.keys.compactMap(Int.init)
            if let minimum = identifiers.min() {
                return minimum
            }
        }
        if let tiktokenData = try? Data(contentsOf: directory.appendingPathComponent("tiktoken.model")),
            let entries = try? parseTiktokenModel(tiktokenData), !entries.isEmpty
        {
            return entries.count
        }
        return nil
    }

    /// Encodes a byte sequence into GPT-2 byte-level Unicode characters.
    static func encodeByteLevel(_ bytes: [UInt8]) -> String {
        var result = ""
        result.reserveCapacity(bytes.count * 2)
        for byte in bytes {
            result.append(byteEncoderTable[Int(byte)])
        }
        return result
    }

    /// Parses every non-empty `<base64> <rank>` line in a `tiktoken.model` file.
    static func parseTiktokenModel(_ data: Data) throws -> [Entry] {
        let content = String(decoding: data, as: UTF8.self)
        var entries: [Entry] = []
        entries.reserveCapacity(100_000)
        var lineNumber = 0
        for rawLine in content.split(whereSeparator: \.isNewline) {
            lineNumber += 1
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            let parts = trimmed.split(maxSplits: 1, whereSeparator: \.isWhitespace)
            guard parts.count == 2,
                let decoded = Data(base64Encoded: String(parts[0])),
                let rank = Int(parts[1])
            else {
                throw ConfigurationError(message: "malformed tiktoken.model entry at line \(lineNumber)")
            }
            entries.append(Entry(bytes: Array(decoded), rank: rank))
        }
        guard !entries.isEmpty else {
            throw ConfigurationError(message: "tiktoken.model is empty")
        }
        return entries
    }

    /// Builds the Hugging Face BPE vocabulary and merge list matching `transformers`' `TikTokenConverter`.
    ///
    /// Every multi-byte token contributes every 2-way split into two vocabulary tokens, ordered by the merged token's rank and then by `(leftRank, rightRank)`. Combined with `ignore_merges: true`, this matches tiktoken's rank-driven merge priority.
    static func buildVocabularyAndMerges(from entries: [Entry]) -> (
        vocabulary: [BinaryDistinctString: Config], merges: [Config]
    ) {
        let sortedEntries = entries.sorted { $0.rank < $1.rank }
        var rankByBytes: [[UInt8]: Int] = [:]
        rankByBytes.reserveCapacity(sortedEntries.count)
        var tokenStringByRank: [Int: String] = [:]
        tokenStringByRank.reserveCapacity(sortedEntries.count)
        var vocabulary: [BinaryDistinctString: Config] = [:]
        vocabulary.reserveCapacity(sortedEntries.count)

        for entry in sortedEntries {
            let encoded = encodeByteLevel(entry.bytes)
            rankByBytes[entry.bytes] = entry.rank
            tokenStringByRank[entry.rank] = encoded
            vocabulary[BinaryDistinctString(encoded)] = Config(entry.rank)
        }

        var merges: [Config] = []
        merges.reserveCapacity(sortedEntries.count * 2)
        var localSplits: [(leftRank: Int, rightRank: Int)] = []
        var prefixBuffer: [UInt8] = []
        var suffixBuffer: [UInt8] = []

        for entry in sortedEntries {
            let length = entry.bytes.count
            guard length > 1 else { continue }
            localSplits.removeAll(keepingCapacity: true)
            for splitIndex in 1..<length {
                prefixBuffer.removeAll(keepingCapacity: true)
                prefixBuffer.append(contentsOf: entry.bytes[0..<splitIndex])
                guard let leftRank = rankByBytes[prefixBuffer] else { continue }
                suffixBuffer.removeAll(keepingCapacity: true)
                suffixBuffer.append(contentsOf: entry.bytes[splitIndex..<length])
                guard let rightRank = rankByBytes[suffixBuffer] else { continue }
                localSplits.append((leftRank: leftRank, rightRank: rightRank))
            }
            if localSplits.count > 1 {
                localSplits.sort { left, right in
                    if left.leftRank != right.leftRank { return left.leftRank < right.leftRank }
                    return left.rightRank < right.rightRank
                }
            }
            for split in localSplits {
                guard let leftToken = tokenStringByRank[split.leftRank],
                    let rightToken = tokenStringByRank[split.rightRank]
                else { continue }
                merges.append(Config("\(leftToken) \(rightToken)"))
            }
        }
        return (vocabulary, merges)
    }

    /// Converts `added_tokens_decoder` from `tokenizer_config.json` into the `added_tokens` array of `tokenizer.json`.
    static func buildAddedTokens(from rawConfig: [NSString: Any]) -> [Config] {
        guard let decoder = rawConfig["added_tokens_decoder"] as? [NSString: Any] else { return [] }
        var entries: [(id: Int, object: [NSString: Any])] = []
        for (rawKey, rawValue) in decoder {
            guard let identifier = Int(rawKey as String),
                let object = rawValue as? [NSString: Any],
                object["content"] is String
            else { continue }
            entries.append((identifier, object))
        }
        entries.sort { $0.id < $1.id }
        return entries.map { entry in
            let content = entry.object["content"] as? String ?? ""
            let singleWord = (entry.object["single_word"] as? Bool) ?? false
            let leftStrip = (entry.object["lstrip"] as? Bool) ?? false
            let rightStrip = (entry.object["rstrip"] as? Bool) ?? false
            let normalized = (entry.object["normalized"] as? Bool) ?? false
            let special = (entry.object["special"] as? Bool) ?? false
            return Config([
                BinaryDistinctString("id"): Config(entry.id),
                BinaryDistinctString("content"): Config(content),
                BinaryDistinctString("single_word"): Config(singleWord),
                BinaryDistinctString("lstrip"): Config(leftStrip),
                BinaryDistinctString("rstrip"): Config(rightStrip),
                BinaryDistinctString("normalized"): Config(normalized),
                BinaryDistinctString("special"): Config(special),
            ])
        }
    }

    /// Returns the derived `tokenizerData` `Config`, reading or populating the optional disk cache when enabled.
    private static func loadOrBuildTokenizerData(
        tiktokenData: Data, configData: Data, rawConfig: [NSString: Any], pretokenizeRegex: String,
        cacheDirectory: URL?, includeAddedTokens: Bool
    ) throws -> Config {
        let cacheFile = cacheDirectory.map {
            cacheFileURL(in: $0, tiktokenData: tiktokenData, configData: configData)
        }
        // `JSONDecoder` takes about ten times as long, because `Config` tries four other types before each string.
        if let cacheFile, var cachedConfig = try? HubApi.shared.configuration(fileURL: cacheFile),
            cachedConfig.dictionary() != nil
        {
            if !includeAddedTokens {
                cachedConfig = removingAddedTokens(from: cachedConfig)
            }
            return cachedConfig
        }

        let entries = try parseTiktokenModel(tiktokenData)
        let (vocabulary, merges) = buildVocabularyAndMerges(from: entries)
        let addedTokens = buildAddedTokens(from: rawConfig)
        let fullConfig = assembleTokenizerData(
            vocabulary: vocabulary, merges: merges, addedTokens: addedTokens, pretokenizeRegex: pretokenizeRegex)

        if let cacheFile {
            writeCacheFile(fullConfig, to: cacheFile)
        }
        return includeAddedTokens ? fullConfig : removingAddedTokens(from: fullConfig)
    }

    /// Assembles the full `tokenizer.json` structure as a `Hub.Config`.
    private static func assembleTokenizerData(
        vocabulary: [BinaryDistinctString: Config], merges: [Config], addedTokens: [Config],
        pretokenizeRegex: String
    ) -> Config {
        let byteLevel = Config([
            BinaryDistinctString("type"): Config("ByteLevel"),
            BinaryDistinctString("add_prefix_space"): Config(false),
            BinaryDistinctString("trim_offsets"): Config(false),
            BinaryDistinctString("use_regex"): Config(false),
        ])
        let splitPreTokenizer = Config([
            BinaryDistinctString("type"): Config("Split"),
            BinaryDistinctString("pattern"): Config([
                BinaryDistinctString("Regex"): Config(pretokenizeRegex)
            ]),
            BinaryDistinctString("behavior"): Config("Isolated"),
            BinaryDistinctString("invert"): Config(false),
        ])
        let preTokenizer = Config([
            BinaryDistinctString("type"): Config("Sequence"),
            BinaryDistinctString("pretokenizers"): Config([splitPreTokenizer, byteLevel]),
        ])
        let model = Config([
            BinaryDistinctString("type"): Config("BPE"),
            BinaryDistinctString("continuing_subword_prefix"): Config(""),
            BinaryDistinctString("end_of_word_suffix"): Config(""),
            BinaryDistinctString("fuse_unk"): Config(false),
            BinaryDistinctString("byte_fallback"): Config(false),
            BinaryDistinctString("ignore_merges"): Config(true),
            BinaryDistinctString("vocab"): Config(vocabulary),
            BinaryDistinctString("merges"): Config(merges),
        ])
        return Config([
            BinaryDistinctString("version"): Config("1.0"),
            BinaryDistinctString("added_tokens"): Config(addedTokens),
            BinaryDistinctString("pre_tokenizer"): preTokenizer,
            BinaryDistinctString("post_processor"): byteLevel,
            BinaryDistinctString("decoder"): byteLevel,
            BinaryDistinctString("model"): model,
        ])
    }

    /// Returns a copy of `tokenizerData` with `added_tokens` cleared so special-token strings encode as ordinary text.
    private static func removingAddedTokens(from tokenizerData: Config) -> Config {
        guard var dictionary = tokenizerData.dictionary() else { return tokenizerData }
        dictionary[BinaryDistinctString("added_tokens")] = Config([Config]())
        return Config(dictionary)
    }

    /// Computes a deterministic cache path from the SHA-256 digest of `tiktoken.model`, `tokenizer_config.json`, and the converter version.
    static func cacheFileURL(in cacheDirectory: URL, tiktokenData: Data, configData: Data) -> URL {
        var hasher = SHA256()
        hasher.update(data: Data(cacheVersion.utf8))
        hasher.update(data: tiktokenData)
        hasher.update(data: configData)
        let digest = hasher.finalize().prefix(16).map { String(format: "%02x", $0) }.joined()
        return cacheDirectory.appendingPathComponent("tokenizers", isDirectory: true)
            .appendingPathComponent("\(digest).json")
    }

    /// Best-effort atomic write of the derived tokenizer JSON to the cache directory with mode 0600.
    private static func writeCacheFile(_ tokenizerData: Config, to fileURL: URL) {
        do {
            let encoded = try JSONEncoder().encode(tokenizerData)
            try PrivateFile.write(encoded, to: fileURL.path)
        } catch {
            // Caching is purely a startup-time optimization; failing to write never blocks loading.
        }
    }
}
