import CryptoKit
import Darwin
import Foundation

/// Well-known launchd socket names shared between `LaunchAgent` and `LaunchdSockets`.
public enum LaunchdSocketNames {
    public static let unixName = "unix"
    public static let httpsName = "https"
    public static let httpName = "http"
}

/// An exclusive lock on the cache directory, held for the life of the process.
///
/// Two daemons that share a cache directory would overwrite each other's cache
/// files. This happens most easily when a daemon is started by hand while
/// launchd runs another one, so the second daemon refuses to start instead.
public final class CacheLock: Sendable {
    let descriptor: Int32

    /// Creates the directory when needed, makes it private (mode 0700) and takes the lock, or throws
    /// when another process holds it. The kernel releases the lock when the
    /// process ends, even after a crash, so a stale lock file never blocks a start.
    public init(directory: String) throws {
        try FileManager.default.createDirectory(
            atPath: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        // Another program, or macOS itself, can have made the folder first. Some drives keep no modes, and that must not stop a start.
        try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory)
        let path = (directory as NSString).appendingPathComponent("lock")
        // The descriptor stays local until the lock is held. Swift runs `deinit` when an
        // initializer throws after every stored property is set, so assigning it first would close
        // it twice. The second close can hit a descriptor that another thread has opened since.
        let opened = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard opened >= 0 else {
            throw ConfigurationError(message: "cannot open \(path): \(String(cString: strerror(errno)))")
        }
        guard flock(opened, LOCK_EX | LOCK_NB) == 0 else {
            close(opened)
            throw ConfigurationError(message: "another oiu daemon uses the cache directory \(directory)")
        }
        descriptor = opened
    }

    /// Unlocks before closing. A child process that is just starting can still hold a copy of the
    /// descriptor, and closing only this copy would then keep the lock until the child drops its own.
    deinit {
        flock(descriptor, LOCK_UN)
        close(descriptor)
    }
}

/// Pure-Foundation helpers for disk cache format versioning, directory sizing, and semantic checkpoint fingerprinting.
public enum CacheDirectorySupport {
    /// Format version 2: fixed blocks + SQLite WAL index (`prompts/index.sqlite`).
    public static let diskCacheFormat = 2
    /// Size of each content sample hashed from safetensors weight files.
    public static let weightSampleBytes = 64 * 1024
    /// Size of the sample from the middle of each tensor.
    static let tensorSampleBytes = 4 * 1024
    /// Maximum safetensors header size hashed into the model fingerprint.
    public static let maxHeaderBytes = 16 * 1024 * 1024

    /// Semantic model files that change the meaning of cached activations (unrelated files such as
    /// `README.md` or `LICENSE` are intentionally excluded).
    static let semanticModelFiles: Set<String> = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "tiktoken.model",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
        "chat_template.json",
        "preprocessor_config.json",
        "processor_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
    ]

    /// Counts regular file bytes under `folder` (used for `oiu cache list` and legacy folder sizing).
    public static func directorySize(of folder: URL) -> Int {
        let keys: Set<URLResourceKey> = [.fileSizeKey, .isRegularFileKey]
        let files = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: Array(keys))
        var total = 0
        while let url = files?.nextObject() as? URL {
            if let values = try? url.resourceValues(forKeys: keys), values.isRegularFile == true {
                total += values.fileSize ?? 0
            }
        }
        return total
    }

    /// Computes the semantic checkpoint fingerprint used for disk cache isolation and calibration freshness.
    public static func checkpointFingerprint(
        modelDirectory: URL, drafterDirectory: URL? = nil, drafterAuxiliaryFile: String? = nil,
        usesEmbeddedHead: Bool = false, chatTemplateFile: URL? = nil, kvBits: Int? = nil,
        int8Prefill: Set<Int8PrefillPath> = [],
        modelCode: [String: String]? = nil
    ) throws -> String {
        var hasher = SHA256()
        // A cache built from 8-bit activations holds other numbers than one built from 16-bit ones,
        // so the two never share a cache. Without the setting the text stays as before, so existing
        // caches stay valid.
        let modelCode = modelCode ?? BuildInfo.modelCode
        // A separate draft head can belong to another family, whose code then counts as well.
        let code = ([modelDirectory] + (drafterDirectory.map { [$0] } ?? []))
            .map { codeKey(for: ModelFamilyRegistry.detect(in: $0).identifier, in: modelCode) }
            .joined(separator: "+")
        let int8 =
            int8Prefill.isEmpty ? "" : " int8=\(int8Prefill.map(\.rawValue).sorted().joined(separator: "+"))"
        hasher.update(
            data: Data(
                "oiu prompt cache \(diskCacheFormat) code=\(code) kv=\(kvBits ?? 16)\(int8)\n".utf8)
        )
        try hashSemanticDirectoryFiles(modelDirectory, into: &hasher)
        // The files above are only those at the top of the checkpoint, so a template in a folder below counts separately, when it is the one in use. It gets the same label as a configured file, because the same text gives the same prompts.
        var templateFile = chatTemplateFile
        if templateFile == nil, let found = try? ChatTemplateLookup.find(in: modelDirectory, configuredPath: nil),
            found.source == .compatibilityFile
        {
            templateFile = found.file
        }
        if let templateFile {
            let resolved = templateFile.resolvingSymlinksInPath()
            if let data = try? Data(contentsOf: resolved) {
                hasher.update(data: Data("chat-template-override\n".utf8))
                hasher.update(data: data)
            }
        }
        // A prompt that was saved without the state of the head cannot be continued with the head.
        if usesEmbeddedHead { hasher.update(data: Data("embedded-head\n".utf8)) }
        if let drafterAuxiliaryFile {
            let fileURL = modelDirectory.appendingPathComponent(drafterAuxiliaryFile).resolvingSymlinksInPath()
            let attributes = try FileManager.default.attributesOfItem(atPath: fileURL.path)
            if attributes[.type] as? FileAttributeType == .typeRegular {
                let size = attributes[.size] as? Int ?? 0
                hasher.update(data: Data("drafter-auxiliary \(drafterAuxiliaryFile) \(size)\n".utf8))
                try hashWeightSamples(url: fileURL, size: size, into: &hasher)
            }
        }
        if let drafterDirectory {
            hasher.update(data: Data("drafter-directory\n".utf8))
            try hashSemanticDirectoryFiles(drafterDirectory, into: &hasher)
        }
        return hasher.finalize().prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    /// The checksum of the vendor code that a model of `family` can use. A family without its own checksum gets the one of the whole code, so any change counts for it.
    static func codeKey(for family: String, in modelCode: [String: String]) -> String {
        modelCode[family] ?? modelCode["all"] ?? "unknown"
    }

    /// Hashes only semantic checkpoint files (weights by size/header/samples without mtimes, plus
    /// config/tokenizer/template/vision files in full). Ignores README and other non-model files.
    private static func hashSemanticDirectoryFiles(_ directory: URL, into hasher: inout SHA256) throws {
        let manager = FileManager.default
        for name in try manager.contentsOfDirectory(atPath: directory.path).sorted() {
            let url = directory.appendingPathComponent(name).resolvingSymlinksInPath()
            let attributes = try manager.attributesOfItem(atPath: url.path)
            guard attributes[.type] as? FileAttributeType == .typeRegular else { continue }
            if name.hasSuffix(".safetensors") {
                let size = attributes[.size] as? Int ?? 0
                hasher.update(data: Data("\(name) \(size)\n".utf8))
                try hashWeightSamples(url: url, size: size, into: &hasher)
            } else if semanticModelFiles.contains(name), (attributes[.size] as? Int ?? 0) < 64 * 1024 * 1024 {
                hasher.update(data: Data("\(name)\n".utf8))
                hasher.update(data: try Data(contentsOf: url))
            }
        }
    }

    /// Hashes the safetensors header, up to three 64 KB samples (start, middle, end) and a small sample of each tensor of a weight file. Two versions of a model can differ in a few tensors only, and the samples of the file alone would miss those.
    private static func hashWeightSamples(url: URL, size: Int, into hasher: inout SHA256) throws {
        guard size > 0 else { return }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var tensorSamples: [(offset: UInt64, size: Int)] = []
        if let lengthData = try handle.read(upToCount: 8), lengthData.count == 8 {
            hasher.update(data: lengthData)
            let headerLength = lengthData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
            let boundedHeader = Int(min(headerLength, UInt64(maxHeaderBytes)))
            if boundedHeader > 0, let headerData = try handle.read(upToCount: boundedHeader) {
                hasher.update(data: headerData)
                tensorSamples = Self.tensorSamples(header: headerData, fileSize: size)
            }
        }
        let sampleSize = min(weightSampleBytes, size)
        let offsets: [UInt64] =
            if size <= weightSampleBytes {
                [0]
            } else {
                [0, UInt64((size - sampleSize) / 2), UInt64(size - sampleSize)]
            }
        for (offset, count) in offsets.map({ ($0, sampleSize) }) + tensorSamples {
            try handle.seek(toOffset: offset)
            if let sample = try handle.read(upToCount: count) {
                hasher.update(data: sample)
            }
        }
    }

    /// The places of a sample from the middle of each tensor that `header` describes, in the order of the file. A damaged header can hold any numbers, so a tensor outside the file has no sample.
    private static func tensorSamples(header: Data, fileSize: Int) -> [(offset: UInt64, size: Int)] {
        let tensors = (try? JSONSerialization.jsonObject(with: header)) as? [String: Any] ?? [:]
        let dataStart = 8 + header.count
        return tensors.values.compactMap { tensor -> (offset: UInt64, size: Int)? in
            guard let range = (tensor as? [String: Any])?["data_offsets"] as? [Int], range.count == 2,
                range[0] >= 0, range[1] > range[0], range[1] <= fileSize - dataStart
            else { return nil }
            let size = min(tensorSampleBytes, range[1] - range[0])
            return (UInt64(dataStart + range[0] + (range[1] - range[0] - size) / 2), size)
        }
        .sorted { ($0.offset, $0.size) < ($1.offset, $1.size) }
    }
}

/// Offline calibration record persistence and staleness checks shared between `OIUCommands` and `OIUEngine`
/// without importing MLX or Metal.
public enum CalibrationMetadata {
    /// Share of the measured GPU limit saved as `context_window`.
    public static let share = 0.95

    /// CLI help line for `oiu calibrate`.
    public static let usage =
        "oiu calibrate [MODEL] [--config FILE] [--dry-run] [--thorough]  Find how many tokens fit in GPU memory and save \(Int((share * 100).rounded()))% as the model's context_window."

    /// What a calibration measured, kept in `calibration.json` inside the cache directory.
    public struct Record: Codable, Equatable, Sendable {
        public var contextWindow: Int
        public var largestPrompt: Int
        public var workingSetBytes: Int
        public var date = Date()
        public var fingerprint: String? = nil
        public var mtp: Bool? = nil
        public var mtpDrafts: Int? = nil
        public var prefillStepSize: Int? = nil
        public var wireMemory: Bool? = nil
        public var kvBits: Int? = nil
        public var expertMemory: ExpertMemory? = nil
        public var mtpExpertStreaming: Bool? = nil

        /// Creates a calibration record.
        public init(
            contextWindow: Int, largestPrompt: Int, workingSetBytes: Int, date: Date = Date(),
            fingerprint: String? = nil, mtp: Bool? = nil, mtpDrafts: Int? = nil,
            prefillStepSize: Int? = nil, wireMemory: Bool? = nil, kvBits: Int? = nil,
            expertMemory: ExpertMemory? = nil, mtpExpertStreaming: Bool? = nil
        ) {
            self.contextWindow = contextWindow
            self.largestPrompt = largestPrompt
            self.workingSetBytes = workingSetBytes
            self.date = date
            self.fingerprint = fingerprint
            self.mtp = mtp
            self.mtpDrafts = mtpDrafts
            self.prefillStepSize = prefillStepSize
            self.wireMemory = wireMemory
            self.kvBits = kvBits
            self.expertMemory = expertMemory
            self.mtpExpertStreaming = mtpExpertStreaming
        }

        /// The file with the records of all models, keyed by the full name of the model.
        public static func file(cacheDirectory: String) -> URL {
            URL(fileURLWithPath: Configuration.expand(cacheDirectory)).appendingPathComponent("calibration.json")
        }

        /// Adds or replaces this model's record with mode 0600.
        public func save(name: String, cacheDirectory: String) throws {
            let file = Record.file(cacheDirectory: cacheDirectory)
            var records = Record.load(cacheDirectory: cacheDirectory)
            records[name] = self
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            encoder.dateEncodingStrategy = .iso8601
            try PrivateFile.write(try encoder.encode(records), to: file.path)
        }

        /// The records of all models, or none when the file is missing or unreadable. A record that cannot be read is left out, so its model counts as not calibrated and the others keep theirs.
        public static func load(cacheDirectory: String) -> [String: Record] {
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            guard let data = try? Data(contentsOf: file(cacheDirectory: cacheDirectory)) else { return [:] }
            let records = (try? decoder.decode([String: ReadableRecord].self, from: data)) ?? [:]
            return records.compactMapValues(\.record)
        }

        /// One record of the file, or nil when it holds something else.
        private struct ReadableRecord: Decodable {
            let record: Record?

            /// Reads the record without failing, because a failure would lose the records of all models.
            init(from decoder: any Decoder) throws {
                record = try? Record(from: decoder)
            }
        }

        /// Whether `model` has a head, and some experts stay on the SSD. With `all`, that happens only when the weights are larger than the GPU working set.
        private func headCanStream(for model: Configuration) -> Bool {
            let directory = URL(fileURLWithPath: model.model)
            switch ModelCatalog.resolveDrafterSource(
                for: directory, configuredDraftModel: model.draftModel, mtpEnabled: model.mtp)
            {
            case .none, .disabled: return false
            case .configured, .auxiliaryFile, .embedded: break
            }
            return model.expertMemory != .all
                || model.weightBytesInMemory(family: ModelFamilyRegistry.detect(in: directory)) > workingSetBytes
        }

        /// Returns human-readable reasons why this calibration record no longer applies to `model`.
        public func mismatches(
            for model: Configuration, workingSetBytes currentWorkingSet: Int?, currentFingerprint: String?
        ) -> [String] {
            var reasons: [String] = []
            if let currentWorkingSet, currentWorkingSet != workingSetBytes {
                reasons.append(
                    String(
                        format: "GPU working set is %.1f GB (calibrated at %.1f GB)",
                        Double(currentWorkingSet) / 1e9, Double(workingSetBytes) / 1e9))
            }
            if let recordedFingerprint = fingerprint, let currentFingerprint, recordedFingerprint != currentFingerprint
            {
                reasons.append("checkpoint files changed since calibration")
            }
            if let recordedMTP = mtp, recordedMTP != model.mtp {
                reasons.append("drafting \(model.mtp ? "includes" : "leaves out") mtp (not so when calibrated)")
            }
            if let recordedDrafts = mtpDrafts, model.mtp, recordedDrafts != model.mtpDrafts {
                reasons.append("mtp_drafts is \(model.mtpDrafts) (calibrated with \(recordedDrafts))")
            }
            if let recordedStep = prefillStepSize, recordedStep != model.prefillStepSize {
                reasons.append("prefill_step_size is \(model.prefillStepSize) (calibrated with \(recordedStep))")
            }
            if let recordedWire = wireMemory, recordedWire != model.wireMemory {
                reasons.append("wire_memory is \(model.wireMemory) (calibrated with \(recordedWire))")
            }
            if let recordedKVBits = kvBits, let currentKVBits = model.kvBits, recordedKVBits != currentKVBits {
                reasons.append("kv_bits is \(currentKVBits) (calibrated with \(recordedKVBits))")
            }
            let streamsExperts = ModelFamilyRegistry.detect(in: URL(fileURLWithPath: model.model)).streamsExperts
            // A record from before this setting was made with all experts in memory.
            if streamsExperts, (expertMemory ?? .all) != model.expertMemory {
                reasons.append(
                    "expert_memory is \(model.expertMemory) (calibrated with \(expertMemory ?? .all))")
            }
            // A record from before this setting was made with the head in memory.
            let recordedStreaming = mtpExpertStreaming ?? false
            if streamsExperts, model.mtp, recordedStreaming != model.mtpExpertStreaming, headCanStream(for: model) {
                reasons.append(
                    "mtp_expert_streaming is \(model.mtpExpertStreaming) (calibrated with \(recordedStreaming))")
            }
            return reasons
        }
    }

    /// Computes the checkpoint fingerprint for calibration matching (including any active drafter or template).
    public static func checkpointFingerprint(for model: Configuration) throws -> String {
        let modelDirectory = URL(fileURLWithPath: model.model)
        let drafterSource = ModelCatalog.resolveDrafterSource(
            for: modelDirectory, configuredDraftModel: model.draftModel, mtpEnabled: model.mtp)
        let drafterDirectory: URL?
        let drafterAuxiliaryFile: String?
        switch drafterSource {
        case .configured(let directory):
            drafterDirectory = directory
            drafterAuxiliaryFile = nil
        case .auxiliaryFile(_, let relativePath):
            drafterDirectory = nil
            drafterAuxiliaryFile = relativePath
        case .embedded, .disabled, .none:
            drafterDirectory = nil
            drafterAuxiliaryFile = nil
        }
        let chatTemplateFile = model.chatTemplate.flatMap {
            $0.isEmpty ? nil : URL(fileURLWithPath: Configuration.expand($0))
        }
        return try CacheDirectorySupport.checkpointFingerprint(
            modelDirectory: modelDirectory, drafterDirectory: drafterDirectory,
            drafterAuxiliaryFile: drafterAuxiliaryFile, chatTemplateFile: chatTemplateFile)
    }

    /// Returns human-readable warnings for any calibrated model in `models` whose record no longer matches.
    public static func warnings(
        for models: [Configuration], workingSetBytes: Int? = nil
    ) -> [String] {
        var messages: [String] = []
        for model in models {
            guard let record = Record.load(cacheDirectory: model.cacheDirectory)[model.name.fullName] else { continue }
            let fingerprint = try? checkpointFingerprint(for: model)
            let reasons = record.mismatches(
                for: model, workingSetBytes: workingSetBytes, currentFingerprint: fingerprint)
            if !reasons.isEmpty {
                messages.append(
                    "calibration for \(model.resolvedModelID) no longer applies (\(reasons.joined(separator: "; "))); run oiu calibrate again"
                )
            }
        }
        return messages
    }
}

extension Configuration {
    /// The size of the weights that need memory when no expert leaves it.
    public func weightBytesInMemory(family: any ModelFamily) -> Int {
        var unloaded = family.unusedWeightNames
        if !mtp { unloaded.append("mtp.") }
        // `embeddingStorage` keeps the tables of a model of this size in the file, unless the setting says otherwise.
        if embeddingStorage != .memory, let table = family.lookupTableName { unloaded.append(table) }
        return ModelCatalog.weightBytes(in: URL(fileURLWithPath: model), excluding: unloaded)
    }
}
