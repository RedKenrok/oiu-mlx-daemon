import Foundation

/// The name of a checkpoint: a short name, and the owner when it comes from Hugging Face.
public struct CheckpointName: Hashable, Sendable {
    /// The owner on Hugging Face, or nil for a plain folder.
    public let owner: String?
    /// The name without the owner, which is the folder name for a plain folder.
    public let shortName: String

    /// `OWNER/NAME`, or the short name without an owner. Another checkpoint cannot change it, so files that belong to one checkpoint use it as their key.
    public var fullName: String { owner.map { "\($0)/\(shortName)" } ?? shortName }

    /// Takes the two parts of the name.
    public init(owner: String?, shortName: String) {
        (self.owner, self.shortName) = (owner, shortName)
    }

    /// Reads the name from the folder of a cache entry, such as `models--OWNER--NAME`, or returns nil for another folder.
    init?(cacheEntry folderName: String) {
        guard folderName.hasPrefix(ModelDiscovery.cacheEntryPrefix) else { return nil }
        let parts = folderName.dropFirst(ModelDiscovery.cacheEntryPrefix.count).components(separatedBy: "--")
        guard parts.allSatisfy({ !$0.isEmpty }) else { return nil }
        // The oldest repositories on Hugging Face have no owner.
        self.init(
            owner: parts.count > 1 ? parts[0] : nil,
            shortName: parts.count > 1 ? parts.dropFirst().joined(separator: "--") : parts[0])
    }

    /// Reads the name from the path of a checkpoint. The last part of the path is a commit for a snapshot in the Hugging Face cache, so the name comes from the cache entry then.
    public init(path: String) {
        let parts = URL(fileURLWithPath: Configuration.expand(path)).pathComponents
        if parts.count >= 3, parts[parts.count - 2] == "snapshots",
            let name = CheckpointName(cacheEntry: parts[parts.count - 3])
        {
            self = name
        } else {
            self.init(owner: nil, shortName: parts.last ?? "")
        }
    }

    /// Reads `OWNER/NAME` from a setting, or returns nil for a path. A value that starts with `/`, `~` or `.` is always a path.
    public init?(setting value: String) {
        guard !value.hasPrefix("."), Self.isRepository(value) else { return nil }
        let parts = value.split(separator: "/")
        self.init(owner: String(parts[0]), shortName: String(parts[1]))
    }

    /// Whether `value` has the form `OWNER/NAME` and cannot inject path segments or parts of a URL.
    public static func isRepository(_ value: String) -> Bool {
        let parts = value.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return false }
        let allowed = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
        return parts.allSatisfy { part in
            !part.isEmpty && part != "." && part != ".." && part.unicodeScalars.allSatisfy { allowed.contains($0) }
        }
    }
}

/// A checkpoint in a models directory, which oiu can serve when `skipReason` is nil.
public struct DiscoveredModel: Sendable {
    /// The folder with `config.json`, which is a snapshot for an entry of the Hugging Face cache.
    public let path: String
    /// The short name and the owner.
    public let name: CheckpointName
    /// Why oiu does not serve it, in a few words, or nil when it does.
    public let skipReason: String?
}

/// Finds the checkpoints in a folder that holds entries of the Hugging Face cache, plain checkpoint folders, or both. It reads no weights.
public enum ModelDiscovery {
    /// How the cache names the folder of a model. Datasets and spaces have other prefixes.
    static let cacheEntryPrefix = "models--"

    /// Every checkpoint in `directory`, sorted by name, with the reason for each one that oiu cannot serve.
    public static func models(in directory: String) throws -> [DiscoveredModel] {
        let root = URL(fileURLWithPath: directory)
        // The function that takes a path also reads a folder behind a symbolic link, which is common for a cache on another disk.
        let names = try FileManager.default.contentsOfDirectory(atPath: root.path).filter { !$0.hasPrefix(".") }
        var found = names.compactMap { folderName -> DiscoveredModel? in
            let folder = root.appendingPathComponent(folderName)
            guard let name = CheckpointName(cacheEntry: folderName) else {
                return plainFolder(folder)
            }
            guard let snapshot = snapshot(of: folder, needsTokenizer: true) else { return nil }
            return DiscoveredModel(
                path: snapshot.folder.path, name: name,
                skipReason: skipReason(for: snapshot.folder, missingPart: snapshot.missingPart))
        }
        found.sort { ($0.name.shortName, $0.name.fullName) < ($1.name.shortName, $1.name.fullName) }
        return found
    }

    /// Describes a plain folder, or returns nil when it holds no checkpoint at all.
    private static func plainFolder(_ folder: URL) -> DiscoveredModel? {
        guard FileManager.default.fileExists(atPath: folder.appendingPathComponent("config.json").path) else {
            return nil
        }
        return DiscoveredModel(
            path: folder.path, name: CheckpointName(owner: nil, shortName: folder.lastPathComponent),
            skipReason: skipReason(for: folder, missingPart: missingPart(of: folder)))
    }

    /// The folder of the checkpoint `name` in `directory`, for a setting that names a model instead of a path.
    ///
    /// A draft model often has no tokenizer, because it uses the one of the large model. So `needsTokenizer` is false for it.
    static func folder(of name: CheckpointName, in directory: String, needsTokenizer: Bool) throws -> URL {
        let wanted = cacheEntryPrefix + name.fullName.replacingOccurrences(of: "/", with: "--")
        let folderNames = (try? FileManager.default.contentsOfDirectory(atPath: directory)) ?? []
        // The path must hold the name as it is on the disk, also when the user typed it in another case. The settings table and the calibration record have that name.
        let folderName =
            folderNames.first { $0 == wanted }
            ?? folderNames.sorted().first { $0.lowercased() == wanted.lowercased() }
        let entry = folderName.map { URL(fileURLWithPath: directory).appendingPathComponent($0) }
        guard let snapshot = entry.flatMap({ snapshot(of: $0, needsTokenizer: needsTokenizer) }) else {
            throw ConfigurationError(
                message: "no model \(name.fullName) in \(directory). Start the value with ./ if it is a path")
        }
        if let missing = snapshot.missingPart {
            throw ConfigurationError(message: "cannot use \(name.fullName) in \(directory): \(missing)")
        }
        return snapshot.folder
    }

    /// The version of a cache entry to use, with what it lacks, or nil when the entry has none, which is normal for an entry with only `refs/`.
    ///
    /// That is the snapshot that `refs/main` names when it is complete. Otherwise it is the complete snapshot that changed last, so that an update that is still downloading does not hide the version that works. Without a complete one, the same order gives the snapshot that explains what is missing.
    private static func snapshot(of entry: URL, needsTokenizer: Bool) -> (folder: URL, missingPart: String?)? {
        let manager = FileManager.default
        let root = entry.appendingPathComponent("snapshots")
        let names = ((try? manager.contentsOfDirectory(atPath: root.path)) ?? []).filter { !$0.hasPrefix(".") }
        let current = (try? String(contentsOf: entry.appendingPathComponent("refs/main"), encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        /// When the snapshot `name` got its last file.
        func changed(_ name: String) -> Date {
            let attributes = try? manager.attributesOfItem(atPath: root.appendingPathComponent(name).path)
            return attributes?[.modificationDate] as? Date ?? .distantPast
        }
        let newestFirst = names.map { (name: $0, changed: changed($0)) }
            .sorted {
                ($0.name == current ? 1 : 0, $0.changed, $0.name) > ($1.name == current ? 1 : 0, $1.changed, $1.name)
            }
            .map { root.appendingPathComponent($0.name) }
        var incomplete: (folder: URL, missingPart: String?)?
        for folder in newestFirst {
            guard let missing = missingPart(of: folder, needsTokenizer: needsTokenizer) else { return (folder, nil) }
            incomplete = incomplete ?? (folder, missing)
        }
        return incomplete
    }

    /// Why oiu does not serve the checkpoint in `folder`, which lacks `missingPart`, or nil when it can.
    private static func skipReason(for folder: URL, missingPart: String?) -> String? {
        // The type comes first: an image generator or a draft model stays unsupported after its download ends.
        LoadableModelTypes.unsupportedReason(for: folder) ?? missingPart
    }

    /// What a checkpoint still lacks before it can load, in a few words, or nil when it has `config.json`, a tokenizer and every weight file. `fileExists` follows symbolic links, so a link whose target is not there yet counts as missing.
    static func missingPart(of folder: URL, needsTokenizer: Bool = true) -> String? {
        let reason: String
        if !FileManager.default.fileExists(atPath: folder.appendingPathComponent("config.json").path) {
            reason = "no config.json"
        } else if needsTokenizer, !ModelCatalog.hasSupportedTokenizerFiles(in: folder) {
            reason = "no supported tokenizer"
        } else if let weights = missingWeights(in: folder) {
            reason = weights
        } else {
            return nil
        }
        return isDownloading(snapshot: folder) ? incompleteDownload : reason
    }

    /// Whether the Hugging Face tools have not finished a file for the cache entry of `snapshot`. They give such a file its own ending. For a plain folder, this is always false.
    private static func isDownloading(snapshot: URL) -> Bool {
        let snapshots = snapshot.deletingLastPathComponent()
        let entry = snapshots.deletingLastPathComponent()
        guard snapshots.lastPathComponent == "snapshots", entry.lastPathComponent.hasPrefix(cacheEntryPrefix) else {
            return false
        }
        let blobs = try? FileManager.default.contentsOfDirectory(atPath: entry.appendingPathComponent("blobs").path)
        return blobs?.contains { $0.hasSuffix(".incomplete") } == true
    }

    /// The reason for a checkpoint that lacks some of its files.
    private static let incompleteDownload = "incomplete download"

    /// Compares the weight files in `folder` with those that the index names, or with the number in names such as `model-00001-of-00004.safetensors`. Returns nil when none is missing.
    ///
    /// A converted checkpoint can still have the index of the original, which names files that were never part of it. The loader then takes the `model*.safetensors` files, so those are enough when they are complete by themselves.
    private static func missingWeights(in folder: URL) -> String? {
        /// Whether the file is there, also behind a symbolic link.
        func exists(_ name: String) -> Bool {
            FileManager.default.fileExists(atPath: folder.appendingPathComponent(name).path)
        }
        if let data = try? Data(contentsOf: folder.appendingPathComponent("model.safetensors.index.json")),
            let index = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let indexed = index["weight_map"] as? [String: String], !indexed.isEmpty
        {
            if Set(indexed.values).allSatisfy(exists) { return nil }
            let files = weightFiles(in: folder).filter { $0.hasPrefix("model") }
            let series = numberedSeries(in: files)
            let isOneFile = files.count == 1 && series.isEmpty
            let isOneSeries = series.count == 1 && series.values.first?.count == files.count
            let isWhole = (isOneFile || isOneSeries) && files.allSatisfy(exists) && series.allSatisfy(isComplete)
            return isWhole && !isDownloading(snapshot: folder) ? nil : incompleteDownload
        }
        let files = weightFiles(in: folder)
        if files.isEmpty { return "no safetensors weights" }
        return files.allSatisfy(exists) && numberedSeries(in: files).allSatisfy(isComplete) ? nil : incompleteDownload
    }

    /// The names of the `.safetensors` files at the top of `folder`.
    private static func weightFiles(in folder: URL) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [])
            .filter { $0.hasSuffix(".safetensors") }
    }

    /// The numbers of the files with a name such as `model-00001-of-00004.safetensors`, by the text before the number and the count after it.
    private static func numberedSeries(in files: [String]) -> [String: Set<Int>] {
        var series: [String: Set<Int>] = [:]
        for name in files {
            guard let match = name.wholeMatch(of: /(.*)-([0-9]+)-of-([0-9]+)\.safetensors/), let number = Int(match.2)
            else { continue }
            series["\(match.1) \(match.3)", default: []].insert(number)
        }
        return series
    }

    /// Whether a series from `numberedSeries` has all of its files.
    private static func isComplete(_ name: String, _ numbers: Set<Int>) -> Bool {
        // A count that no download can reach, such as one that does not fit in a number, is never complete.
        guard let count = Int(name.split(separator: " ").last ?? "") else { return false }
        return numbers.filter { (1...max(count, 1)).contains($0) }.count == count
    }
}
