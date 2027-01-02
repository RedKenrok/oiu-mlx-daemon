import CryptoKit
import Darwin
import Foundation
import MLX
import MLXLMCommon
import NIOConcurrencyHelpers
import OIUConfig
import OIUProtocol

/// A cache file that does not hold what its entry promises.
struct DiskCacheError: Error, CustomStringConvertible {
    let message: String
    /// The damaged block or point file that triggered this error, when known.
    let damagedFileURL: URL?

    /// Creates a DiskCacheError with a diagnostic message and optional damaged file URL.
    init(message: String, damagedFileURL: URL? = nil) {
        self.message = message
        self.damagedFileURL = damagedFileURL
    }

    var description: String { message }
}

/// Keeps prompt cache entries on the SSD across idle exits using fixed-size immutable attention
/// blocks, point files for non-trimmable layers, and a shared SQLite WAL index.
///
/// Attention caches are cut into fixed blocks (`defaultBlockSize` tokens) plus a short tail block.
/// Each block is named by a chained SHA-256 hash of the previous block's hash and its own cache
/// keys, so conversations sharing a prefix share immutable `.safetensors` block files without
/// re-hashing earlier tokens.
///
/// One SQLite WAL database (`prompts/index.sqlite`) tracks models, blocks, points, reference
/// counts, running byte totals, and conversations across all models. Startup opens the database
/// without reading token lists into memory, cache hits update a single row without rewriting any
/// files, and cross-model LRU eviction runs in one query without walking folders.
///
/// Lives inside `EngineActor` on the MLX serial executor, so the compiler enforces single-owner
/// access without a lock.
public final class DiskCache {
    /// Reference to one immutable fixed-size (or tail) attention block stored on disk.
    struct BlockRef: Codable, Equatable, Sendable {
        /// Content-addressed file hash (chains previous hash, block tokens, layout, drafter, resumable).
        let hash: String
        /// Pure token-only chained hash for fast prefix lookup independent of layout/drafter flags.
        let tokenHash: String
        let start: Int
        let end: Int
        /// True when the block itself needs no separate point file (attention-only model without state/drafter).
        let resumable: Bool
        let hasDrafter: Bool
        let layout: String

        /// File name inside `<model>/blocks/`.
        var fileName: String { hash + ".safetensors" }
    }

    /// Reference to one point file storing non-trimmable layers, drafter boundary, and target state.
    struct PointRef: Codable, Equatable, Sendable {
        let id: String
        let length: Int
        let blockHash: String
        let hasDrafter: Bool
        let stateKind: String
        /// Whether this is the end of the system prompt and the tools.
        var isStableStart: Bool? = nil

        /// File name inside `<model>/points/`.
        var fileName: String { id + ".safetensors" }
    }

    /// Lightweight view of one conversation record exposed to tests and diagnostics.
    struct Record: Equatable, Sendable {
        let tokens: [Int]
        let blocks: [BlockRef]
        let points: [PointRef]
        let lastUse: Double

        /// Token lengths where this conversation can resume from disk.
        var resumableLengths: [Int] {
            if !points.isEmpty {
                return points.map(\.length).sorted()
            }
            return blocks.filter(\.resumable).map(\.end).sorted()
        }
    }

    /// A model that uses the disk cache, as its caches stay only while this model can use them.
    struct Owner: Equatable, Sendable {
        let name: String
        let modelDirectory: String
        let family: String
        /// What `CacheDirectorySupport.codeName` gave for `family` when the model was loaded.
        let code: String

        /// Creates an owner from its stored values.
        init(name: String, modelDirectory: String, family: String, code: String) {
            self.name = name
            self.modelDirectory = modelDirectory
            self.family = family
            self.code = code
        }

        /// Creates the owner for a model that this build loads.
        init(name: String, modelDirectory: String) {
            // A later start can have another working directory, and a link can lead to a drive that is then not connected.
            let directory = URL(fileURLWithPath: modelDirectory).resolvingSymlinksInPath()
            let family = ModelFamilyRegistry.detect(in: directory).identifier
            self.init(
                name: name, modelDirectory: directory.path, family: family,
                code: CacheDirectorySupport.codeName(forFamily: family))
        }

        /// Whether the files of the model are gone. The model of a drive that is not connected only seems to be gone.
        var isRemoved: Bool {
            let manager = FileManager.default
            guard !manager.fileExists(atPath: modelDirectory) else { return false }
            let parts = URL(fileURLWithPath: modelDirectory).pathComponents
            guard parts.count > 2, parts[1] == "Volumes" else { return true }
            // An ordinary folder can stay behind under the name of a drive.
            let volume = URL(fileURLWithPath: "/Volumes/\(parts[2])")
            return (try? volume.resourceValues(forKeys: [.isVolumeKey]).isVolume) == true
        }

        /// Whether this build can still use the caches of the model.
        var isCurrent: Bool { code == CacheDirectorySupport.codeName(forFamily: family) && !isRemoved }
    }

    /// Format version 2: fixed blocks + SQLite WAL index (`prompts/index.sqlite`).
    public static let format = CacheDirectorySupport.diskCacheFormat
    /// Default fixed token count per full attention block.
    static let defaultBlockSize = 1_024
    /// The shortest conversation that the engine saves. A model reads a shorter one again in little time, and each saved conversation of a recurrent model takes the same space for its state, however short it is.
    static let defaultMinimumTokens = 4_000
    /// Size of each content sample hashed from safetensors weight files.
    static let weightSampleBytes = CacheDirectorySupport.weightSampleBytes
    /// Maximum safetensors header size hashed into the model fingerprint.
    static let maxHeaderBytes = CacheDirectorySupport.maxHeaderBytes
    /// The newest points of a chain that stay when the budget is tight.
    static let keptRecentPoints = 4

    /// Saves a safetensors file atomically to `url`. Tests can replace this to simulate a slow SSD.
    typealias FileSaver =
        @Sendable (_ arrays: [String: MLXArray], _ metadata: [String: String], _ url: URL) throws ->
        Void

    let root: URL
    let directory: URL
    let blocksDirectory: URL
    let pointsDirectory: URL
    let fingerprint: String
    /// The bytes that the files of all models may take together.
    private(set) var limit: Int
    let blockSize: Int
    /// The turn cache does not save shorter conversations.
    let minimumTokens: Int
    let saveArrays: FileSaver
    /// Encrypts the files and the tokens in the index, or nil for plain ones.
    let cipher: DiskCacheCipher?
    let index: DiskCacheIndex

    /// Whether the log already names a state of this model that cannot be stored.
    private var reportedUnstorableState = false
    /// Unreported disk bytes read and written since the last `takeIOStats()` drain.
    private let pendingStats = NIOLockedValueBox(DiskIOStats())

    /// Returns and resets accumulated disk read/write byte counts split by kind.
    func takeIOStats() -> DiskIOStats {
        // The server reads the counts while the next request may already move caches to the SSD.
        let stats = pendingStats.withLockedValue { stats in
            defer { stats = DiskIOStats() }
            return stats
        }
        return stats
    }

    /// Number of stored conversations for this model (queries SQLite without reading token lists).
    var conversationCount: Int {
        (try? index.conversationCount(forModel: fingerprint)) ?? 0
    }

    /// On-demand view of this model's stored conversations (used by tests; never loaded eagerly at init).
    var records: [String: Record] {
        guard let summaries = try? index.listConversations(model: fingerprint) else { return [:] }
        var map: [String: Record] = [:]
        for summary in summaries {
            let tokens = (try? index.conversationTokens(named: summary.name)) ?? []
            map[summary.name] = Record(
                tokens: tokens, blocks: summary.blocks, points: summary.points, lastUse: summary.lastUse)
        }
        return map
    }

    /// Returns the file size in bytes of `url`, or 0 if unavailable.
    private static func fileSize(at url: URL) -> Int {
        (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
    }

    /// Opens the shared SQLite WAL index and this model's block/point folders without loading token lists.
    ///
    /// Legacy v1 `entries/` and `segments/` folders are removed automatically during migration, and
    /// any unreferenced files left by an interrupted crash are cleaned up at startup.
    init(
        cacheDirectory: String, fingerprint: String, limit: Int,
        blockSize: Int = DiskCache.defaultBlockSize, minimumTokens: Int = 0, owner: Owner? = nil,
        encrypted: Bool = false, saveArrays: FileSaver? = nil
    ) throws {
        root = URL(fileURLWithPath: cacheDirectory).appendingPathComponent("prompts")
        directory = root.appendingPathComponent(fingerprint)
        blocksDirectory = directory.appendingPathComponent("blocks")
        pointsDirectory = directory.appendingPathComponent("points")
        self.fingerprint = fingerprint
        self.limit = limit
        self.blockSize = max(blockSize, 1)
        self.minimumTokens = minimumTokens

        // The files hold conversation content, so only the user may read them.
        let attributes: [FileAttributeKey: Any] = [.posixPermissions: 0o700]
        let manager = FileManager.default
        try manager.createDirectory(at: root, withIntermediateDirectories: true, attributes: attributes)
        // Before the other folders, because a switch of the encryption empties this one.
        let cipher = try DiskCacheCipher.prepare(root: root, encrypted: encrypted)
        self.cipher = cipher
        self.saveArrays = saveArrays ?? { try DiskCache.save(arrays: $0, metadata: $1, to: $2, cipher: cipher) }
        for folder in [directory, blocksDirectory, pointsDirectory] {
            try manager.createDirectory(at: folder, withIntermediateDirectories: true, attributes: attributes)
        }
        Self.migrateLegacyFolders(under: root)
        index = try DiskCacheIndex(databaseURL: root.appendingPathComponent("index.sqlite"), cipher: cipher)
        try index.touchModel(fingerprint, lastUse: Date().timeIntervalSince1970)
        if let owner { try removeUnusableCaches(owner: owner) }
        try reconcileFilesOnStartup()
        trim()
    }

    /// Records that `owner` uses this cache, and removes the caches that no model can use any more: of earlier settings or files of a model, of a build with other model code, and of a model whose files are gone.
    private func removeUnusableCaches(owner: Owner) throws {
        var used: Set<String> = []
        try index.inTransaction {
            try index.setOwner(owner, fingerprint: fingerprint)
            for (other, fingerprint) in try index.owners() {
                if other.name == owner.name || other.isCurrent {
                    used.insert(fingerprint)
                } else {
                    try index.removeOwner(named: other.name)
                }
            }
            for model in try index.allModels() where !used.contains(model) { try index.removeModel(model) }
        }
        let keys: [URLResourceKey] = [.isDirectoryKey]
        let children = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: keys)
        var removedBytes = 0
        for folder in children where !used.contains(folder.lastPathComponent) {
            guard try folder.resourceValues(forKeys: Set(keys)).isDirectory == true else { continue }
            let bytes = Self.size(of: folder)
            if (try? FileManager.default.removeItem(at: folder)) != nil { removedBytes += bytes }
        }
        if removedBytes > 0 {
            log("removed \(removedBytes)B of prompt caches that no model can use any more", category: .cache)
        }
    }

    /// Deletes legacy format-1 `entries/` and `segments/` folders under `prompts/*/` on first v2 start.
    private static func migrateLegacyFolders(under root: URL) {
        let manager = FileManager.default
        guard let children = try? manager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else {
            return
        }
        for child in children {
            var isDirectory: ObjCBool = false
            guard manager.fileExists(atPath: child.path, isDirectory: &isDirectory), isDirectory.boolValue else {
                continue
            }
            for legacy in ["entries", "segments"] {
                let legacyURL = child.appendingPathComponent(legacy)
                if manager.fileExists(atPath: legacyURL.path) {
                    try? manager.removeItem(at: legacyURL)
                }
            }
        }
    }

    /// Reconciles on-disk block/point files against SQLite at startup: drops conversations referencing
    /// missing files and deletes unreferenced or interrupted files on disk.
    private func reconcileFilesOnStartup() throws {
        let manager = FileManager.default
        let summaries = try index.listConversations(model: fingerprint)
        var droppedAny = false
        for summary in summaries {
            let missingBlock = summary.blocks.contains { !manager.fileExists(atPath: blockURL($0).path) }
            if missingBlock {
                try removeConversationAndReleaseRefs(summary)
                droppedAny = true
                continue
            }
            let existingPoints = summary.points.filter { manager.fileExists(atPath: pointURL($0).path) }
            if existingPoints.count != summary.points.count {
                let missingPoints = summary.points.filter { !manager.fileExists(atPath: pointURL($0).path) }
                try index.inTransaction {
                    for point in missingPoints {
                        _ = try index.releasePointReference(id: point.id)
                    }
                    if existingPoints.isEmpty && !summary.blocks.contains(where: \.resumable) {
                        for block in summary.blocks {
                            _ = try index.releaseBlockReference(hash: block.hash)
                        }
                        try index.deleteConversation(name: summary.name)
                    } else {
                        try index.updateConversationPoints(name: summary.name, points: existingPoints)
                    }
                }
                droppedAny = true
            }
        }
        let validBlockFiles = try index.blockFiles(forModel: fingerprint)
        for name in (try? manager.contentsOfDirectory(atPath: blocksDirectory.path)) ?? []
        where !validBlockFiles.contains(name) {
            try? manager.removeItem(at: blocksDirectory.appendingPathComponent(name))
        }
        let validPointFiles = try index.pointFiles(forModel: fingerprint)
        for name in (try? manager.contentsOfDirectory(atPath: pointsDirectory.path)) ?? []
        where !validPointFiles.contains(name) {
            try? manager.removeItem(at: pointsDirectory.appendingPathComponent(name))
        }
        _ = droppedAny
    }

    /// Computes a meaning-based fingerprint of the model files without hashing modification times or
    /// unrelated files such as `README.md`.
    ///
    /// Weight files (`.safetensors`) are hashed by name, size, safetensors header, and three 64 KB
    /// content samples. Config, tokenizer, template, and vision processor files are hashed in full.
    /// Active drafter directories, auxiliary MTP files, external chat templates, KV cache bit width,
    /// and the checksum of the vendor code that the model's family can use are included, so a change
    /// in that code starts a clean disk cache.
    static func fingerprint(
        modelDirectory: URL, drafterDirectory: URL? = nil, drafterAuxiliaryFile: String? = nil,
        chatTemplateFile: URL? = nil, kvBits: Int? = nil, int8Prefill: Set<Int8PrefillPath> = [],
        modelCode: [String: String]? = nil
    ) throws -> String {
        try CacheDirectorySupport.checkpointFingerprint(
            modelDirectory: modelDirectory, drafterDirectory: drafterDirectory,
            drafterAuxiliaryFile: drafterAuxiliaryFile, chatTemplateFile: chatTemplateFile,
            kvBits: kvBits, int8Prefill: int8Prefill, modelCode: modelCode)
    }

    /// Whether the disk cache can store these layers. It stores a layer either in token ranges or as
    /// one copy per point, so it cannot store a `CacheList` that needs both.
    static func supports(_ layers: [any KVCache], snapshotLayers: [Int]) -> Bool {
        layers.indices.allSatisfy { index in
            guard snapshotLayers.contains(index) else { return isTokenSegmentable(layers[index]) }
            return type(of: layers[index]).serializedClassName != nil && !(layers[index] is CacheList)
        }
    }

    /// Whether a layer can be stored in token ranges.
    static func isTokenSegmentable(_ layer: any KVCache) -> Bool {
        (layer as? any TokenSegmentableKVCache)?.isTokenSegmentable == true
    }

    /// Layout hash of the token-segmentable layers of `entry`.
    static func layout(of entry: PromptCache.Entry) throws -> String {
        var hasher = SHA256()
        for index in entry.layers.indices where !entry.snapshotLayers.contains(index) {
            let layer = entry.layers[index]
            hasher.update(data: Data("\(index) \(layer.state.count) ".utf8))
            hasher.update(data: try JSONEncoder().encode(layer.metaState))
        }
        return hasher.finalize().prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    /// Chained pure token hash for one block so lookup hashes a prompt once in O(prompt.count).
    private func tokenBlockHash(previousHash: String, tokens: ArraySlice<Int>) -> String {
        var hasher = DiskCacheNameHasher(cipher: cipher)
        hasher.update(Data(previousHash.utf8))
        hasher.update(Data([0]))
        hasher.update(tokens)
        return hasher.name()
    }

    /// Content-addressed block file hash chaining previous block hash (the fingerprint of the model for the first block), token keys, layout, drafter, and resumable flag.
    private func blockHash(
        previousHash: String, tokens: ArraySlice<Int>, layout: String, hasDrafter: Bool, resumable: Bool
    ) -> String {
        var hasher = DiskCacheNameHasher(cipher: cipher)
        hasher.update(Data("blk:\(previousHash):\(layout):\(hasDrafter ? 1 : 0):\(resumable ? 1 : 0):".utf8))
        hasher.update(tokens)
        return hasher.name()
    }

    /// Content-addressed point file ID chaining the fingerprint of the model, the covering block's token hash, prefix tokens within the block,
    /// drafter flag, and state kind.
    private func pointID(
        previousBlockTokenHash: String, remainingTokens: ArraySlice<Int>, hasDrafter: Bool,
        stateKind: String
    ) -> String {
        var hasher = DiskCacheNameHasher(cipher: cipher)
        hasher.update(Data("pt:\(fingerprint):\(previousBlockTokenHash):\(hasDrafter ? 1 : 0):\(stateKind):".utf8))
        hasher.update(remainingTokens)
        return hasher.name()
    }

    /// Conversation primary key derived from the fingerprint of the model, the final chained block hash and the token count. All models share one index, so equal tokens alone would give two models the same row.
    static func conversationName(fingerprint: String, lastTokenHash: String, tokenCount: Int) -> String {
        "\(fingerprint)-\(lastTokenHash)-\(tokenCount)"
    }

    /// On-disk URL for one block file.
    func blockURL(_ block: BlockRef, model: String? = nil) -> URL {
        let modelFolder = model.map { root.appendingPathComponent($0) } ?? directory
        return modelFolder.appendingPathComponent("blocks").appendingPathComponent(block.fileName)
    }

    /// On-disk URL for one point file.
    func pointURL(_ point: PointRef, model: String? = nil) -> URL {
        let modelFolder = model.map { root.appendingPathComponent($0) } ?? directory
        return modelFolder.appendingPathComponent("points").appendingPathComponent(point.fileName)
    }

    /// Finds the conversation on disk sharing the longest usable prefix of `promptTokens` strictly
    /// greater than `minLength`, along with the total on-disk bytes of the blocks and point file
    /// needed to load that prefix.
    ///
    /// Hashes full blocks of `promptTokens` once and queries SQLite by `first_block_hash`, decoding
    /// `tokens_blob` only for candidate conversations matching the prefix.
    func findBestMatch(for promptTokens: [Int], longerThan minLength: Int = 0) -> (
        name: String, length: Int, loadBytes: Int
    )? {
        guard promptTokens.count > 1 else { return nil }
        var promptBlockHashes: [String] = []
        var previousTokenHash = ""
        var offset = 0
        while offset + blockSize <= promptTokens.count {
            let slice = promptTokens[offset..<(offset + blockSize)]
            let hash = tokenBlockHash(previousHash: previousTokenHash, tokens: slice)
            promptBlockHashes.append(hash)
            previousTokenHash = hash
            offset += blockSize
        }

        let candidates: [DiskCacheIndex.ConversationSummary]
        if let firstHash = promptBlockHashes.first {
            // Query conversations sharing block 0 plus any short (< blockSize) conversations.
            candidates =
                (try? index.listConversations(model: fingerprint, firstBlockHashes: [firstHash, ""])) ?? []
        } else {
            candidates = (try? index.listConversations(model: fingerprint)) ?? []
        }
        guard !candidates.isEmpty else { return nil }

        // Rank candidates by full-block prefix match first so we skip decoding tokens_blob for
        // conversations that cannot beat the current best match.
        var best: (summary: DiskCacheIndex.ConversationSummary, length: Int)?
        let ranked = candidates.map { summary -> (DiskCacheIndex.ConversationSummary, Int) in
            var matchedBlocks = 0
            for (index, block) in summary.blocks.enumerated() where index < promptBlockHashes.count {
                if block.end - block.start == blockSize && block.tokenHash == promptBlockHashes[index] {
                    matchedBlocks += 1
                } else {
                    break
                }
            }
            return (summary, matchedBlocks)
        }.sorted { $0.1 > $1.1 }

        for (summary, matchedBlocks) in ranked {
            let upperBound = min(summary.tokenCount, (matchedBlocks + 1) * blockSize, promptTokens.count - 1)
            let threshold = best?.length ?? minLength
            guard upperBound > threshold else { continue }
            guard let entryTokens = try? index.conversationTokens(named: summary.name) else { continue }
            pendingStats.withLockedValue { $0.indexBytesRead += entryTokens.count * MemoryLayout<Int64>.size }
            let restorable: [Int]?
            if !summary.points.isEmpty {
                restorable = summary.resumableLengths
            } else if summary.blocks.allSatisfy(\.resumable) {
                restorable = nil
            } else {
                restorable = summary.resumableLengths
            }
            let usable = PromptCache.reusableLength(
                entryTokens: entryTokens, restorableLengths: restorable, prompt: promptTokens)
            if usable > threshold {
                best = (summary: summary, length: usable)
            }
        }
        guard let best else { return nil }
        let blockHashes = best.summary.blocks.filter { $0.start < best.length }.map(\.hash)
        let blockBytes = (try? index.bytesForBlocks(hashes: blockHashes)) ?? 0
        let pointBytes =
            best.summary.points.first { $0.length == best.length }
            .flatMap { try? index.bytesForPoint(id: $0.id) } ?? 0
        return (name: best.summary.name, length: best.length, loadBytes: blockBytes + pointBytes)
    }

    /// Writes new fixed attention blocks and point files for `entry`, fsyncs each file before atomic
    /// rename, commits the SQLite index transaction, logs bytes written by kind, and trims to budget.
    func write(_ entry: PromptCache.Entry, deadline: ContinuousClock.Instant? = nil) throws {
        let layout = try DiskCache.layout(of: entry)
        // Layers that keep every token go into the blocks. Layers that keep only a window go into the points.
        let windowDrafter = entry.drafter.flatMap { $0.keepsOnlyWindow ? $0 : nil }
        let drafter = entry.drafter.flatMap { $0.layers.allSatisfy(DiskCache.isTokenSegmentable) ? $0 : nil }

        // Select which snapshots to persist. When `persistentPointLengths` is recorded by the
        // prefill path (stableStart, lastQueryEnd, resumeLength), intermediate interval snapshots
        // are skipped to avoid writing disposable point files.
        let orderedSnapshots = entry.snapshots.sorted { $0.length < $1.length }
        let selectedSnapshots: [PromptCache.Snapshot]
        if let preferred = entry.persistentPointLengths, !preferred.isEmpty, !orderedSnapshots.isEmpty {
            let lastLength = orderedSnapshots.last?.length
            let filtered = orderedSnapshots.filter { preferred.contains($0.length) || $0.length == lastLength }
            selectedSnapshots = filtered.isEmpty ? orderedSnapshots : filtered
        } else {
            selectedSnapshots = orderedSnapshots
        }

        // Stop before the first snapshot whose target state cannot be serialized.
        struct PreparedSnapshot {
            let snapshot: PromptCache.Snapshot
            let withDrafter: Bool
            let stateArrays: [String: MLXArray]?
            let needsPoint: Bool
            let stateKind: String
        }
        var storableSnapshots: [PreparedSnapshot] = []
        for snapshot in selectedSnapshots {
            let end = snapshot.length
            guard end > 0, end <= entry.tokens.count else { continue }
            let withWindow = windowDrafter.map { $0.boundaries[end] != nil && $0.windows[end] != nil } ?? false
            let withDrafter =
                withWindow
                || drafter.map { $0.boundaries[end] != nil && $0.heldTokens >= end - 1 && end > 1 } ?? false
            let targetState = entry.states[end]
            let hasTargetState = targetState.map { !$0.isEmpty } ?? false
            var stateArrays: [String: MLXArray]?
            if hasTargetState, let targetState {
                do {
                    stateArrays = try targetState.serializedArrays()
                } catch {
                    reportUnstorableState(error)
                    break
                }
            }
            let needsPoint = !entry.snapshotLayers.isEmpty || withDrafter || hasTargetState
            var kinds: [String] = []
            if !entry.snapshotLayers.isEmpty { kinds.append("layers") }
            if withDrafter { kinds.append(withWindow ? "window" : "drafter") }
            if hasTargetState { kinds.append("state") }
            let stateKind = kinds.isEmpty ? "none" : kinds.joined(separator: "+")
            storableSnapshots.append(
                PreparedSnapshot(
                    snapshot: snapshot, withDrafter: withDrafter, stateArrays: stateArrays,
                    needsPoint: needsPoint, stateKind: stateKind))
        }

        guard let lastSnapshot = storableSnapshots.last else { return }
        let totalEnd = lastSnapshot.snapshot.length
        let tokens = Array(entry.tokens[..<totalEnd])
        let chainHasDrafter = drafter != nil && storableSnapshots.allSatisfy(\.withDrafter)
        let needsAnyPoints = storableSnapshots.contains(where: \.needsPoint)

        // Partition `0..<totalEnd` into fixed full blocks of `blockSize` plus an optional tail block.
        var blocks: [BlockRef] = []
        var previousBlockHash = fingerprint
        var previousTokenHash = ""
        var blockStart = 0
        var blockBytesWritten = 0
        var blockSizes: [String: Int] = [:]
        while blockStart < totalEnd {
            if let deadline, ContinuousClock.now >= deadline, !blocks.isEmpty { break }
            let blockEnd = min(blockStart + blockSize, totalEnd)
            let slice = tokens[blockStart..<blockEnd]
            let tokenHash = tokenBlockHash(previousHash: previousTokenHash, tokens: slice)
            let resumable = !needsAnyPoints
            let hash = blockHash(
                previousHash: previousBlockHash, tokens: slice, layout: layout,
                hasDrafter: chainHasDrafter, resumable: resumable)
            let block = BlockRef(
                hash: hash, tokenHash: tokenHash, start: blockStart, end: blockEnd,
                resumable: resumable, hasDrafter: chainHasDrafter, layout: layout)
            let url = blockURL(block)
            if !FileManager.default.fileExists(atPath: url.path) {
                try writeBlock(entry, block: block, drafter: chainHasDrafter ? drafter : nil, to: url)
                let written = Self.fileSize(at: url)
                blockBytesWritten += written
                blockSizes[block.hash] = written
            } else {
                blockSizes[block.hash] = Self.fileSize(at: url)
            }
            blocks.append(block)
            previousBlockHash = hash
            previousTokenHash = tokenHash
            blockStart = blockEnd
        }

        guard let coveredEnd = blocks.last?.end, coveredEnd > 0 else { return }
        var coveredSnapshots = storableSnapshots.filter { $0.snapshot.length <= coveredEnd }
        guard let lastCovered = coveredSnapshots.last?.snapshot.length else { return }
        // The copy of the layers after the system prompt is as large as any other, and only helps another conversation. Without a later point, it is all that this conversation can resume from.
        if !entry.snapshotLayers.isEmpty, let start = entry.stableStart, lastCovered > start,
            !entry.stableStartIsShared, try !anotherConversation(than: entry.tokens, startsWith: start)
        {
            coveredSnapshots.removeAll { $0.snapshot.length == start }
        }

        // Write point files newest-first when a deadline is active so the newest resumable point lands first.
        let writeOrder = deadline != nil ? Array(coveredSnapshots.reversed()) : coveredSnapshots
        var pointsByLength: [Int: (ref: PointRef, bytes: Int)] = [:]
        var pointBytesWritten = 0
        for (offset, item) in writeOrder.enumerated() where item.needsPoint {
            if let deadline, offset > 0, ContinuousClock.now >= deadline { break }
            let length = item.snapshot.length
            guard let coveringIndex = blocks.firstIndex(where: { $0.start < length && length <= $0.end }) else {
                continue
            }
            let coveringBlock = blocks[coveringIndex]
            let previousCoveringTokenHash = coveringIndex > 0 ? blocks[coveringIndex - 1].tokenHash : ""
            let remainingSlice = tokens[coveringBlock.start..<length]
            let pointId = pointID(
                previousBlockTokenHash: previousCoveringTokenHash,
                remainingTokens: remainingSlice,
                hasDrafter: item.withDrafter,
                stateKind: item.stateKind)
            let pointRef = PointRef(
                id: pointId, length: length, blockHash: coveringBlock.hash,
                hasDrafter: item.withDrafter, stateKind: item.stateKind,
                isStableStart: length == entry.stableStart ? true : nil)
            let url = pointURL(pointRef)
            if !FileManager.default.fileExists(atPath: url.path) {
                try writePoint(
                    item.snapshot, boundary: item.withDrafter ? entry.drafter?.boundaries[length] : nil,
                    window: item.withDrafter ? entry.drafter?.windows[length] : nil, stateArrays: item.stateArrays,
                    to: url)
                let written = Self.fileSize(at: url)
                pointBytesWritten += written
                pointsByLength[length] = (ref: pointRef, bytes: written)
            } else {
                pointsByLength[length] = (ref: pointRef, bytes: Self.fileSize(at: url))
            }
        }

        let coveredTokens = Array(tokens[..<coveredEnd])
        if let firstLength = pointsByLength.keys.min(),
            let start = try startPoint(of: coveredTokens, blocks: blocks, before: firstLength)
        {
            pointsByLength[start.ref.length] = start
        }
        let points = pointsByLength.keys.sorted().compactMap { pointsByLength[$0] }
        let pointRefs = points.map(\.ref)
        let hasResumable = !pointRefs.isEmpty || blocks.contains(where: \.resumable)
        guard hasResumable else { return }

        let conversationKey = Self.conversationName(
            fingerprint: fingerprint, lastTokenHash: blocks.last?.tokenHash ?? "", tokenCount: coveredTokens.count)
        let firstBlockHash = blocks.first.flatMap { ($0.end - $0.start) == blockSize ? $0.tokenHash : "" } ?? ""
        let tailLength = coveredEnd % blockSize
        let now = Date().timeIntervalSince1970

        let indexSizeBefore = index.databaseFilesByteSize()
        var filesToDelete: [URL] = []

        // Commit SQLite index ONLY AFTER all block and point files have been fsynced and renamed.
        try index.inTransaction {
            // Release old references if this exact conversation name already exists.
            if let existing = try index.conversationSummary(named: conversationKey) {
                for block in existing.blocks {
                    if let removed = try index.releaseBlockReference(hash: block.hash) {
                        filesToDelete.append(
                            root.appendingPathComponent(removed.model)
                                .appendingPathComponent("blocks").appendingPathComponent(removed.file))
                    }
                }
                for point in existing.points {
                    if let removed = try index.releasePointReference(id: point.id) {
                        filesToDelete.append(
                            root.appendingPathComponent(removed.model)
                                .appendingPathComponent("points").appendingPathComponent(removed.file))
                    }
                }
                try index.deleteConversation(name: existing.name)
            }

            // Replace any shorter conversation of this model that this conversation strictly continues.
            let sameModelConversations = try index.listConversations(model: fingerprint)
            for earlier in sameModelConversations
            where earlier.name != conversationKey && earlier.tokenCount < coveredTokens.count {
                guard let earlierTokens = try index.conversationTokens(named: earlier.name),
                    coveredTokens.starts(with: earlierTokens)
                else { continue }
                for block in earlier.blocks {
                    if let removed = try index.releaseBlockReference(hash: block.hash) {
                        filesToDelete.append(
                            root.appendingPathComponent(removed.model)
                                .appendingPathComponent("blocks").appendingPathComponent(removed.file))
                    }
                }
                for point in earlier.points {
                    if let removed = try index.releasePointReference(id: point.id) {
                        filesToDelete.append(
                            root.appendingPathComponent(removed.model)
                                .appendingPathComponent("points").appendingPathComponent(removed.file))
                    }
                }
                try index.deleteConversation(name: earlier.name)
            }

            // Register new block and point references, then insert the conversation row.
            try index.touchModel(fingerprint, lastUse: now)
            for block in blocks {
                try index.addBlockReference(
                    hash: block.hash, model: fingerprint, file: block.fileName,
                    bytes: blockSizes[block.hash] ?? 0, startToken: block.start, endToken: block.end,
                    hasDrafter: block.hasDrafter, layout: block.layout)
            }
            for item in points {
                try index.addPointReference(
                    id: item.ref.id, model: fingerprint, blockHash: item.ref.blockHash,
                    tokenLength: item.ref.length, stateKind: item.ref.stateKind,
                    file: item.ref.fileName, bytes: item.bytes, hasDrafter: item.ref.hasDrafter)
            }
            try index.upsertConversation(
                name: conversationKey, model: fingerprint, firstBlockHash: firstBlockHash,
                blocks: blocks, tailLength: tailLength, tokens: coveredTokens,
                points: pointRefs, lastUse: now)
        }

        // Delete any files whose refcount reached zero after committing the index update.
        let activeBlockFiles = Set(blocks.map { blockURL($0) })
        let activePointFiles = Set(pointRefs.map { pointURL($0) })
        for url in filesToDelete where !activeBlockFiles.contains(url) && !activePointFiles.contains(url) {
            try? FileManager.default.removeItem(at: url)
        }

        let indexSizeAfter = index.databaseFilesByteSize()
        let indexBytesWritten = max(0, indexSizeAfter - indexSizeBefore)
        pendingStats.withLockedValue { stats in
            stats.segmentBytesWritten += blockBytesWritten
            stats.pointBytesWritten += pointBytesWritten
            stats.indexBytesWritten += indexBytesWritten
        }
        log(
            "disk write: blocks=\(blockBytesWritten)B points=\(pointBytesWritten)B index=\(indexBytesWritten)B",
            category: .cache)
        entry.writtenBlocks = blocks
        trim()
    }

    /// Whether a saved conversation starts with the first `length` of `tokens`, and is not an earlier or later state of the same conversation.
    private func anotherConversation(than tokens: [Int], startsWith length: Int) throws -> Bool {
        let start = tokens[..<length]
        let firstBlock = length >= blockSize ? tokenBlockHash(previousHash: "", tokens: tokens[..<blockSize]) : nil
        for saved in try index.listConversations(model: fingerprint, firstBlockHashes: firstBlock.map { [$0] })
        where saved.tokenCount >= length {
            guard let savedTokens = try index.conversationTokens(named: saved.name), savedTokens.starts(with: start)
            else { continue }
            if !savedTokens.starts(with: tokens), !tokens.starts(with: savedTokens) { return true }
        }
        return false
    }

    /// Finds the end of the system prompt and the tools in the conversations that `tokens` continues, when it is below `length`, to keep it when they are replaced.
    ///
    /// New conversations start from this point, and an entry that was read from the SSD no longer holds it. The other points of earlier turns go, so their number does not grow with each turn.
    private func startPoint(
        of tokens: [Int], blocks: [BlockRef], before length: Int
    ) throws -> (ref: PointRef, bytes: Int)? {
        var start: (ref: PointRef, bytes: Int)?
        for earlier in try index.listConversations(model: fingerprint) where earlier.tokenCount <= tokens.count {
            guard let point = earlier.points.first(where: { $0.isStableStart == true }),
                point.length < start?.ref.length ?? length,
                earlier.blocks.first?.layout == blocks.first?.layout,
                let block = blocks.first(where: { $0.start < point.length && point.length <= $0.end }),
                FileManager.default.fileExists(atPath: pointURL(point).path),
                let earlierTokens = try index.conversationTokens(named: earlier.name),
                tokens.starts(with: earlierTokens)
            else { continue }
            let ref = PointRef(
                id: point.id, length: point.length, blockHash: block.hash,
                hasDrafter: point.hasDrafter, stateKind: point.stateKind, isStableStart: true)
            start = (ref: ref, bytes: try index.bytesForPoint(id: point.id))
        }
        return start
    }

    /// Writes one fixed-size (or tail) attention block file containing token-segmentable layers
    /// and optional drafter attention rows for `block.start..<block.end`.
    private func writeBlock(
        _ entry: PromptCache.Entry, block: BlockRef, drafter: PromptCache.Drafter?, to url: URL
    ) throws {
        var arrays: [String: MLXArray] = [:]
        var metadata: [String: String] = [:]
        for (index, layer) in entry.layers.enumerated() where !entry.snapshotLayers.contains(index) {
            for (part, array) in layer.state.enumerated() {
                arrays["\(index).\(part)"] = array[.ellipsis, block.start..<block.end, 0...]
            }
            metadata["\(index)"] = try String(decoding: JSONEncoder().encode(layer.metaState), as: UTF8.self)
        }
        if let drafter {
            let rowStart = max(block.start - 1, 0)
            let rowEnd = block.end - 1
            if rowEnd > rowStart {
                for (index, layer) in drafter.layers.enumerated() {
                    for (part, array) in layer.state.enumerated() {
                        arrays["d.\(index).\(part)"] = array[.ellipsis, rowStart..<rowEnd, 0...]
                    }
                    metadata["d.\(index)"] = try String(
                        decoding: JSONEncoder().encode(layer.metaState), as: UTF8.self)
                }
            }
        }
        try saveArrays(arrays, metadata, url)
    }

    /// Writes the copies of non-trimmable layers, the MTP drafter boundary stream with the window of its
    /// layers when they keep only that, and persistent target state (such as VLM M-RoPE deltas) at `snapshot`.
    private func writePoint(
        _ snapshot: PromptCache.Snapshot, boundary: MLXArray?, window: [any KVCache]?,
        stateArrays: [String: MLXArray]?, to url: URL
    ) throws {
        var arrays: [String: MLXArray] = [:]
        var metadata: [String: String] = [:]
        for (index, copy) in snapshot.layers {
            for (part, array) in copy.state.enumerated() { arrays["\(index).\(part)"] = array }
            metadata["\(index)"] = try String(decoding: JSONEncoder().encode(copy.metaState), as: UTF8.self)
        }
        if let boundary { arrays["d.boundary"] = boundary }
        for (index, layer) in (window ?? []).enumerated() {
            for (part, array) in layer.state.enumerated() { arrays["d.\(index).\(part)"] = array }
            metadata["d.\(index)"] = try String(decoding: JSONEncoder().encode(layer.metaState), as: UTF8.self)
        }
        for (key, value) in stateArrays ?? [:] {
            arrays["s.\(key)"] = value
        }
        try saveArrays(arrays, metadata, url)
    }

    /// Logs the first state of this model that cannot be stored.
    private func reportUnstorableState(_ error: Error) {
        guard !reportedUnstorableState else { return }
        reportedUnstorableState = true
        log("the disk cache cannot store the model's state, so entries end before it: \(error.localizedDescription)")
    }

    /// Saves arrays under a temporary name, sets 0600 permissions, calls `fsync` on the file before
    /// atomic rename so power loss cannot leave a final filename with partial bytes.
    static func save(
        arrays: [String: MLXArray], metadata: [String: String], to url: URL, cipher: DiskCacheCipher? = nil
    ) throws {
        let temporary = url.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).safetensors")
        if let cipher {
            do {
                try SealedArrayFile.write(
                    arrays: arrays, metadata: metadata, to: temporary, finally: url, cipher: cipher)
            } catch {
                try? FileManager.default.removeItem(at: temporary)
                throw error
            }
        } else {
            try MLX.save(arrays: arrays, metadata: metadata, url: temporary)
        }
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: temporary.path)
        let descriptor = Darwin.open(temporary.path, O_RDONLY)
        if descriptor >= 0 {
            defer { Darwin.close(descriptor) }
            if Darwin.fsync(descriptor) != 0 {
                try? FileManager.default.removeItem(at: temporary)
                throw DiskCacheError(message: "fsync failed for \(url.lastPathComponent): errno \(errno)")
            }
        }
        try FileManager.default.moveItem(at: temporary, to: url)
    }

    /// Restores a cache entry from disk at `length`, loading only the fixed blocks covering `0..<length`
    /// plus the point file at `length` (if any), and trimming the final block when `length` sits
    /// inside it. Updates only one `last_use` row in SQLite without rewriting any files.
    ///
    /// Plain arrays are read when they are evaluated. Encrypted ones are added to `parts` and `pointData` just before they are needed, so that the memory stays near the size of the cache here as well.
    func load(
        _ name: String, length: Int, fresh: [any KVCache], freshDrafter: [any KVCache]? = nil, snapshotLayers: [Int]
    ) throws -> PromptCache.Entry {
        guard let summary = try index.conversationSummary(named: name),
            let tokens = try index.conversationTokens(named: name),
            length > 0, length <= tokens.count
        else {
            throw DiskCacheError(message: "no disk cache conversation named \(name) at length \(length)")
        }
        let pointRef = summary.points.first { $0.length == length }
        if !snapshotLayers.isEmpty && pointRef == nil {
            throw DiskCacheError(message: "no point of the disk cache ends at \(length)")
        }

        let blocksNeeded = summary.blocks.filter { $0.start < length }
        guard let lastLoadedBlock = blocksNeeded.last, lastLoadedBlock.end >= length else {
            throw DiskCacheError(message: "incomplete block chain in disk cache for length \(length)")
        }

        var parts: [([String: MLXArray], [String: String])] = []
        var sealedParts: [SealedArrayFile] = []
        for block in blocksNeeded {
            let fileURL = blockURL(block)
            do {
                if let cipher {
                    let sealed = try SealedArrayFile(url: fileURL, cipher: cipher)
                    sealedParts.append(sealed)
                    parts.append(([:], sealed.metadata))
                } else {
                    parts.append(try loadArraysAndMetadata(url: fileURL))
                }
                pendingStats.withLockedValue { $0.segmentBytesRead += Self.fileSize(at: fileURL) }
            } catch {
                throw DiskCacheError(
                    message: "could not load block \(fileURL.lastPathComponent): \(error)",
                    damagedFileURL: fileURL)
            }
        }

        var pointData: ([String: MLXArray], [String: String])?
        var sealedPoint: SealedArrayFile?
        if let pointRef {
            let fileURL = pointURL(pointRef)
            do {
                if let cipher {
                    let sealed = try SealedArrayFile(url: fileURL, cipher: cipher)
                    sealedPoint = sealed
                    pointData = ([:], sealed.metadata)
                } else {
                    pointData = try loadArraysAndMetadata(url: fileURL)
                }
                pendingStats.withLockedValue { $0.pointBytesRead += Self.fileSize(at: fileURL) }
            } catch {
                throw DiskCacheError(
                    message: "could not load point \(fileURL.lastPathComponent): \(error)",
                    damagedFileURL: fileURL)
            }
        }

        /// Decrypts the arrays of `file` under `prefix`, and names the file in the error when it is damaged.
        func decrypted(_ file: SealedArrayFile, _ prefix: String) throws -> [String: MLXArray] {
            do {
                return try file.arrays(prefix: prefix)
            } catch {
                throw DiskCacheError(
                    message: "could not decrypt \(file.url.lastPathComponent): \(error)", damagedFileURL: file.url)
            }
        }
        /// Adds the encrypted arrays under `prefix` of all blocks.
        func fetchFromBlocks(_ prefix: String) throws {
            for (index, file) in sealedParts.enumerated() {
                parts[index].0.merge(try decrypted(file, prefix)) { _, new in new }
            }
        }
        /// Adds the encrypted arrays under `prefix` of the point.
        func fetchFromPoint(_ prefix: String) throws {
            guard let sealedPoint else { return }
            pointData?.0.merge(try decrypted(sealedPoint, prefix)) { _, new in new }
        }

        let excessTokens = lastLoadedBlock.end - length
        let blockSpans = blocksNeeded.map { $0.end - $0.start }
        var layers: [any KVCache] = []
        layers.reserveCapacity(fresh.count)
        for index in fresh.indices {
            if snapshotLayers.contains(index) {
                try fetchFromPoint("\(index).")
                guard let currentPointData = pointData else {
                    throw DiskCacheError(message: "missing point data for non-trimmable layer \(index)")
                }
                let prefix = "\(index)"
                let (state, metaState) = try DiskCache.part(currentPointData, prefix: prefix)
                eval(state)
                for partIndex in state.indices {
                    pointData?.0.removeValue(forKey: "\(prefix).\(partIndex)")
                }
                layers.append(try type(of: fresh[index]).restore(state: state, metaState: metaState))
            } else {
                let prefix = "\(index)"
                try fetchFromBlocks(prefix + ".")
                let (state, metaState) = try DiskCache.joined(parts, prefix: prefix, spans: blockSpans)
                // Materialize each layer's joined buffer and release its block slices before moving
                // to the next layer so peak memory stays near 1x cache size instead of 2x.
                eval(state)
                for partIndex in state.indices {
                    let key = "\(prefix).\(partIndex)"
                    for blockIndex in parts.indices {
                        parts[blockIndex].0.removeValue(forKey: key)
                    }
                }
                let restored = try type(of: fresh[index]).restore(state: state, metaState: metaState)
                if excessTokens > 0 {
                    restored.trim(excessTokens)
                }
                layers.append(restored)
            }
        }

        var drafter: PromptCache.Drafter?
        if freshDrafter != nil { try fetchFromPoint("d.") }
        if let freshDrafter, let currentPointData = pointData, let boundary = currentPointData.0["d.boundary"],
            currentPointData.1["d.0"] != nil
        {
            do {
                let window = try freshDrafter.enumerated().map { index, layer in
                    let (state, metaState) = try DiskCache.part(currentPointData, prefix: "d.\(index)")
                    return try type(of: layer).restore(state: state, metaState: metaState)
                }
                eval(window.flatMap { $0.innerState() } + [boundary])
                let track = PromptCache.Drafter(layers: window)
                track.boundaries[length] = boundary
                track.keepWindow(at: length)
                drafter = track.heldTokens == length - 1 ? track : nil
            } catch {
                log("could not read the draft model's cache from disk: \(error)")
            }
        } else if let freshDrafter, blocksNeeded.allSatisfy(\.hasDrafter),
            let boundary = pointData?.0["d.boundary"]
        {
            do {
                let drafterBlockIndices = blocksNeeded.indices.filter {
                    let block = blocksNeeded[$0]
                    return (block.end - 1 - max(block.start - 1, 0)) > 0
                }
                let drafterSpans = drafterBlockIndices.map {
                    let block = blocksNeeded[$0]
                    return block.end - 1 - max(block.start - 1, 0)
                }
                var drafterLayers: [any KVCache] = []
                drafterLayers.reserveCapacity(freshDrafter.count)
                for layerIndex in freshDrafter.indices {
                    let prefix = "d.\(layerIndex)"
                    try fetchFromBlocks(prefix + ".")
                    let drafterSegments = drafterBlockIndices.map { parts[$0] }
                    let (state, metaState) = try DiskCache.joined(
                        drafterSegments, prefix: prefix, spans: drafterSpans)
                    eval(state)
                    for partIndex in state.indices {
                        let key = "\(prefix).\(partIndex)"
                        for blockIndex in drafterBlockIndices {
                            parts[blockIndex].0.removeValue(forKey: key)
                        }
                    }
                    let restored = try type(of: freshDrafter[layerIndex]).restore(state: state, metaState: metaState)
                    if excessTokens > 0 {
                        restored.trim(excessTokens)
                    }
                    drafterLayers.append(restored)
                }
                let track = PromptCache.Drafter(layers: drafterLayers)
                eval(boundary)
                track.boundaries[length] = boundary
                drafter = track.heldTokens == length - 1 ? track : nil
            } catch let error as DiskCacheError where error.damagedFileURL != nil {
                // The file stays damaged otherwise, because a later write does not replace a file that exists.
                throw error
            } catch {
                log("could not read the MTP head's cache from disk: \(error)")
            }
        }
        parts.removeAll()

        try fetchFromPoint("s.")
        var restoredStateArrays: [String: MLXArray] = [:]
        for (key, value) in pointData?.0 ?? [:] where key.hasPrefix("s.") {
            restoredStateArrays[String(key.dropFirst(2))] = value
        }
        if !restoredStateArrays.isEmpty {
            eval(Array(restoredStateArrays.values))
        }
        pointData = nil

        let entry = PromptCache.Entry(layers: layers)
        entry.tokens = Array(tokens[..<length])
        entry.writtenBlocks = blocksNeeded.filter { $0.end <= length }
        if !restoredStateArrays.isEmpty {
            entry.states[length] = LMOutput.State(serializedArrays: restoredStateArrays)
        }
        entry.takeSnapshot()
        entry.drafter = drafter
        // Cache hit updates one index row only (zero safetensors or JSON file writes).
        try? index.touchConversation(name: name, model: fingerprint, lastUse: Date().timeIntervalSince1970)
        return entry
    }

    /// The arrays and metadata that one block or point holds for the layer stored under `prefix`.
    static func part(_ segment: ([String: MLXArray], [String: String]), prefix: String) throws -> (
        [MLXArray], [String]
    ) {
        let count = segment.0.keys.filter { $0.hasPrefix(prefix + ".") && Int($0.dropFirst(prefix.count + 1)) != nil }
            .count
        let state = try (0..<count).map { part in
            guard let array = segment.0["\(prefix).\(part)"] else {
                throw DiskCacheError(message: "a block of the disk cache lacks part \(part) of layer \(prefix)")
            }
            return array
        }
        let metaState = try JSONDecoder().decode([String].self, from: Data((segment.1[prefix] ?? "[]").utf8))
        return (state, metaState)
    }

    /// Joins `prefix` layer arrays across `segments` along the second-to-last (token) axis.
    static func joined(
        _ segments: [([String: MLXArray], [String: String])], prefix: String, spans: [Int]? = nil
    ) throws -> ([MLXArray], [String]) {
        let pieces = try segments.map { try part($0, prefix: prefix) }
        guard let first = pieces.first,
            pieces.allSatisfy({ $0.0.count == first.0.count && $0.1 == first.1 })
        else { throw DiskCacheError(message: "the blocks of layer \(prefix) on the SSD do not match") }
        let state = try (0..<first.0.count).map { part in
            let arrays = pieces.map { $0.0[part] }
            let reference = arrays[0]
            let axis = reference.ndim - 2
            for (index, array) in arrays.enumerated() {
                let sameLayout =
                    axis >= 0 && array.ndim == reference.ndim && array.dtype == reference.dtype
                    && (0..<array.ndim).allSatisfy { $0 == axis || array.dim($0) == reference.dim($0) }
                guard sameLayout, spans.map({ array.dim(axis) == $0[index] }) ?? true else {
                    throw DiskCacheError(
                        message: "part \(part) of layer \(prefix) in block \(index) on the SSD has shape "
                            + "\(array.shape) \(array.dtype), which does not fit its record")
                }
            }
            return arrays.count == 1 ? reference : concatenated(arrays, axis: axis)
        }
        return (state, first.1)
    }

    /// Removes a damaged conversation and every other conversation referencing `damagedFileURL`.
    func invalidate(recordNamed name: String, damagedFileURL: URL?) {
        let damagedFileName = damagedFileURL?.lastPathComponent
        if let damagedFileURL {
            try? FileManager.default.removeItem(at: damagedFileURL)
        }
        let summaries = (try? index.listConversations(model: fingerprint)) ?? []
        for summary in summaries {
            let matchesName = summary.name == name
            let usesDamaged =
                damagedFileName.map { damaged in
                    summary.blocks.contains { $0.fileName == damaged }
                        || summary.points.contains { $0.fileName == damaged }
                } ?? false
            if matchesName || usesDamaged {
                try? removeConversationAndReleaseRefs(summary)
            }
        }
        trim()
    }

    /// Deletes one conversation row and decrements all of its block/point reference counts,
    /// removing unreferenced files on disk after committing the transaction.
    private func removeConversationAndReleaseRefs(_ summary: DiskCacheIndex.ConversationSummary) throws {
        var filesToDelete: [URL] = []
        try index.inTransaction {
            for block in summary.blocks {
                if let removed = try index.releaseBlockReference(hash: block.hash) {
                    filesToDelete.append(
                        root.appendingPathComponent(removed.model)
                            .appendingPathComponent("blocks").appendingPathComponent(removed.file))
                }
            }
            for point in summary.points {
                if let removed = try index.releasePointReference(id: point.id) {
                    filesToDelete.append(
                        root.appendingPathComponent(removed.model)
                            .appendingPathComponent("points").appendingPathComponent(removed.file))
                }
            }
            try index.deleteConversation(name: summary.name)
        }
        for url in filesToDelete {
            try? FileManager.default.removeItem(at: url)
        }
    }

    /// Changes the shared byte budget, and removes the oldest files that no longer fit.
    func changeLimit(to limit: Int) {
        self.limit = limit
        trim()
    }

    /// Enforces the shared byte budget across all models using SQLite's running byte total and
    /// cross-model LRU order without walking model folders after writes.
    ///
    /// Untracked legacy/orphaned folders go first, then unshared middle point files (keeping each
    /// chain's first point and newest `keptRecentPoints`), then whole conversations across all models
    /// oldest-first. Shared blocks and points stay on disk until their last referencing conversation leaves.
    func trim() {
        let manager = FileManager.default
        let trackedModels = Set((try? index.allModels()) ?? [fingerprint])
        var untrackedFolders: [(url: URL, bytes: Int)] = []
        var untrackedBytes = 0
        if let children = try? manager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) {
            for child in children {
                var isDirectory: ObjCBool = false
                guard manager.fileExists(atPath: child.path, isDirectory: &isDirectory), isDirectory.boolValue else {
                    continue
                }
                let name = child.lastPathComponent
                if name != fingerprint && !trackedModels.contains(name) {
                    let bytes = Self.size(of: child)
                    untrackedFolders.append((url: child, bytes: bytes))
                    untrackedBytes += bytes
                }
            }
        }

        var total = ((try? index.totalTrackedBytes()) ?? 0) + untrackedBytes
        guard total > limit else { return }

        // Drop untracked dormant folders (such as leftovers from older formats) before live caches.
        for folder in untrackedFolders {
            guard total > limit else { return }
            if (try? manager.removeItem(at: folder.url)) != nil {
                total -= folder.bytes
            }
        }
        guard total > limit else { return }

        // Drop unshared middle point files in this model's conversations before evicting whole entries.
        total = dropMiddlePoints(over: total)
        guard total > limit else { return }

        // Evict oldest conversations across ALL models in one SQLite query ordered by last_use ASC.
        let allConversations = (try? index.listConversations(model: nil)) ?? []
        for summary in allConversations {
            guard total > limit else { break }
            var freedFiles: [(url: URL, bytes: Int)] = []
            do {
                try index.inTransaction {
                    for block in summary.blocks {
                        if let removed = try index.releaseBlockReference(hash: block.hash) {
                            freedFiles.append(
                                (
                                    url: root.appendingPathComponent(removed.model)
                                        .appendingPathComponent("blocks").appendingPathComponent(removed.file),
                                    bytes: removed.bytes
                                ))
                        }
                    }
                    for point in summary.points {
                        if let removed = try index.releasePointReference(id: point.id) {
                            freedFiles.append(
                                (
                                    url: root.appendingPathComponent(removed.model)
                                        .appendingPathComponent("points").appendingPathComponent(removed.file),
                                    bytes: removed.bytes
                                ))
                        }
                    }
                    try index.deleteConversation(name: summary.name)
                }
                for item in freedFiles {
                    try? manager.removeItem(at: item.url)
                    total -= item.bytes
                }
                if summary.model != fingerprint, (try? index.removeModelIfEmpty(summary.model)) == true {
                    try? manager.removeItem(at: root.appendingPathComponent(summary.model))
                }
            } catch {
                log("disk trim failed for conversation \(summary.name): \(error)", category: .cache)
            }
        }
    }

    /// Drops unshared middle point files from this model's conversations oldest-first, keeping each
    /// chain's first point and newest `keptRecentPoints`.
    private func dropMiddlePoints(over initialTotal: Int) -> Int {
        var total = initialTotal
        let conversations = (try? index.listConversations(model: fingerprint)) ?? []
        for summary in conversations {
            guard total > limit else { break }
            let sortedPoints = summary.points.sorted { $0.length < $1.length }
            guard sortedPoints.count > Self.keptRecentPoints + 1 else { continue }
            var remainingPoints = sortedPoints
            var removedFiles: [URL] = []
            var changed = false
            for point in sortedPoints.dropFirst().dropLast(Self.keptRecentPoints) {
                guard total > limit else { break }
                guard ((try? index.pointRefcount(id: point.id)) ?? 0) == 1 else { continue }
                do {
                    try index.inTransaction {
                        if let removed = try index.releasePointReference(id: point.id) {
                            removedFiles.append(
                                root.appendingPathComponent(removed.model)
                                    .appendingPathComponent("points").appendingPathComponent(removed.file))
                            total -= removed.bytes
                        }
                        remainingPoints.removeAll { $0.id == point.id }
                        try index.updateConversationPoints(name: summary.name, points: remainingPoints)
                    }
                    changed = true
                } catch {
                    break
                }
            }
            if changed {
                for url in removedFiles {
                    try? FileManager.default.removeItem(at: url)
                }
            }
        }
        return total
    }

    /// Counts regular file bytes under `folder` (used for `oiu cache list` and legacy folder sizing).
    public static func size(of folder: URL) -> Int {
        CacheDirectorySupport.directorySize(of: folder)
    }
}
