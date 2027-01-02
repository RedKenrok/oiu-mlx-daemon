import Foundation
import MLX
import MLXLMCommon
import OIUConfig
import OIUPrompt
import OIUProtocol

/// Keeps the model's work on earlier prompts, so a request reads only the part it does not share with one of them.
///
/// A coding agent sends the whole conversation on every step, and each step
/// repeats the previous one plus a few new messages. An entry holds the cache of
/// one token sequence. A new request reuses the entry that shares the longest
/// start with its tokens. The match is by tokens alone, so it needs no session
/// state from the client, and reuse is correct for any model and any template.
///
/// Layers differ in how far back they can go. An attention layer keeps one entry
/// per token and can be cut back to any earlier length. A recurrent layer (such as
/// Gated DeltaNet in Qwen3.5) or a sliding-window layer only describes the end of
/// what it has read. For those layers the entry keeps snapshots: copies taken at
/// chosen positions while the prompt is read. The cache can then resume at a
/// snapshot, and only there. A model with attention layers only needs no
/// snapshots and can resume at any length. One layer can also combine both kinds,
/// such as attention keys and convolution states. Its snapshot then copies only the
/// part that cannot be cut back.
///
/// Only one request runs at a time, and the cache lives inside `EngineActor` on the MLX serial
/// executor, so the compiler enforces single-owner access without a lock.
public final class PromptCache {
    /// Copies of the layers that cannot be cut back, taken after `length` tokens.
    struct Snapshot {
        let length: Int
        /// The copied layers, by layer index.
        let layers: [Int: any KVCache]
        let bytes: Int
    }

    /// The cache of the checkpoint's MTP head (multi-token prediction), which drafts the next
    /// token. The head reads each token together with the target model's streams for the token
    /// before it. So after `length` tokens of the entry, its layers hold `length - 1` tokens,
    /// and the next request needs the streams of the token at `length - 1` to continue.
    final class Drafter {
        /// The head's own cache layers. They can all be cut back, unless they keep only a window of the newest tokens.
        var layers: [any KVCache]
        /// The target's streams of the last token, by the entry length they end at. The head can
        /// only continue at these lengths, so they are kept at the entry's snapshot points.
        var boundaries: [Int: MLXArray] = [:]
        /// Copies of layers that keep only a window, by the entry length they end at. Such layers cannot be cut back to an earlier snapshot point.
        var windows: [Int: [any KVCache]] = [:]
        /// The bytes of the target's streams per prompt token, once a prefill has measured them.
        /// The prefill sizes the groups of tokens the head reads at once from it.
        var streamBytesPerToken: Int?

        init(layers: [any KVCache]) {
            self.layers = layers
        }

        /// Whether a layer keeps only a window of the newest tokens.
        var keepsOnlyWindow: Bool {
            !layers.allSatisfy(Entry.canGoBackToAnyLength)
        }

        /// The bytes of one full window of all layers, or 0 when the layers keep every token.
        var windowBytes: Int {
            guard keepsOnlyWindow else { return 0 }
            return layers.reduce(0) { total, layer in
                let rows = layer.state.first?.dim(-2) ?? 0
                guard rows > 0 else { return total }
                return total + Entry.logicalBytes(of: layer) / rows * (layer.maxSize ?? rows)
            }
        }

        /// Copies the window at the snapshot point `length`, where the layers end now.
        func keepWindow(at length: Int) {
            guard keepsOnlyWindow, boundaries[length] != nil else { return }
            let copies = layers.map { $0.copy() }
            // A lazy copy would keep the buffers of the live layers.
            eval(copies.flatMap { $0.innerState() })
            windows[length] = copies
        }

        /// Drops what the head keeps for other lengths.
        func keep(at lengths: Set<Int>) {
            boundaries = boundaries.filter { lengths.contains($0.key) }
            windows = windows.filter { lengths.contains($0.key) }
        }

        /// Every array the head keeps.
        var arrays: [MLXArray] {
            (layers + windows.values.joined()).flatMap(Entry.backingArrays) + Array(boundaries.values)
        }

        /// The tokens the head's layers hold.
        var heldTokens: Int {
            layers.map { Entry.heldTokens($0) }.min() ?? 0
        }

        var bytes: Int {
            var seen = Set<Entry.BufferIdentity>()
            var total = 0
            for array in arrays { total += Entry.uniqueBytes(of: array, seen: &seen) }
            return total
        }

        /// Returns the head to the entry length `length`, or returns false when it cannot
        /// continue there because the streams at that length were not kept.
        func restore(to length: Int) -> Bool {
            boundaries = boundaries.filter { $0.key <= length }
            windows = windows.filter { $0.key <= length }
            guard length > 0, boundaries[length] != nil else { return false }
            let canCutBack = layers.allSatisfy { layer in
                let surplus = Entry.heldTokens(layer) - (length - 1)
                return surplus >= 0 && surplus <= layer.maxTrimCount
            }
            if canCutBack {
                for layer in layers { layer.trim(Entry.heldTokens(layer) - (length - 1)) }
                return true
            }
            // The window stays unchanged, so the head can return to it again.
            guard let window = windows[length] else { return false }
            layers = window.map { $0.copy() }
            return heldTokens == length - 1
        }

        /// A copy that continues at `length`, or nil when it cannot continue there.
        func branch(at length: Int) -> Drafter? {
            let copy = Drafter(layers: layers.map { $0.copy() })
            copy.boundaries = boundaries
            copy.windows = windows
            guard copy.restore(to: length) else { return nil }
            // Copied again for the same reason as in `Entry.branch(at:)`. At length 1 no rows are left.
            if length > 1 { copy.layers = copy.layers.map { $0.copy() } }
            return copy
        }
    }

    /// The cache of one token sequence that the model has read.
    final class Entry {
        /// The tokens the cache holds. The live layers may hold more positions
        /// after them, such as the generated answer, which a reuse cuts off.
        var tokens: [Int] = []
        var layers: [any KVCache]
        /// Ascending by length.
        var snapshots: [Snapshot] = []
        /// The indices of the layers that a snapshot must copy.
        let snapshotLayers: [Int]
        /// Where the next request of the same conversation is expected to start
        /// reading: the end of the last message, before the generation prompt.
        var resumeLength = 0
        var lastUse = 0
        /// The client's prompt_cache_key, used to prefer entries of the same
        /// conversation when two entries share as much of a prompt.
        var key: String?
        /// The fixed blocks of this entry's tokens that are already written to the SSD.
        var writtenBlocks: [DiskCache.BlockRef] = []
        /// Preferred snapshot lengths to persist as SSD point files (stableStart, lastQueryEnd, resumeLength).
        /// When nil, all snapshots are persisted (used by direct cache unit tests).
        var persistentPointLengths: Set<Int>? = nil
        /// The end of the system prompt and the tools, when the prompt has one.
        var stableStart: Int?
        /// Whether a second conversation has continued from `stableStart`.
        var stableStartIsShared = false
        /// The MTP head's cache, or nil when the model drafts without one or the head cannot
        /// continue this entry. Without it, the next request drafts only copies.
        var drafter: Drafter?
        /// Persistent target-model state (such as VLM M-RoPE position deltas) keyed by snapshot length.
        var states: [Int: LMOutput.State] = [:]
        #if !OIU_REQUIRED_PATCHES_ONLY
            /// Persistent context-copy trigram index kept across turns so long prompts are extended
            /// incrementally rather than rebuilt on every request.
            var copyProposer: ContextCopyProposer?
        #endif

        init(layers: [any KVCache]) {
            self.layers = layers
            // A layer whose parts can all go back to any length needs no copy.
            // Every other layer needs a copy to go back at all.
            snapshotLayers = layers.indices.filter { index in
                !Entry.parts(of: layers[index]).allSatisfy(Entry.canGoBackToAnyLength)
            }
        }

        /// The caches a layer consists of: the children of a `CacheList`, or else the layer itself.
        static func parts(of layer: any KVCache) -> [any KVCache] {
            guard let list = layer as? CacheList else { return [layer] }
            var parts: [any KVCache] = []
            list.mapChildren { child in
                parts.append(child)
                return child
            }
            return parts
        }

        /// Whether a cache keeps its whole history. A sliding window or a convolution state reports
        /// that it can be trimmed, but only by the few positions it still holds, so the question is
        /// asked for more positions than any prompt has.
        static func canGoBackToAnyLength(_ cache: any KVCache) -> Bool {
            cache.isTrimmable && cache.maxSize == nil && cache.isTrimmable(after: 1 << 40)
        }

        /// A copy of `layer` for a snapshot. In a layer that combines both kinds of parts, an empty
        /// cache takes the place of each part that can be cut back. A copy of that part would share
        /// its buffer, and MLX would then copy the whole history at the next token.
        static func snapshotCopy(of layer: any KVCache) -> any KVCache {
            let copy = layer.copy()
            (copy as? CacheList)?.mapChildren { canGoBackToAnyLength($0) ? KVCacheSimple() : $0 }
            return copy
        }

        /// `layer` after `length` tokens: the parts that `saved` holds come from there, and the other
        /// parts of `layer` are cut back. `saved` stays unchanged, so it can be used again.
        static func restored(_ layer: any KVCache, from saved: any KVCache, length: Int) -> any KVCache {
            guard let list = layer as? CacheList else { return saved.copy() }
            var savedParts = parts(of: saved.copy())[...]
            list.mapChildren { child in
                let savedPart = savedParts.removeFirst()
                guard canGoBackToAnyLength(child) else { return savedPart }
                child.trim(child.offset - length)
                return child
            }
            return list
        }

        /// Copies the layers that cannot be cut back, at the current end of `tokens`.
        /// A model whose layers can all be cut back gets a snapshot without copies,
        /// which only marks the length as a point where the disk cache cuts segments.
        func takeSnapshot() {
            var copies: [Int: any KVCache] = [:]
            for index in snapshotLayers { copies[index] = Entry.snapshotCopy(of: layers[index]) }
            snapshots.append(
                Snapshot(
                    length: tokens.count, layers: copies, bytes: copies.values.reduce(0) { $0 + Entry.bytes(of: $1) }))
        }

        /// Asks the layers to keep their state at `points` while they read on from `position`.
        func keepStates(at points: [Int], after position: Int) {
            #if !OIU_REQUIRED_PATCHES_ONLY
                for index in snapshotLayers {
                    (layers[index] as? MambaCache)?.keepStates(after: points.map { $0 - position })
                }
            #endif
        }

        /// Adds the snapshots at the `points` that all layers have passed, from the states that the layers kept. Returns the last of those points.
        @discardableResult
        func takeSnapshots(at points: [Int]) -> Int? {
            #if !OIU_REQUIRED_PATCHES_ONLY
                guard !points.isEmpty else { return nil }
                let kept = snapshotLayers.map { ($0, (layers[$0] as? MambaCache)?.takeKeptStates() ?? []) }
                // An interrupted part ends before some of the points.
                let points = points.prefix(kept.map(\.1.count).min() ?? 0)
                let copies = points.indices.map { place in
                    Dictionary(uniqueKeysWithValues: kept.map { ($0.0, $0.1[place] as any KVCache) })
                }
                // The states are lazy, and would keep the inputs of the pass in memory.
                eval(copies.flatMap { $0.values.flatMap { $0.innerState() } })
                for (length, layers) in zip(points, copies) {
                    snapshots.append(
                        Snapshot(
                            length: length, layers: layers, bytes: layers.values.reduce(0) { $0 + Entry.bytes(of: $1) })
                    )
                }
                return points.last
            #else
                return nil
            #endif
        }

        /// Identifies one underlying MLX memory buffer so views sharing the same backing storage
        /// (such as a snapshot taken with `a[.ellipsis]`) are counted once instead of twice.
        enum BufferIdentity: Hashable {
            case address(UInt, Int)
            case object(ObjectIdentifier)
        }

        /// Returns `array.nbytes` the first time its underlying backing buffer is seen, or 0 if
        /// another array sharing the same buffer was already counted in `seen`.
        static func uniqueBytes(of array: MLXArray, seen: inout Set<BufferIdentity>) -> Int {
            let byteCount = array.nbytes
            guard byteCount > 0 else { return 0 }
            let identity: BufferIdentity
            let rawData = array.asData(access: .noCopy).data
            if let address = rawData.withUnsafeBytes({ $0.baseAddress }) {
                identity = .address(UInt(bitPattern: address), byteCount)
            } else {
                identity = .object(ObjectIdentifier(array))
            }
            return seen.insert(identity).inserted ? byteCount : 0
        }

        /// Total unique resident bytes held by this entry across live layers, snapshots, saved
        /// target states, and the MTP drafter. Counts each backing MLX buffer once (including step
        /// padding in `KVCacheSimple` and `QuantizedKVCache`) so shared snapshot views are not
        /// counted twice.
        var bytes: Int {
            var seen = Set<BufferIdentity>()
            var total = 0
            for layer in layers {
                for array in Entry.backingArrays(of: layer) {
                    total += Entry.uniqueBytes(of: array, seen: &seen)
                }
            }
            for snapshot in snapshots {
                for layer in snapshot.layers.values {
                    for array in Entry.backingArrays(of: layer) {
                        total += Entry.uniqueBytes(of: array, seen: &seen)
                    }
                }
            }
            for state in states.values {
                if let serialized = try? state.serializedArrays() {
                    for array in serialized.values {
                        total += Entry.uniqueBytes(of: array, seen: &seen)
                    }
                }
            }
            for array in drafter?.arrays ?? [] { total += Entry.uniqueBytes(of: array, seen: &seen) }
            return total
        }

        /// Computes every array the entry holds that is still lazy.
        ///
        /// An array that MLX has not computed yet keeps its whole graph alive, inputs
        /// included. After an MTP verify step, the rewound recurrent state is such an
        /// array: one row taken out of the step's stacked checkpoints. When the answer
        /// ends right after that rewind, nothing computes it, and the entry then holds
        /// every checkpoint of the step and the step's work, about 2 GB for Qwen3.8,
        /// without its arrays reporting it. Computing it keeps only the row.
        ///
        /// The snapshots and the model state at each point can hold lazy arrays in the same way,
        /// so they are computed too. A state with a value that is not an array has nothing for MLX
        /// to compute, and the disk cache does not store it.
        func materialize() {
            var arrays = layers.flatMap { $0.innerState() }
            arrays += snapshots.flatMap { snapshot in snapshot.layers.values.flatMap { $0.innerState() } }
            arrays += states.values.compactMap { try? $0.serializedArrays() }.flatMap(\.values)
            arrays += drafter?.arrays ?? []
            eval(arrays)
        }

        /// The backing arrays a layer holds in memory, falling back to its logical `state` for
        /// cache implementations that do not override `innerState()`.
        static func backingArrays(of layer: any KVCache) -> [MLXArray] {
            let inner = layer.innerState()
            return inner.isEmpty ? layer.state : inner
        }

        /// The resident bytes of the backing buffers a layer holds (including step padding).
        static func bytes(of layer: any KVCache) -> Int {
            var seen = Set<BufferIdentity>()
            var total = 0
            for array in backingArrays(of: layer) {
                total += uniqueBytes(of: array, seen: &seen)
            }
            return total
        }

        /// The logical bytes of the populated token slice a layer exposes via `state`, used for
        /// per-token growth rates without distortion from step padding on short prompts.
        static func logicalBytes(of layer: any KVCache) -> Int {
            layer.state.reduce(0) { $0 + $1.nbytes }
        }

        /// The tokens a layer that is cut back without snapshots holds.
        ///
        /// A `CacheList`, which Qwen4 uses for its attention keys and indexer keys,
        /// reports an offset of 0 because its children hold the lengths. Trimming by
        /// that offset would ask for a negative trim, and the cache would grow instead
        /// of going back. These layers keep their whole history, so the positions they
        /// can trim are the positions they hold.
        static func heldTokens(_ layer: any KVCache) -> Int {
            layer is CacheList ? layer.maxTrimCount : layer.offset
        }

        /// The token positions that this entry keeps in memory. After an answer, the layers also hold the answer, which `tokens` leaves out.
        var heldPositions: Int {
            layers.flatMap(Entry.parts).filter(Entry.canGoBackToAnyLength).map { Entry.heldTokens($0) }
                .reduce(tokens.count, max)
        }

        /// The lengths this entry can go back to, or nil when it can go back to any length.
        ///
        /// Layers that can all be cut back go back to any length, but a model that carries state
        /// (such as the position offset after an image) also needs its state at that length. The
        /// entry only keeps the state at its points, so it can then go back to those points only.
        var restorableLengths: [Int]? {
            guard snapshotLayers.isEmpty else { return snapshots.map(\.length) }
            return states.isEmpty ? nil : states.keys.sorted()
        }

        /// Returns every layer to the state after `length` tokens. `length` must be
        /// a snapshot length, or any length when no layer needs a snapshot.
        func restore(to length: Int) {
            if let snapshot = snapshots.last(where: { $0.length == length }) {
                // The snapshot keeps its own copy, so it can be restored again later.
                for (index, layer) in snapshot.layers {
                    layers[index] = Entry.restored(layers[index], from: layer, length: length)
                }
            }
            for index in layers.indices where !snapshotLayers.contains(index) {
                layers[index].trim(Entry.heldTokens(layers[index]) - length)
            }
            tokens.removeSubrange(length...)
            snapshots.removeAll { $0.length > length }
            writtenBlocks.removeAll { $0.end > length }
            if let preferred = persistentPointLengths {
                persistentPointLengths = preferred.filter { $0 <= length }
            }
            forgetStableStart(after: length)
            states = states.filter { $0.key <= length }
            if drafter?.restore(to: length) == false { drafter = nil }
            #if !OIU_REQUIRED_PATCHES_ONLY
                copyProposer?.trim(to: length)
            #endif
        }

        /// Forgets the end of the system prompt when it lies after `length`.
        private func forgetStableStart(after length: Int) {
            guard let stableStart, stableStart > length else { return }
            self.stableStart = nil
            stableStartIsShared = false
        }

        /// Drops the snapshots at other lengths. Every snapshot of a mixed model costs
        /// a copy of its recurrent layers, and an agent conversation would otherwise
        /// keep one for every step it ever took.
        ///
        /// The state and the head's boundary at the live length always stay, even when its
        /// snapshot goes. The request that is reading the prompt continues from the live layers
        /// at that length, and a Qwen3.5 model cannot continue a cache without its position state.
        func keepSnapshots(at lengths: Set<Int>) {
            snapshots.removeAll { !lengths.contains($0.length) }
            var liveLengths = lengths
            liveLengths.insert(tokens.count)
            drafter?.keep(at: liveLengths)
            states = states.filter { liveLengths.contains($0.key) }
        }

        /// Drops snapshots outside `mandatory` except for the newest ones in `optional` (or any
        /// non-mandatory snapshot when `optional` is nil) that fit within `maxOptionalBytes`.
        func keepSnapshots(mandatory: Set<Int>, optional: Set<Int>? = nil, maxOptionalBytes: Int) {
            var keptLengths = mandatory
            var usedOptionalBytes = 0
            for snapshot in snapshots.reversed() where !mandatory.contains(snapshot.length) {
                if let optional, !optional.contains(snapshot.length) { continue }
                let bytes = snapshot.bytes + (drafter?.windows[snapshot.length] == nil ? 0 : drafter?.windowBytes ?? 0)
                guard usedOptionalBytes + bytes <= maxOptionalBytes else { continue }
                usedOptionalBytes += bytes
                keptLengths.insert(snapshot.length)
            }
            keepSnapshots(at: keptLengths)
        }

        /// A new entry that holds the first `length` tokens of this one, which stays unchanged.
        func branch(at length: Int) -> Entry {
            let snapshot = snapshots.last { $0.length == length }
            let copies: [any KVCache] = layers.indices.map { index in
                var copy = layers[index].copy()
                if let layer = snapshot?.layers[index] {
                    copy = Entry.restored(copy, from: layer, length: length)
                } else {
                    copy.trim(Entry.heldTokens(copy) - length)
                }
                // Trimming keeps the rows of the whole conversation, and the next token would then copy them all. A copy of the trimmed layer has only the rows it needs.
                return copy.copy()
            }
            let entry = Entry(layers: copies)
            entry.tokens = Array(tokens.prefix(length))
            entry.snapshots = snapshots.filter { $0.length <= length }
            entry.writtenBlocks = writtenBlocks.filter { $0.end <= length }
            entry.persistentPointLengths = persistentPointLengths?.filter { $0 <= length }
            entry.stableStart = stableStart
            entry.stableStartIsShared = stableStartIsShared
            entry.forgetStableStart(after: length)
            entry.drafter = drafter?.branch(at: length)
            entry.states = states.filter { $0.key <= length }
            #if !OIU_REQUIRED_PATCHES_ONLY
                if let existing = copyProposer {
                    let copied = existing.copy()
                    copied.trim(to: length)
                    entry.copyProposer = copied
                }
            #endif
            return entry
        }
    }

    /// What a request found in the cache (aliased to `OIUProtocol.CacheDecision`).
    public typealias Decision = CacheDecision

    /// What `lease` will choose for a prompt and how many extra bytes it will need, separating
    /// target-model growth, drafter growth, and recurrent/rotating snapshot costs.
    public struct Plan: Sendable {
        public let decision: Decision
        public let reusedTokens: Int
        public let newTokens: Int
        /// Extra bytes for a branch copy, an entry read from the SSD, or new recurrent snapshots.
        public let extraBytes: Int
        /// Combined bytes per growing token (target plus drafter), or nil before the first request.
        public let bytesPerToken: Int?
        /// Bytes per growing token in the target model's attention layers, or nil before the first request.
        public let targetBytesPerToken: Int?
        /// Bytes per growing token in the MTP drafter's layers, or nil when no drafter has run.
        public let drafterBytesPerToken: Int?
        /// Size of one snapshot of the non-trimmable layers, retained after entries leave memory.
        public let snapshotBytes: Int

        /// Creates a cache reuse and memory plan, defaulting split fields for tests.
        public init(
            decision: Decision, reusedTokens: Int, newTokens: Int, extraBytes: Int, bytesPerToken: Int?,
            targetBytesPerToken: Int? = nil, drafterBytesPerToken: Int? = nil, snapshotBytes: Int = 0
        ) {
            self.decision = decision
            self.reusedTokens = reusedTokens
            self.newTokens = newTokens
            self.extraBytes = extraBytes
            self.bytesPerToken = bytesPerToken
            self.targetBytesPerToken = targetBytesPerToken ?? bytesPerToken
            self.drafterBytesPerToken = drafterBytesPerToken
            self.snapshotBytes = snapshotBytes
        }
    }

    /// An active checkout of one cache entry for a single request. Must be completed via
    /// `PromptCache.finish(_:prefillCompleted:failure:)` or abandoned via `PromptCache.discard(_:)`.
    final class Lease {
        let entry: Entry
        /// Tokens at the start of the prompt that the entry already holds.
        let reused: Int
        let decision: Decision
        /// Whether this lease has already been finished or discarded.
        private(set) var isCompleted = false

        /// Creates an active lease for `entry`.
        init(entry: Entry, reused: Int, decision: Decision) {
            self.entry = entry
            self.reused = reused
            self.decision = decision
        }

        /// Marks the lease completed; returns false when it was already completed.
        fileprivate func markCompleted() -> Bool {
            guard !isCompleted else { return false }
            isCompleted = true
            return true
        }
    }

    /// Conservative prefill throughput before the first non-trivial prefill is observed.
    static let defaultPrefillTokensPerSecond: Double = 200.0
    /// Conservative SSD sequential read throughput before the first disk load is observed.
    static let defaultDiskReadBytesPerSecond: Double = 1.5e9
    /// Fixed open-and-join floor added to predicted SSD load times.
    static let diskLoadOverheadSeconds: Double = 0.03

    /// Bytes the entries may use, not counting the most recently used one.
    private(set) var budget: Int
    /// Where entries go when they leave memory, and where a request looks when no
    /// entry in memory shares as much of its prompt.
    private(set) var disk: DiskCache?
    private(set) var entries: [Entry] = []
    /// Entries that left memory and still have to be written to the SSD.
    private var pending: [Entry] = []
    private var clock = 0
    /// Rolling observed prompt prefill speed (tokens/s) used to compare SSD loads against memory hits.
    var prefillTokensPerSecond: Double = PromptCache.defaultPrefillTokensPerSecond
    /// Whether `prefillTokensPerSecond` has been calibrated from a real prefill yet.
    private var hasMeasuredPrefillRate = false
    /// Rolling observed SSD load speed (bytes/s) used to compare SSD loads against memory hits.
    var diskReadBytesPerSecond: Double = PromptCache.defaultDiskReadBytesPerSecond
    /// Whether `diskReadBytesPerSecond` has been calibrated from a real disk load yet.
    private var hasMeasuredDiskReadRate = false
    /// The bytes of the target's streams per prompt token that the last prefill with an MTP head
    /// measured. A new entry's head starts with it, so its first group of prompt chunks can be as
    /// large as later ones.
    var drafterStreamBytesPerToken: Int?

    /// Updates the rolling prefill throughput estimate from a non-trivial prefill segment.
    func recordPrefillRate(tokens: Int, seconds: Double) {
        guard tokens >= 64, seconds > 0.005 else { return }
        let observed = Double(tokens) / seconds
        if hasMeasuredPrefillRate {
            prefillTokensPerSecond = 0.5 * prefillTokensPerSecond + 0.5 * observed
        } else {
            prefillTokensPerSecond = observed
            hasMeasuredPrefillRate = true
        }
    }

    /// Updates the rolling SSD load throughput estimate from a non-trivial disk cache load.
    func recordDiskReadRate(bytes: Int, seconds: Double) {
        guard bytes >= 1_048_576, seconds > 0.001 else { return }
        let observed = Double(bytes) / seconds
        if hasMeasuredDiskReadRate {
            diskReadBytesPerSecond = 0.5 * diskReadBytesPerSecond + 0.5 * observed
        } else {
            diskReadBytesPerSecond = observed
            hasMeasuredDiskReadRate = true
        }
    }

    /// Returns true when loading the longer SSD match is predicted to be faster than reusing the
    /// in-memory match and prefilling the difference (`diskLength - memoryLength`).
    static func shouldPreferDisk(
        diskLength: Int, diskBytes: Int, memoryLength: Int,
        prefillTokensPerSecond: Double, diskReadBytesPerSecond: Double,
        overheadSeconds: Double = diskLoadOverheadSeconds
    ) -> Bool {
        guard diskLength > memoryLength else { return false }
        if memoryLength == 0 { return true }
        let diskSeconds = Double(max(diskBytes, 0)) / max(diskReadBytesPerSecond, 1.0) + overheadSeconds
        let prefillSeconds = Double(diskLength - memoryLength) / max(prefillTokensPerSecond, 1.0)
        return diskSeconds < prefillSeconds
    }

    init(budget: Int, disk: DiskCache? = nil) {
        self.budget = budget
        self.disk = disk
    }

    /// Takes the entry that holds the longest usable start of `tokens`, already
    /// returned to that start, or a new empty entry. Hand it back with `store`.
    /// `makeDrafterLayers` gives empty layers of the MTP head's cache, so an entry read from
    /// the SSD can bring the head's cache along.
    func lease(
        tokens: [Int], key: String?, makeDrafterLayers: (() -> [any KVCache])? = nil,
        makeLayers: () throws -> [any KVCache]
    ) rethrows -> Lease {
        clock += 1
        let best = bestInMemoryMatch(tokens: tokens, key: key, preferringDrafter: makeDrafterLayers != nil)

        if let disk,
            let loaded = try loadFromDisk(
                disk, tokens: tokens, longerThan: best?.length ?? 0, makeDrafterLayers: makeDrafterLayers,
                makeLayers: makeLayers)
        {
            loaded.entry.key = key
            loaded.entry.lastUse = clock
            loaded.entry.resumeLength = loaded.length
            return Lease(entry: loaded.entry, reused: loaded.length, decision: .disk)
        }
        guard let (entry, length) = best else {
            let entry = Entry(layers: try makeLayers())
            entry.key = key
            entry.lastUse = clock
            return Lease(entry: entry, reused: 0, decision: .miss)
        }
        // Going back past the point where this entry's own conversation will resume
        // would throw away work that its next request needs, so that case copies.
        // A request that was cancelled during its prefill never got to that point,
        // so its entry only holds work up to its tokens, and taking it loses nothing.
        // Only the entry the request continues counts as used: the copy is newer
        // than its source, so eviction drops the source first.
        if length >= min(entry.resumeLength, entry.tokens.count) {
            entry.lastUse = clock
            entries.removeAll { $0 === entry }
            pending.removeAll { $0 === entry }
            entry.restore(to: length)
            entry.key = key ?? entry.key
            return Lease(entry: entry, reused: length, decision: .hit)
        }
        // The source can be written before the conversation that starts here.
        if length == entry.stableStart { entry.stableStartIsShared = true }
        let copy = entry.branch(at: length)
        copy.key = key
        copy.lastUse = clock
        return Lease(entry: copy, reused: length, decision: .branch)
    }

    /// Takes an entry back after a request, and drops the least recently used
    /// entries while the others use more than the budget. The most recently used
    /// entry always stays: it is the cache the last request needed anyway, and the
    /// next step of that conversation is the most likely next request.
    func store(_ entry: Entry) {
        // A request cancelled before its first snapshot leaves nothing that a later
        // request could resume from, so keeping it would only push out useful entries.
        if entry.tokens.isEmpty {
            entries.removeAll { $0 === entry }
            return
        }
        entry.materialize()
        if !entries.contains(where: { $0 === entry }) { entries.append(entry) }
        keepEntriesWithinBudget()
    }

    /// Changes the memory for older entries, and drops the least recently used ones that no longer fit.
    func changeBudget(to budget: Int) {
        self.budget = budget
        keepEntriesWithinBudget()
    }

    /// Turns the disk cache on or off. Entries that wait for their write leave memory when it goes off, and the files stay.
    func changeDisk(to disk: DiskCache?) {
        self.disk = disk
        guard disk == nil, !pending.isEmpty else { return }
        pending = []
        Memory.clearCache()
    }

    /// Drops the least recently used entries while all entries but the newest use more than the budget.
    private func keepEntriesWithinBudget() {
        entries.sort { $0.lastUse > $1.lastUse }
        var used = 0
        var kept: [Entry] = []
        for (index, candidate) in entries.enumerated() {
            let size = candidate.bytes
            if index > 0, used + size > budget { continue }
            if index > 0 { used += size }
            kept.append(candidate)
        }
        let dropped = entries.filter { candidate in !kept.contains { $0 === candidate } }
        entries = kept
        // Writing takes a moment, so it waits until the response is out (see `writePending`).
        let waiting = disk.map { disk in dropped.filter { $0.tokens.count >= disk.minimumTokens } } ?? []
        pending += waiting
        if waiting.count < dropped.count {
            // MLX keeps freed buffers for reuse. Freeing them gives the memory of the
            // dropped entries back to the system.
            Memory.clearCache()
        }
    }

    /// Writes the entries that left memory to the SSD, frees their memory, and
    /// returns how many it wrote.
    ///
    /// Once `stop` returns true, no further entry is written and the rest are dropped. The daemon
    /// is then about to exit under critical memory pressure. launchd kills a daemon that takes
    /// longer than 20 s to exit, and only the latest entry is worth that time.
    /// Writes all pending entries to the SSD, stopping early when `stop` returns true, and frees each entry immediately.
    @discardableResult
    func writePending(stoppingWhen stop: () -> Bool = { false }) -> Int {
        guard disk != nil, !pending.isEmpty else { return 0 }
        var written = 0
        while writeNextPending(stoppingWhen: stop) {
            written += 1
        }
        return written
    }

    /// Pops and writes ONE pending entry to the SSD, immediately releasing its MLX memory so
    /// `EngineActor` can yield the model lock between entries when another request is waiting.
    /// Returns true if an entry was written, false if no pending entry remains, or `stop` or `pause` became true.
    ///
    /// `stop` drops the entries that still wait. `pause` keeps them, so that `writeAll` can write them newest first until its deadline.
    @discardableResult
    func writeNextPending(
        stoppingWhen stop: () -> Bool = { false }, pausingWhen pause: () -> Bool = { false }
    ) -> Bool {
        guard let disk, !pending.isEmpty else { return false }
        if stop() {
            pending = []
            Memory.clearCache()
            return false
        }
        if pause() { return false }
        let entry = pending.removeFirst()
        write(entry, to: disk)
        Memory.clearCache()
        return true
    }

    /// Whether any evicted entries are waiting to be flushed to the SSD.
    var hasPendingWrites: Bool { !pending.isEmpty }

    /// Moves every entry except one out of memory, onto the SSD when it is on, and returns
    /// how many left. The entry whose next turn `prompt` is stays. Otherwise the most recent
    /// one does, because the next step of that conversation is the most likely next request.
    /// Like `writePending`, it writes no further entry once `stop` returns true.
    @discardableResult
    func shed(for prompt: [Int] = [], stoppingWhen stop: () -> Bool = { false }) -> Int {
        entries.sort { $0.lastUse > $1.lastUse }
        let continued = longestContinued(prompt).flatMap {
            PromptCache.isNextTurn($0.entry, at: $0.length) ? $0.entry : nil
        }
        let kept = continued ?? entries.first
        let cold = (entries + pending).filter { $0 !== kept }
        entries = kept.map { [$0] } ?? []
        pending = []
        if let disk {
            write(cold, to: disk, stoppingWhen: stop)
        }
        // Freed arrays stay in MLX's buffer cache until it is cleared.
        Memory.clearCache()
        return cold.count
    }

    /// Moves entries out of memory, least recently used first, until the tokens they hold
    /// plus the new tokens of `prompt` and its answer fit within `limit`, and returns how many
    /// left. The entry that holds the longest start of the prompt stays, because the request
    /// continues it. It only leaves when the prompt does not fit otherwise and shares just a start with it.
    ///
    /// The budget in bytes (`memory_cache`) does not see the GPU's limit. Without this, the
    /// cache of a long conversation stays in memory, and a second long conversation then runs
    /// out of GPU memory part way through its prompt.
    @discardableResult
    func makeRoom(for prompt: [Int], answerTokens: Int, limit: Int) -> Int {
        let continued = longestContinued(prompt)
        let newTokens = prompt.count - (continued?.length ?? 0) + answerTokens
        var candidates = evictionOrder(keeping: continued?.entry)
        // The new tokens of a continued entry take the place of the answer that its layers still hold.
        let requested = max((continued?.entry.tokens.count ?? 0) + newTokens, continued?.entry.heldPositions ?? 0)
        var held = candidates.reduce(requested) { $0 + $1.heldPositions }
        var moved: [Entry] = []
        while held > limit, !candidates.isEmpty {
            let oldest = candidates.removeFirst()
            held -= oldest.heldPositions
            moved.append(oldest)
        }
        if held > limit, let (entry, length) = continued, !PromptCache.isNextTurn(entry, at: length),
            prompt.count + answerTokens <= limit
        {
            moved.append(entry)
        }
        return moveOut(moved)
    }

    /// Moves entries out of memory, least recently used first, until they held at least
    /// `bytes`, and returns how many left. The entry that holds the longest start of
    /// `prompt` stays, because the request continues it. It only leaves when its other tokens are needed to make enough room, and the prompt shares just a start with it.
    ///
    /// The byte budget (`memory_cache`) leaves out the most recent entry and the one a
    /// request is using, and the token limit of a calibration leaves out the snapshots of
    /// recurrent layers. On the Mac mini (M6, 32 GB), three conversations of Qwen3.8-27B with their
    /// snapshots then filled the GPU working set during a step, and Metal ran out of memory.
    @discardableResult
    func makeRoom(for prompt: [Int], bytes: Int) -> Int {
        guard bytes > 0 else { return 0 }
        let continued = longestContinued(prompt)
        var candidates = evictionOrder(keeping: continued?.entry)
        var freed = 0
        var moved: [Entry] = []
        while freed < bytes, !candidates.isEmpty {
            let oldest = candidates.removeFirst()
            freed += oldest.bytes
            moved.append(oldest)
        }
        if freed < bytes, let (entry, length) = continued, !PromptCache.isNextTurn(entry, at: length) {
            // The request must then read the shared start again.
            let gained = entry.bytes / entry.tokens.count * (entry.tokens.count - length)
            if freed + gained >= bytes { moved.append(entry) }
        }
        return moveOut(moved)
    }

    /// The entries that can leave memory, first the ones that go first. Entries that wait for their SSD write still hold memory, so they leave before the others.
    private func evictionOrder(keeping continued: Entry?) -> [Entry] {
        (pending + entries.sorted { $0.lastUse < $1.lastUse }).filter { $0 !== continued }
    }

    /// The entry that holds the longest start of `prompt` that it can go back to, with that length.
    private func longestContinued(_ prompt: [Int]) -> (entry: Entry, length: Int)? {
        var continued: (entry: Entry, length: Int)?
        for entry in entries + pending {
            let length = PromptCache.reusableLength(
                entryTokens: entry.tokens, restorableLengths: entry.restorableLengths, prompt: prompt)
            if length > 0, length > continued?.length ?? 0, canRestore(entry, to: length) {
                continued = (entry, length)
            }
        }
        return continued
    }

    /// Takes `moved` out of memory, writing each to the SSD when the disk cache is on, and
    /// gives MLX's freed buffers back to the system. Returns how many left.
    private func moveOut(_ moved: [Entry]) -> Int {
        guard !moved.isEmpty else { return 0 }
        entries.removeAll { entry in moved.contains { $0 === entry } }
        pending.removeAll { entry in moved.contains { $0 === entry } }
        if let disk {
            for entry in moved where !entry.tokens.isEmpty { write(entry, to: disk) }
        }
        Memory.clearCache()
        return moved.count
    }

    /// Completes a request's cache lease in one place: restores an incomplete prefill to its last
    /// restorable snapshot, evaluates lazy arrays, checks the MLX failure, and stores or drops the
    /// entry. Calling this more than once on the same lease is a no-op.
    func finish(_ lease: Lease, prefillCompleted: Bool = true, failure: MLXFailure) {
        guard lease.markCompleted() else { return }
        let entry = lease.entry
        if !prefillCompleted, failure.message == nil, !entry.tokens.isEmpty {
            // A prefill cancelled mid-segment leaves extra tokens in the live layers past the
            // last snapshot. Restoring to the last restorable snapshot drops those partial chunks.
            if entry.restorableLengths.map({ $0.contains(entry.tokens.count) }) ?? true {
                entry.restore(to: entry.tokens.count)
            } else if let fallback = entry.restorableLengths?.last {
                entry.restore(to: fallback)
            } else {
                entry.tokens = []
            }
        }
        finish(entry, failure: failure)
    }

    /// Discards an unfinished lease without keeping its partial or broken arrays. Safe to call in
    /// `defer` after `finish(_:prefillCompleted:failure:)` because a completed lease is ignored.
    func discard(_ lease: Lease) {
        guard lease.markCompleted() else { return }
        lease.entry.tokens = []
        entries.removeAll { $0 === lease.entry }
        Memory.clearCache()
    }

    /// Takes back the entry of a request that has ended, however it ended.
    ///
    /// The entry is evaluated before it is stored, because its arrays are lazy and this
    /// evaluation can be the first MLX work of the request that fails. After an MLX error the
    /// entry's arrays may hold the results of failed work, so it is dropped. The other entries
    /// leave memory too, because the next request only fits once their memory is free.
    func finish(_ entry: Entry, failure: MLXFailure) {
        if failure.message == nil { entry.materialize() }
        guard failure.message != nil else {
            store(entry)
            return
        }
        // An entry without tokens is one that `store` removes.
        entry.tokens = []
        store(entry)
        dropAll()
    }

    /// Drops every entry from memory without writing any to the SSD, and returns how many
    /// it dropped. After an MLX error, the daemon cannot tell which arrays the failed work
    /// reached, and a bad entry on the SSD would outlive the daemon.
    @discardableResult
    func dropAll() -> Int {
        let all = entries + pending
        entries = []
        pending = []
        Memory.clearCache()
        return all.count
    }

    /// Moves every entry out of memory, also the most recent one, writing each to the SSD
    /// when the disk cache is on, and returns how many left. A request that needs the memory
    /// of every cached prompt gets it this way.
    @discardableResult
    func evictAll() -> Int {
        let all = entries + pending
        entries = []
        pending = []
        if let disk {
            for entry in all where !entry.tokens.isEmpty { write(entry, to: disk) }
        }
        Memory.clearCache()
        return all.count
    }

    /// Writes only the most recently used entry, as far as it is not on the SSD yet.
    /// Under critical memory pressure, writing gigabytes would make the pressure worse,
    /// and this entry is the one the next request most likely continues.
    func writeLatest() {
        guard let disk, let latest = entries.max(by: { $0.lastUse < $1.lastUse }) else { return }
        write(latest, to: disk)
    }

    /// The memory one token takes in the target model's growing layers, measured on the most
    /// recent entry and retained when entries leave memory.
    var targetBytesPerToken: Int? {
        if let latest = entries.max(by: { $0.lastUse < $1.lastUse }) {
            let growing = latest.layers.flatMap(Entry.parts).filter(Entry.canGoBackToAnyLength)
            let positions = growing.map { Entry.heldTokens($0) }.max() ?? 0
            if positions > 0 {
                let bytes = growing.reduce(0) { $0 + Entry.logicalBytes(of: $1) }
                lastTargetBytesPerToken = max(1, bytes / positions)
            }
        }
        return lastTargetBytesPerToken
    }

    /// The memory one token takes in the MTP drafter's growing layers, measured on the most
    /// recent entry with a drafter cache and retained when entries leave memory. It is 0 for layers
    /// that keep only a window, because `recurrentSnapshotBytes` counts those.
    var drafterBytesPerToken: Int? {
        if let latest = entries.max(by: { $0.lastUse < $1.lastUse }), let drafter = latest.drafter {
            let positions = drafter.heldTokens
            if drafter.keepsOnlyWindow {
                lastDrafterBytesPerToken = 0
            } else if positions > 0 {
                let layerBytes = drafter.layers.reduce(0) { $0 + Entry.logicalBytes(of: $1) }
                if layerBytes > 0 {
                    lastDrafterBytesPerToken = max(1, layerBytes / positions)
                }
            }
        }
        return lastDrafterBytesPerToken
    }

    /// Combined growing bytes per token across target and drafter layers, retained after eviction.
    var bytesPerToken: Int? {
        guard let target = targetBytesPerToken else { return nil }
        return target + (drafterBytesPerToken ?? 0)
    }

    /// The most recent value of `targetBytesPerToken`. Each model has its own cache, so a model
    /// switch starts without one.
    private var lastTargetBytesPerToken: Int?
    /// The most recent value of `drafterBytesPerToken`, retained when entries leave memory.
    private var lastDrafterBytesPerToken: Int?
    /// The most recent non-zero size of one recurrent/rotating snapshot, retained after eviction.
    private var lastSnapshotBytes = 0
    /// The most recent size of the drafter's window, retained when the newest entry has no drafter or leaves memory.
    private var lastWindowBytes = 0

    /// The tokens of the most recently used entry, so a new prompt can be compared with them.
    var latestTokens: [Int] {
        entries.max(by: { $0.lastUse < $1.lastUse })?.tokens ?? []
    }

    /// Writes every entry to the SSD, newest first, until `deadline` expires (or all entries
    /// when `deadline` is nil). Any file write in progress finishes cleanly, and remaining
    /// older entries are dropped once the deadline passes.
    @discardableResult
    func writeAll(until deadline: ContinuousClock.Instant? = nil) -> Int {
        guard let disk else { return 0 }
        let ordered = (entries + pending)
            .filter { !$0.tokens.isEmpty }
            .sorted { $0.lastUse > $1.lastUse }
        var written = 0
        for entry in ordered {
            if let deadline, ContinuousClock.now >= deadline { break }
            if write(entry, to: disk, deadline: deadline) { written += 1 }
        }
        pending = []
        return written
    }

    /// Writes `list` in order until `stop` returns true, and returns how many it wrote.
    @discardableResult
    private func write(_ list: [Entry], to disk: DiskCache, stoppingWhen stop: () -> Bool) -> Int {
        var written = 0
        for entry in list {
            if stop() { break }
            if write(entry, to: disk) { written += 1 }
        }
        return written
    }

    /// Writes one entry, unless it is too short to be worth the space, and returns whether it did. A failure is logged and loses only that cache.
    @discardableResult
    private func write(_ entry: Entry, to disk: DiskCache, deadline: ContinuousClock.Instant? = nil) -> Bool {
        guard entry.tokens.count >= disk.minimumTokens else { return false }
        do {
            try disk.write(entry, deadline: deadline)
            return true
        } catch {
            // A failed write loses only a cache. The request it served has its answer.
            log("could not write a prompt cache to disk: \(error)")
            return false
        }
    }

    /// Works out what `lease` will choose for `prompt` and estimates the extra bytes needed for
    /// a branch copy, an SSD load, and new recurrent snapshots during prefill.
    func plan(
        for prompt: RenderedPrompt, key: String?, snapshotInterval: Int, maxOptionalSnapshotBytes: Int,
        preferringDrafter: Bool
    ) -> Plan {
        let bestMemory = bestInMemoryMatch(tokens: prompt.cacheKeys, key: key, preferringDrafter: preferringDrafter)
        let memoryLength = bestMemory?.length ?? 0
        let bestDisk = disk?.findBestMatch(for: prompt.cacheKeys, longerThan: memoryLength)
        let preferDisk =
            bestDisk.map {
                PromptCache.shouldPreferDisk(
                    diskLength: $0.length, diskBytes: $0.loadBytes, memoryLength: memoryLength,
                    prefillTokensPerSecond: prefillTokensPerSecond, diskReadBytesPerSecond: diskReadBytesPerSecond)
            } ?? false
        let decision: Decision
        let reusedTokens: Int
        if preferDisk, let bestDisk {
            decision = .disk
            reusedTokens = bestDisk.length
        } else if let (entry, length) = bestMemory {
            reusedTokens = length
            decision = PromptCache.isNextTurn(entry, at: length) ? .hit : .branch
        } else {
            decision = .miss
            reusedTokens = 0
        }
        let targetPerToken = targetBytesPerToken
        let drafterPerToken = preferringDrafter ? drafterBytesPerToken : nil
        let perToken = targetPerToken.map { $0 + (drafterPerToken ?? 0) }
        let snapshotBytes = recurrentSnapshotBytes
        var extraBytes = 0
        switch decision {
        case .branch, .disk:
            if let perToken { extraBytes += reusedTokens * perToken }
            extraBytes += snapshotBytes
        case .miss:
            extraBytes += snapshotBytes
        case .hit:
            break
        }
        extraBytes += newSnapshotBytes(
            for: prompt, after: reusedTokens, snapshotInterval: snapshotInterval,
            maxOptionalSnapshotBytes: maxOptionalSnapshotBytes)
        return Plan(
            decision: decision, reusedTokens: reusedTokens, newTokens: max(prompt.tokens.count - reusedTokens, 0),
            extraBytes: extraBytes, bytesPerToken: perToken, targetBytesPerToken: targetPerToken,
            drafterBytesPerToken: drafterPerToken, snapshotBytes: snapshotBytes)
    }

    /// The bytes of the snapshots that a request takes while it reads `prompt` after its first `reusedTokens`.
    private func newSnapshotBytes(
        for prompt: RenderedPrompt, after reusedTokens: Int, snapshotInterval: Int, maxOptionalSnapshotBytes: Int
    ) -> Int {
        let snapshotBytes = recurrentSnapshotBytes
        guard snapshotBytes > 0 else { return 0 }
        let mandatoryPoints = Set(prompt.snapshotPoints.filter { $0 > reusedTokens && $0 < prompt.tokens.count })
        let allPoints = Engine.snapshotPoints(prompt, after: reusedTokens, interval: snapshotInterval)
        let optionalCount = allPoints.filter { !mandatoryPoints.contains($0) }.count
        return mandatoryPoints.count * snapshotBytes + min(optionalCount * snapshotBytes, maxOptionalSnapshotBytes)
    }

    /// The bytes that reading the whole `prompt` takes next to its tokens: the layers that cannot be cut back, and their snapshots.
    func bytesBesideTokens(
        for prompt: RenderedPrompt, snapshotInterval: Int, maxOptionalSnapshotBytes: Int
    ) -> Int {
        recurrentSnapshotBytes
            + newSnapshotBytes(
                for: prompt, after: 0, snapshotInterval: snapshotInterval,
                maxOptionalSnapshotBytes: maxOptionalSnapshotBytes)
    }

    /// Whether a request that continues `entry` at `length` takes the entry itself, as the next turn of a conversation does, instead of a copy of its start.
    private static func isNextTurn(_ entry: Entry, at length: Int) -> Bool {
        length >= min(entry.resumeLength, entry.tokens.count)
    }

    /// The size of one snapshot of the non-trimmable layers and of the drafter's window, measured from the newest entry and
    /// retained when entries leave memory so re-planning after eviction stays accurate.
    var recurrentSnapshotBytes: Int {
        if let latest = entries.max(by: { $0.lastUse < $1.lastUse }) {
            let measured: Int
            if let snapshot = latest.snapshots.last, snapshot.bytes > 0 {
                measured = snapshot.bytes
            } else {
                measured = latest.snapshotLayers.reduce(0) {
                    $0 + Entry.bytes(of: Entry.snapshotCopy(of: latest.layers[$1]))
                }
            }
            if measured > 0 { lastSnapshotBytes = measured }
            if let drafter = latest.drafter, drafter.windowBytes > 0 || !drafter.keepsOnlyWindow {
                lastWindowBytes = drafter.windowBytes
            }
        }
        return lastSnapshotBytes + lastWindowBytes
    }

    /// Finds the best in-memory entry for `tokens`. When `preferringDrafter` is true and an entry
    /// holds a drafter cache, reuse is restricted to lengths where the drafter has saved state so
    /// an attention-only model does not drop its drafter on reuse.
    private func bestInMemoryMatch(tokens: [Int], key: String?, preferringDrafter: Bool) -> (entry: Entry, length: Int)?
    {
        var best: (entry: Entry, length: Int)?
        // An entry that waits for its SSD write is still complete, and not on the SSD yet.
        for entry in entries + pending {
            let effectiveRestorableLengths: [Int]?
            if preferringDrafter, let drafter = entry.drafter, !drafter.boundaries.isEmpty {
                let drafterLengths = drafter.boundaries.keys.sorted()
                let constrained =
                    entry.restorableLengths.map { lengths in
                        lengths.filter { drafter.boundaries[$0] != nil }
                    } ?? drafterLengths
                let constrainedLength = PromptCache.reusableLength(
                    entryTokens: entry.tokens, restorableLengths: constrained, prompt: tokens)
                effectiveRestorableLengths = constrainedLength > 0 ? constrained : entry.restorableLengths
            } else {
                effectiveRestorableLengths = entry.restorableLengths
            }
            let length = PromptCache.reusableLength(
                entryTokens: entry.tokens, restorableLengths: effectiveRestorableLengths, prompt: tokens)
            guard length > 0, canRestore(entry, to: length) else { continue }
            if let current = best {
                let sameKey = key != nil && entry.key == key
                let currentSameKey = key != nil && current.entry.key == key
                guard length > current.length || (length == current.length && sameKey && !currentSameKey) else {
                    continue
                }
            }
            best = (entry, length)
        }
        return best
    }

    /// The entry on the SSD that shares a longer usable start of `tokens` than `length`, when
    /// loading it from disk is predicted to be faster than prefilling the extra tokens from memory.
    /// If loading a record fails, that record and any other record referencing the damaged segment
    /// are removed and the next best record is tried.
    private func loadFromDisk(
        _ disk: DiskCache, tokens: [Int], longerThan length: Int, makeDrafterLayers: (() -> [any KVCache])?,
        makeLayers: () throws -> [any KVCache]
    ) rethrows -> (entry: Entry, length: Int)? {
        while let best = disk.findBestMatch(for: tokens, longerThan: length) {
            guard
                PromptCache.shouldPreferDisk(
                    diskLength: best.length, diskBytes: best.loadBytes, memoryLength: length,
                    prefillTokensPerSecond: prefillTokensPerSecond, diskReadBytesPerSecond: diskReadBytesPerSecond)
            else {
                return nil
            }
            let fresh = try makeLayers()
            do {
                let started: ContinuousClock.Instant = .now
                let entry = try disk.load(
                    best.name, length: best.length, fresh: fresh, freshDrafter: makeDrafterLayers?(),
                    snapshotLayers: Entry(layers: fresh).snapshotLayers)
                recordDiskReadRate(bytes: best.loadBytes, seconds: started.duration(to: .now).secondsDouble)
                return (entry, best.length)
            } catch {
                let damagedURL = (error as? DiskCacheError)?.damagedFileURL
                log("could not read a prompt cache from disk: \(error)")
                disk.invalidate(recordNamed: best.name, damagedFileURL: damagedURL)
            }
        }
        return nil
    }

    /// Whether every layer can go back to `length`. A layer that can be trimmed
    /// may still hold only part of its history, such as a sliding window.
    private func canRestore(_ entry: Entry, to length: Int) -> Bool {
        let snapshot = entry.snapshots.last { $0.length == length }
        return entry.layers.indices.allSatisfy { index in
            if snapshot?.layers[index] != nil { return true }
            let layer = entry.layers[index]
            return !entry.snapshotLayers.contains(index) && layer.maxTrimCount >= Entry.heldTokens(layer) - length
        }
    }

    /// The longest start of `prompt` that an entry can go back to.
    ///
    /// At least one token of the prompt stays unread, because the model must read
    /// a token to predict the next one. `restorableLengths` is nil when the entry
    /// can go back to any length.
    static func reusableLength(entryTokens: [Int], restorableLengths: [Int]?, prompt: [Int]) -> Int {
        let shared = commonPrefixLength(entryTokens, prompt)
        let limit = min(shared, prompt.count - 1)
        guard let restorableLengths else { return max(limit, 0) }
        return restorableLengths.last { $0 <= limit } ?? 0
    }
}
