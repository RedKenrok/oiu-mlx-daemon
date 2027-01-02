import Foundation
import SQLite3

/// SQLite WAL index backing `DiskCache` at `<cacheDirectory>/prompts/index.sqlite`.
///
/// Tracks models, immutable fixed-size attention block files, recurrent/state point files,
/// reference counts, running byte totals, and conversations without loading all token lists
/// into memory at daemon startup.
final class DiskCacheIndex {
    /// Current SQLite schema user_version matching `DiskCache.format`.
    static let schemaVersion: Int32 = 2

    /// Lightweight metadata of one conversation stored in the SQLite index (without decoding `tokens_blob`).
    struct ConversationSummary: Sendable {
        let name: String
        let model: String
        let firstBlockHash: String
        let blocks: [DiskCache.BlockRef]
        let tailLength: Int
        let tokenCount: Int
        let points: [DiskCache.PointRef]
        let lastUse: Double

        /// Token lengths where this conversation can resume from disk.
        var resumableLengths: [Int] {
            if !points.isEmpty {
                return points.map(\.length).sorted()
            }
            return blocks.filter(\.resumable).map(\.end).sorted()
        }
    }

    /// Full metadata of a block row tracked in the SQLite index.
    struct BlockRow: Sendable {
        let hash: String
        let model: String
        let file: String
        let bytes: Int
        let refcount: Int
    }

    /// Full metadata of a point row tracked in the SQLite index.
    struct PointRow: Sendable {
        let id: String
        let model: String
        let blockHash: String
        let tokenLength: Int
        let stateKind: String
        let file: String
        let bytes: Int
        let hasDrafter: Bool
        let refcount: Int
    }

    let databaseURL: URL
    private var database: OpaquePointer?
    /// Encrypts the tokens, which are the text of a conversation. The rest of a row stays readable, because queries need it.
    private let cipher: DiskCacheCipher?

    /// Opens or creates `prompts/index.sqlite` in WAL mode with schema version 2.
    init(databaseURL: URL, cipher: DiskCacheCipher? = nil) throws {
        self.databaseURL = databaseURL
        self.cipher = cipher
        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        guard sqlite3_open_v2(databaseURL.path, &handle, flags, nil) == SQLITE_OK, let handle else {
            let reason = handle.flatMap { String(cString: sqlite3_errmsg($0)) } ?? "unknown sqlite3 error"
            if let handle { sqlite3_close(handle) }
            throw DiskCacheError(message: "could not open disk cache index: \(reason)")
        }
        database = handle
        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: databaseURL.path)
        try execute("PRAGMA journal_mode = WAL;")
        try execute("PRAGMA synchronous = NORMAL;")
        try execute("PRAGMA foreign_keys = ON;")
        try execute("PRAGMA busy_timeout = 5000;")
        try initializeSchema()
    }

    deinit {
        if let database {
            sqlite3_close(database)
        }
    }

    /// Creates or migrates the SQLite schema to `schemaVersion`.
    private func initializeSchema() throws {
        let version = try queryInt32("PRAGMA user_version;")
        if version != Self.schemaVersion {
            try execute("DROP TABLE IF EXISTS conversations;")
            try execute("DROP TABLE IF EXISTS points;")
            try execute("DROP TABLE IF EXISTS blocks;")
            try execute("DROP TABLE IF EXISTS models;")
            try execute("DROP TABLE IF EXISTS owners;")
            try execute("PRAGMA user_version = \(Self.schemaVersion);")
        }
        try execute(
            """
            CREATE TABLE IF NOT EXISTS models (
                fingerprint TEXT PRIMARY KEY,
                last_use REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS blocks (
                hash TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                file TEXT NOT NULL,
                bytes INTEGER NOT NULL,
                refcount INTEGER NOT NULL DEFAULT 0,
                start_token INTEGER NOT NULL,
                end_token INTEGER NOT NULL,
                has_drafter INTEGER NOT NULL,
                layout TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS points (
                id TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                block_hash TEXT NOT NULL,
                token_length INTEGER NOT NULL,
                state_kind TEXT NOT NULL,
                file TEXT NOT NULL,
                bytes INTEGER NOT NULL,
                has_drafter INTEGER NOT NULL,
                refcount INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS conversations (
                name TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                first_block_hash TEXT NOT NULL,
                block_list TEXT NOT NULL,
                tail_length INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                tokens_blob BLOB NOT NULL,
                resumable_points TEXT NOT NULL,
                last_use REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS owners (
                name TEXT PRIMARY KEY,
                fingerprint TEXT NOT NULL,
                directory TEXT NOT NULL,
                family TEXT NOT NULL,
                code TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_conversations_model_first ON conversations (model, first_block_hash);
            CREATE INDEX IF NOT EXISTS idx_conversations_last_use ON conversations (last_use ASC);
            """)
    }

    /// Runs `body` inside an immediate SQLite transaction, rolling back on any thrown error.
    func inTransaction<T>(_ body: () throws -> T) throws -> T {
        try execute("BEGIN IMMEDIATE;")
        do {
            let result = try body()
            try execute("COMMIT;")
            return result
        } catch {
            try? execute("ROLLBACK;")
            throw error
        }
    }

    /// Records that the model of `owner` now uses the caches of `fingerprint`, and no others.
    func setOwner(_ owner: DiskCache.Owner, fingerprint: String) throws {
        let statement = try prepare(
            "INSERT OR REPLACE INTO owners (name, fingerprint, directory, family, code) VALUES (?, ?, ?, ?, ?);")
        defer { sqlite3_finalize(statement) }
        for (offset, value) in [owner.name, fingerprint, owner.modelDirectory, owner.family, owner.code].enumerated() {
            bindText(statement, index: Int32(offset + 1), value: value)
        }
        try stepDone(statement)
    }

    /// The models that have used the disk cache, each with the fingerprint of its caches.
    func owners() throws -> [(owner: DiskCache.Owner, fingerprint: String)] {
        let statement = try prepare("SELECT name, fingerprint, directory, family, code FROM owners;")
        defer { sqlite3_finalize(statement) }
        var rows: [(owner: DiskCache.Owner, fingerprint: String)] = []
        while sqlite3_step(statement) == SQLITE_ROW {
            let owner = DiskCache.Owner(
                name: columnText(statement, index: 0), modelDirectory: columnText(statement, index: 2),
                family: columnText(statement, index: 3), code: columnText(statement, index: 4))
            rows.append((owner: owner, fingerprint: columnText(statement, index: 1)))
        }
        return rows
    }

    /// Forgets the model called `name`.
    func removeOwner(named name: String) throws {
        let statement = try prepare("DELETE FROM owners WHERE name = ?;")
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: name)
        try stepDone(statement)
    }

    /// Removes every row of the caches of `fingerprint`.
    func removeModel(_ fingerprint: String) throws {
        for (table, column) in [
            ("conversations", "model"), ("points", "model"), ("blocks", "model"), ("models", "fingerprint"),
        ] {
            let statement = try prepare("DELETE FROM \(table) WHERE \(column) = ?;")
            defer { sqlite3_finalize(statement) }
            bindText(statement, index: 1, value: fingerprint)
            try stepDone(statement)
        }
    }

    /// Total bytes tracked across all models' blocks and points (O(1) aggregate without walking folders).
    func totalTrackedBytes() throws -> Int {
        let blockBytes = try queryInt64("SELECT COALESCE(SUM(bytes), 0) FROM blocks WHERE refcount > 0;")
        let pointBytes = try queryInt64("SELECT COALESCE(SUM(bytes), 0) FROM points WHERE refcount > 0;")
        return Int(blockBytes + pointBytes)
    }

    /// Returns the on-disk byte size of the SQLite database plus its WAL file for index write accounting.
    func databaseFilesByteSize() -> Int {
        let manager = FileManager.default
        let paths = [databaseURL.path, databaseURL.path + "-wal"]
        return paths.reduce(0) { sum, path in
            let size = (try? manager.attributesOfItem(atPath: path)[.size] as? Int) ?? 0
            return sum + size
        }
    }

    /// Ensures a model row exists and updates its `last_use` timestamp.
    func touchModel(_ fingerprint: String, lastUse: Double) throws {
        let sql =
            "INSERT INTO models (fingerprint, last_use) VALUES (?, ?) ON CONFLICT(fingerprint) DO UPDATE SET last_use = excluded.last_use;"
        let statement = try prepare(sql)
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: fingerprint)
        sqlite3_bind_double(statement, 2, lastUse)
        try stepDone(statement)
    }

    /// Returns whether a block with `hash` for `model` is already recorded with positive refcount.
    func blockExists(hash: String, model: String) throws -> Bool {
        let sql = "SELECT 1 FROM blocks WHERE hash = ? AND model = ? LIMIT 1;"
        let statement = try prepare(sql)
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: hash)
        bindText(statement, index: 2, value: model)
        return sqlite3_step(statement) == SQLITE_ROW
    }

    /// Returns whether a point with `id` for `model` is already recorded.
    func pointExists(id: String, model: String) throws -> Bool {
        let sql = "SELECT 1 FROM points WHERE id = ? AND model = ? LIMIT 1;"
        let statement = try prepare(sql)
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: id)
        bindText(statement, index: 2, value: model)
        return sqlite3_step(statement) == SQLITE_ROW
    }

    /// Inserts or increments the reference count of a block row.
    func addBlockReference(
        hash: String, model: String, file: String, bytes: Int, startToken: Int, endToken: Int,
        hasDrafter: Bool, layout: String
    ) throws {
        let sql = """
            INSERT INTO blocks (hash, model, file, bytes, refcount, start_token, end_token, has_drafter, layout)
            VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?)
            ON CONFLICT(hash) DO UPDATE SET refcount = refcount + 1;
            """
        let statement = try prepare(sql)
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: hash)
        bindText(statement, index: 2, value: model)
        bindText(statement, index: 3, value: file)
        sqlite3_bind_int64(statement, 4, Int64(bytes))
        sqlite3_bind_int64(statement, 5, Int64(startToken))
        sqlite3_bind_int64(statement, 6, Int64(endToken))
        sqlite3_bind_int(statement, 7, hasDrafter ? 1 : 0)
        bindText(statement, index: 8, value: layout)
        try stepDone(statement)
    }

    /// Inserts or increments the reference count of a point row.
    func addPointReference(
        id: String, model: String, blockHash: String, tokenLength: Int, stateKind: String,
        file: String, bytes: Int, hasDrafter: Bool
    ) throws {
        let sql = """
            INSERT INTO points (id, model, block_hash, token_length, state_kind, file, bytes, has_drafter, refcount)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(id) DO UPDATE SET refcount = refcount + 1;
            """
        let statement = try prepare(sql)
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: id)
        bindText(statement, index: 2, value: model)
        bindText(statement, index: 3, value: blockHash)
        sqlite3_bind_int64(statement, 4, Int64(tokenLength))
        bindText(statement, index: 5, value: stateKind)
        bindText(statement, index: 6, value: file)
        sqlite3_bind_int64(statement, 7, Int64(bytes))
        sqlite3_bind_int(statement, 8, hasDrafter ? 1 : 0)
        try stepDone(statement)
    }

    /// Decrements `refcount` for `hash` and removes the row when it reaches zero, returning the unreferenced file name.
    func releaseBlockReference(hash: String) throws -> (model: String, file: String, bytes: Int)? {
        let query = try prepare("SELECT model, file, bytes, refcount FROM blocks WHERE hash = ?;")
        defer { sqlite3_finalize(query) }
        bindText(query, index: 1, value: hash)
        guard sqlite3_step(query) == SQLITE_ROW else { return nil }
        let model = columnText(query, index: 0)
        let file = columnText(query, index: 1)
        let bytes = Int(sqlite3_column_int64(query, 2))
        let refcount = Int(sqlite3_column_int64(query, 3))
        if refcount <= 1 {
            let delete = try prepare("DELETE FROM blocks WHERE hash = ?;")
            defer { sqlite3_finalize(delete) }
            bindText(delete, index: 1, value: hash)
            try stepDone(delete)
            return (model: model, file: file, bytes: bytes)
        } else {
            let update = try prepare("UPDATE blocks SET refcount = refcount - 1 WHERE hash = ?;")
            defer { sqlite3_finalize(update) }
            bindText(update, index: 1, value: hash)
            try stepDone(update)
            return nil
        }
    }

    /// Decrements `refcount` for `id` and removes the row when it reaches zero, returning the unreferenced file name.
    func releasePointReference(id: String) throws -> (model: String, file: String, bytes: Int)? {
        let query = try prepare("SELECT model, file, bytes, refcount FROM points WHERE id = ?;")
        defer { sqlite3_finalize(query) }
        bindText(query, index: 1, value: id)
        guard sqlite3_step(query) == SQLITE_ROW else { return nil }
        let model = columnText(query, index: 0)
        let file = columnText(query, index: 1)
        let bytes = Int(sqlite3_column_int64(query, 2))
        let refcount = Int(sqlite3_column_int64(query, 3))
        if refcount <= 1 {
            let delete = try prepare("DELETE FROM points WHERE id = ?;")
            defer { sqlite3_finalize(delete) }
            bindText(delete, index: 1, value: id)
            try stepDone(delete)
            return (model: model, file: file, bytes: bytes)
        } else {
            let update = try prepare("UPDATE points SET refcount = refcount - 1 WHERE id = ?;")
            defer { sqlite3_finalize(update) }
            bindText(update, index: 1, value: id)
            try stepDone(update)
            return nil
        }
    }

    /// Returns the current reference count of a point row (0 if absent).
    func pointRefcount(id: String) throws -> Int {
        let statement = try prepare("SELECT refcount FROM points WHERE id = ?;")
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: id)
        guard sqlite3_step(statement) == SQLITE_ROW else { return 0 }
        return Int(sqlite3_column_int64(statement, 0))
    }

    /// Sums the tracked on-disk byte sizes for the specified block hashes without touching files.
    func bytesForBlocks(hashes: [String]) throws -> Int {
        guard !hashes.isEmpty else { return 0 }
        let placeholders = Array(repeating: "?", count: hashes.count).joined(separator: ", ")
        let statement = try prepare("SELECT COALESCE(SUM(bytes), 0) FROM blocks WHERE hash IN (\(placeholders));")
        defer { sqlite3_finalize(statement) }
        for (offset, hash) in hashes.enumerated() {
            bindText(statement, index: Int32(offset + 1), value: hash)
        }
        guard sqlite3_step(statement) == SQLITE_ROW else { return 0 }
        return Int(sqlite3_column_int64(statement, 0))
    }

    /// Returns the tracked on-disk byte size for one point row, or 0 if absent.
    func bytesForPoint(id: String) throws -> Int {
        let statement = try prepare("SELECT bytes FROM points WHERE id = ?;")
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: id)
        guard sqlite3_step(statement) == SQLITE_ROW else { return 0 }
        return Int(sqlite3_column_int64(statement, 0))
    }

    /// Inserts or replaces a conversation row. Caller manages block/point refcounts inside the same transaction.
    func upsertConversation(
        name: String, model: String, firstBlockHash: String, blocks: [DiskCache.BlockRef],
        tailLength: Int, tokens: [Int], points: [DiskCache.PointRef], lastUse: Double
    ) throws {
        let blocksJSON = String(decoding: try JSONEncoder().encode(blocks), as: UTF8.self)
        let pointsJSON = String(decoding: try JSONEncoder().encode(points), as: UTF8.self)
        let plainTokens = Self.encodeTokens(tokens)
        let tokensBlob = try cipher?.seal(plainTokens, place: "tokens " + name) ?? plainTokens
        let sql = """
            INSERT INTO conversations
                (name, model, first_block_hash, block_list, tail_length, token_count, tokens_blob, resumable_points, last_use)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                model = excluded.model,
                first_block_hash = excluded.first_block_hash,
                block_list = excluded.block_list,
                tail_length = excluded.tail_length,
                token_count = excluded.token_count,
                tokens_blob = excluded.tokens_blob,
                resumable_points = excluded.resumable_points,
                last_use = excluded.last_use;
            """
        let statement = try prepare(sql)
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: name)
        bindText(statement, index: 2, value: model)
        bindText(statement, index: 3, value: firstBlockHash)
        bindText(statement, index: 4, value: blocksJSON)
        sqlite3_bind_int64(statement, 5, Int64(tailLength))
        sqlite3_bind_int64(statement, 6, Int64(tokens.count))
        bindBlob(statement, index: 7, data: tokensBlob)
        bindText(statement, index: 8, value: pointsJSON)
        sqlite3_bind_double(statement, 9, lastUse)
        try stepDone(statement)
    }

    /// Updates ONLY `last_use` on a conversation hit (one row update, zero file writes).
    func touchConversation(name: String, model: String, lastUse: Double) throws {
        let statement = try prepare("UPDATE conversations SET last_use = ? WHERE name = ?;")
        defer { sqlite3_finalize(statement) }
        sqlite3_bind_double(statement, 1, lastUse)
        bindText(statement, index: 2, value: name)
        try stepDone(statement)
        try touchModel(model, lastUse: lastUse)
    }

    /// Updates the `resumable_points` JSON of a conversation after dropping middle point files.
    func updateConversationPoints(name: String, points: [DiskCache.PointRef]) throws {
        let pointsJSON = String(decoding: try JSONEncoder().encode(points), as: UTF8.self)
        let statement = try prepare("UPDATE conversations SET resumable_points = ? WHERE name = ?;")
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: pointsJSON)
        bindText(statement, index: 2, value: name)
        try stepDone(statement)
    }

    /// Deletes a conversation row by name.
    func deleteConversation(name: String) throws {
        let statement = try prepare("DELETE FROM conversations WHERE name = ?;")
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: name)
        try stepDone(statement)
    }

    /// Loads one conversation summary without reading `tokens_blob`.
    func conversationSummary(named name: String) throws -> ConversationSummary? {
        let sql = """
            SELECT name, model, first_block_hash, block_list, tail_length, token_count, resumable_points, last_use
            FROM conversations WHERE name = ?;
            """
        let statement = try prepare(sql)
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: name)
        guard sqlite3_step(statement) == SQLITE_ROW else { return nil }
        return try readSummary(from: statement)
    }

    /// Loads ONLY the binary token list for a single candidate conversation, or nil when it is missing or damaged.
    func conversationTokens(named name: String) throws -> [Int]? {
        let statement = try prepare("SELECT tokens_blob FROM conversations WHERE name = ?;")
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: name)
        guard sqlite3_step(statement) == SQLITE_ROW else { return nil }
        let pointer = sqlite3_column_blob(statement, 0)
        let length = Int(sqlite3_column_bytes(statement, 0))
        guard let pointer, length > 0 else { return [] }
        let stored = Data(bytes: pointer, count: length)
        guard let cipher else { return Self.decodeTokens(stored) }
        // Tokens that do not open belong to no conversation that can match. An error here would stop the writes of all others.
        return (try? cipher.open(stored, place: "tokens " + name)).map(Self.decodeTokens)
    }

    /// Lists conversation summaries for `model` (or all models when nil), ordered oldest-first by `last_use`,
    /// without decoding any `tokens_blob`.
    func listConversations(model: String? = nil, firstBlockHashes: [String]? = nil) throws -> [ConversationSummary] {
        var sql = """
            SELECT name, model, first_block_hash, block_list, tail_length, token_count, resumable_points, last_use
            FROM conversations
            """
        var conditions: [String] = []
        if model != nil { conditions.append("model = ?") }
        if let firstBlockHashes, !firstBlockHashes.isEmpty {
            let placeholders = Array(repeating: "?", count: firstBlockHashes.count).joined(separator: ", ")
            conditions.append("first_block_hash IN (\(placeholders))")
        }
        if !conditions.isEmpty {
            sql += " WHERE " + conditions.joined(separator: " AND ")
        }
        sql += " ORDER BY last_use ASC;"
        let statement = try prepare(sql)
        defer { sqlite3_finalize(statement) }
        var bindIndex: Int32 = 1
        if let model {
            bindText(statement, index: bindIndex, value: model)
            bindIndex += 1
        }
        if let firstBlockHashes, !firstBlockHashes.isEmpty {
            for hash in firstBlockHashes {
                bindText(statement, index: bindIndex, value: hash)
                bindIndex += 1
            }
        }
        var results: [ConversationSummary] = []
        while sqlite3_step(statement) == SQLITE_ROW {
            results.append(try readSummary(from: statement))
        }
        return results
    }

    /// Counts stored conversations for `model` without decoding any token lists.
    func conversationCount(forModel model: String) throws -> Int {
        let statement = try prepare("SELECT COUNT(*) FROM conversations WHERE model = ?;")
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: model)
        guard sqlite3_step(statement) == SQLITE_ROW else { return 0 }
        return Int(sqlite3_column_int64(statement, 0))
    }

    /// Returns all known block file names for `model` so startup can delete unreferenced files on disk.
    func blockFiles(forModel model: String) throws -> Set<String> {
        let statement = try prepare("SELECT file FROM blocks WHERE model = ? AND refcount > 0;")
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: model)
        var files: Set<String> = []
        while sqlite3_step(statement) == SQLITE_ROW {
            files.insert(columnText(statement, index: 0))
        }
        return files
    }

    /// Returns all known point file names for `model` so startup can delete unreferenced files on disk.
    func pointFiles(forModel model: String) throws -> Set<String> {
        let statement = try prepare("SELECT file FROM points WHERE model = ? AND refcount > 0;")
        defer { sqlite3_finalize(statement) }
        bindText(statement, index: 1, value: model)
        var files: Set<String> = []
        while sqlite3_step(statement) == SQLITE_ROW {
            files.insert(columnText(statement, index: 0))
        }
        return files
    }

    /// Returns all tracked model fingerprints.
    func allModels() throws -> [String] {
        let statement = try prepare("SELECT fingerprint FROM models;")
        defer { sqlite3_finalize(statement) }
        var models: [String] = []
        while sqlite3_step(statement) == SQLITE_ROW {
            models.append(columnText(statement, index: 0))
        }
        return models
    }

    /// Deletes a model row if it has zero conversations, blocks, and points left.
    func removeModelIfEmpty(_ fingerprint: String) throws -> Bool {
        let count = try conversationCount(forModel: fingerprint)
        guard count == 0 else { return false }
        let blockFiles = try self.blockFiles(forModel: fingerprint)
        let pointFiles = try self.pointFiles(forModel: fingerprint)
        guard blockFiles.isEmpty, pointFiles.isEmpty else { return false }
        let delete = try prepare("DELETE FROM models WHERE fingerprint = ?;")
        defer { sqlite3_finalize(delete) }
        bindText(delete, index: 1, value: fingerprint)
        try stepDone(delete)
        return true
    }

    /// Encodes `[Int]` as packed little-endian `Int64` bytes for compact binary storage in SQLite.
    static func encodeTokens(_ tokens: [Int]) -> Data {
        var data = Data(capacity: tokens.count * MemoryLayout<Int64>.size)
        for token in tokens {
            var value = Int64(token).littleEndian
            withUnsafeBytes(of: &value) { data.append(contentsOf: $0) }
        }
        return data
    }

    /// Decodes packed little-endian `Int64` bytes back into `[Int]`.
    static func decodeTokens(_ data: Data) -> [Int] {
        let count = data.count / MemoryLayout<Int64>.size
        guard count > 0 else { return [] }
        return data.withUnsafeBytes { raw in
            (0..<count).map { index in
                let value = raw.loadUnaligned(
                    fromByteOffset: index * MemoryLayout<Int64>.size, as: Int64.self)
                return Int(Int64(littleEndian: value))
            }
        }
    }

    // MARK: - SQLite helpers

    /// Executes a SQL string that returns no rows.
    func execute(_ sql: String) throws {
        var errorMessage: UnsafeMutablePointer<CChar>?
        if sqlite3_exec(database, sql, nil, nil, &errorMessage) != SQLITE_OK {
            let reason = errorMessage.map { String(cString: $0) } ?? lastErrorMessage()
            if let errorMessage { sqlite3_free(errorMessage) }
            throw DiskCacheError(message: "sqlite3 error: \(reason)")
        }
    }

    /// Prepares a parameterized SQLite statement.
    private func prepare(_ sql: String) throws -> OpaquePointer {
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(database, sql, -1, &statement, nil) == SQLITE_OK, let statement else {
            throw DiskCacheError(message: "sqlite3 prepare failed: \(lastErrorMessage())")
        }
        return statement
    }

    /// Steps a prepared statement expecting `SQLITE_DONE`.
    private func stepDone(_ statement: OpaquePointer) throws {
        let result = sqlite3_step(statement)
        guard result == SQLITE_DONE else {
            throw DiskCacheError(message: "sqlite3 step failed (\(result)): \(lastErrorMessage())")
        }
    }

    /// Runs a single-column `Int32` query.
    private func queryInt32(_ sql: String) throws -> Int32 {
        let statement = try prepare(sql)
        defer { sqlite3_finalize(statement) }
        guard sqlite3_step(statement) == SQLITE_ROW else { return 0 }
        return sqlite3_column_int(statement, 0)
    }

    /// Runs a single-column `Int64` query.
    private func queryInt64(_ sql: String) throws -> Int64 {
        let statement = try prepare(sql)
        defer { sqlite3_finalize(statement) }
        guard sqlite3_step(statement) == SQLITE_ROW else { return 0 }
        return sqlite3_column_int64(statement, 0)
    }

    /// Binds a UTF-8 Swift string to parameter `index` using `SQLITE_TRANSIENT`.
    private func bindText(_ statement: OpaquePointer, index: Int32, value: String) {
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        sqlite3_bind_text(statement, index, value, -1, transient)
    }

    /// Binds a `Data` blob to parameter `index` using `SQLITE_TRANSIENT`.
    private func bindBlob(_ statement: OpaquePointer, index: Int32, data: Data) {
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        data.withUnsafeBytes { buffer in
            sqlite3_bind_blob(statement, index, buffer.baseAddress, Int32(buffer.count), transient)
        }
    }

    /// Reads a non-null UTF-8 text column at `index`.
    private func columnText(_ statement: OpaquePointer, index: Int32) -> String {
        guard let pointer = sqlite3_column_text(statement, index) else { return "" }
        return String(cString: pointer)
    }

    /// Decodes one `ConversationSummary` row from an active `SELECT` statement.
    private func readSummary(from statement: OpaquePointer) throws -> ConversationSummary {
        let name = columnText(statement, index: 0)
        let model = columnText(statement, index: 1)
        let firstBlockHash = columnText(statement, index: 2)
        let blocksJSON = columnText(statement, index: 3)
        let tailLength = Int(sqlite3_column_int64(statement, 4))
        let tokenCount = Int(sqlite3_column_int64(statement, 5))
        let pointsJSON = columnText(statement, index: 6)
        let lastUse = sqlite3_column_double(statement, 7)
        let blocks = (try? JSONDecoder().decode([DiskCache.BlockRef].self, from: Data(blocksJSON.utf8))) ?? []
        let points = (try? JSONDecoder().decode([DiskCache.PointRef].self, from: Data(pointsJSON.utf8))) ?? []
        return ConversationSummary(
            name: name, model: model, firstBlockHash: firstBlockHash, blocks: blocks,
            tailLength: tailLength, tokenCount: tokenCount, points: points, lastUse: lastUse)
    }

    /// Returns the last SQLite error string on the open handle.
    private func lastErrorMessage() -> String {
        database.flatMap { String(cString: sqlite3_errmsg($0)) } ?? "unknown sqlite3 error"
    }
}
