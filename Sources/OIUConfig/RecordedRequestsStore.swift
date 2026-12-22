import Foundation

/// Manages size and age retention limits for recorded request bodies under `<cache_directory>/requests`
/// and reports cache usage for both `requests/` and `tokenizers/`.
public enum RecordedRequestsStore {
    /// Default total size cap for recorded request JSON files (1 GB).
    public static let defaultMaxBytes = 1_000_000_000
    /// Default retention window for recorded request JSON files (7 days).
    public static let defaultMaxAgeSeconds: TimeInterval = 7 * 24 * 3600

    /// Directory where `record_requests = true` stores request body JSON files.
    public static func directory(in cacheDirectory: String) -> URL {
        URL(fileURLWithPath: cacheDirectory).appendingPathComponent("requests", isDirectory: true)
    }

    /// Directory where derived tiktoken `tokenizer.json` files are cached.
    public static func tokenizersDirectory(in cacheDirectory: String) -> URL {
        URL(fileURLWithPath: cacheDirectory).appendingPathComponent("tokenizers", isDirectory: true)
    }

    /// Returns total byte size and file count of recorded request JSON files in `cacheDirectory`.
    public static func usage(in cacheDirectory: String) -> (bytes: Int, count: Int) {
        let entries = recordedEntries(in: cacheDirectory)
        let bytes = entries.reduce(0) { $0 + $1.bytes }
        return (bytes: bytes, count: entries.count)
    }

    /// Returns total byte size of cached derived tokenizer files under `<cache_directory>/tokenizers`.
    public static func tokenizersBytes(in cacheDirectory: String) -> Int {
        let root = tokenizersDirectory(in: cacheDirectory)
        return directoryBytes(at: root)
    }

    /// Evicts recorded request files older than `maxAgeSeconds` and removes oldest files first until
    /// total recorded bytes stay within `maxBytes`. Returns the number of bytes removed.
    @discardableResult
    public static func prune(
        in cacheDirectory: String,
        maxBytes: Int = defaultMaxBytes,
        maxAgeSeconds: TimeInterval = defaultMaxAgeSeconds,
        now: Date = Date()
    ) -> Int {
        let entries = recordedEntries(in: cacheDirectory)
        guard !entries.isEmpty else { return 0 }
        let manager = FileManager.default
        let cutoff = now.addingTimeInterval(-max(0, maxAgeSeconds))
        var removedBytes = 0
        var kept: [RecordedEntry] = []
        for entry in entries {
            if entry.modified < cutoff {
                if (try? manager.removeItem(at: entry.url)) != nil {
                    removedBytes += entry.bytes
                }
            } else {
                kept.append(entry)
            }
        }
        // Sort oldest first so eviction drops the earliest recordings first.
        kept.sort { left, right in
            if left.modified != right.modified { return left.modified < right.modified }
            return left.url.lastPathComponent < right.url.lastPathComponent
        }
        var totalBytes = kept.reduce(0) { $0 + $1.bytes }
        let cap = max(0, maxBytes)
        for entry in kept {
            guard totalBytes > cap else { break }
            if (try? manager.removeItem(at: entry.url)) != nil {
                totalBytes -= entry.bytes
                removedBytes += entry.bytes
            }
        }
        return removedBytes
    }

    /// Deletes all recorded request JSON files in `<cache_directory>/requests` and returns bytes cleared.
    @discardableResult
    public static func clear(in cacheDirectory: String) -> Int {
        let manager = FileManager.default
        var cleared = 0
        for entry in recordedEntries(in: cacheDirectory) {
            if (try? manager.removeItem(at: entry.url)) != nil {
                cleared += entry.bytes
            }
        }
        return cleared
    }

    /// Deletes all cached derived tokenizer files under `<cache_directory>/tokenizers` and returns bytes cleared.
    @discardableResult
    public static func clearTokenizers(in cacheDirectory: String) -> Int {
        let root = tokenizersDirectory(in: cacheDirectory)
        let manager = FileManager.default
        guard manager.fileExists(atPath: root.path) else { return 0 }
        let bytes = directoryBytes(at: root)
        guard let items = try? manager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else {
            return 0
        }
        for item in items {
            try? manager.removeItem(at: item)
        }
        return bytes
    }

    /// Metadata for one recorded request file.
    private struct RecordedEntry {
        let url: URL
        let bytes: Int
        let modified: Date
    }

    /// Lists recorded `.json` files in `<cache_directory>/requests` with size and modification date.
    private static func recordedEntries(in cacheDirectory: String) -> [RecordedEntry] {
        let root = directory(in: cacheDirectory)
        let manager = FileManager.default
        guard
            let urls = try? manager.contentsOfDirectory(
                at: root, includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey],
                options: [.skipsHiddenFiles])
        else { return [] }
        var entries: [RecordedEntry] = []
        for url in urls where url.pathExtension == "json" {
            guard
                let values = try? url.resourceValues(
                    forKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]),
                values.isRegularFile == true
            else { continue }
            entries.append(
                RecordedEntry(
                    url: url,
                    bytes: values.fileSize ?? 0,
                    modified: values.contentModificationDate ?? .distantPast))
        }
        return entries
    }

    /// Sums regular file sizes recursively under `root`.
    private static func directoryBytes(at root: URL) -> Int {
        let manager = FileManager.default
        guard manager.fileExists(atPath: root.path),
            let enumerator = manager.enumerator(
                at: root, includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
                options: [.skipsHiddenFiles])
        else { return 0 }
        var total = 0
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                values.isRegularFile == true
            else { continue }
            total += values.fileSize ?? 0
        }
        return total
    }
}
