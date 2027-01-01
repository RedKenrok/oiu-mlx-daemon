import Foundation

/// Names and values that settings had before, so that an error can say what to write instead. oiu does not accept them.
enum RenamedSettings {
    /// What took the place of an old setting, and what a value of it looks like.
    private static let names: [String: (name: String, example: String)] = [
        "ssd_cache_gb": ("disk_cache", "a size such as 5GB"),
        "cache_memory_mb": ("memory_cache", "a size such as 2GB or 512MB"),
        "expert_memory_gb": ("expert_memory", "all, auto or a size such as 20GB"),
        "idle_seconds": ("exit_after", "a time such as 10m"),
        "model_idle_seconds": ("unload_after", "a time such as 5m"),
        "keep_warm_seconds": ("keep_warm", "a time such as 5m"),
    ]

    /// Old values by setting, with the value that means the same now.
    private static let values: [String: [String: String]] = [
        "embedding_storage": ["backed": "file", "resident": "memory"]
    ]

    /// The error for the old setting `key`, which may have a table in front, such as `models.NAME.ssd_cache_gb`. Returns nil for any other name.
    static func message(forKey key: String) -> String? {
        let table = key.lastIndex(of: ".").map { key[...$0] } ?? ""
        guard let current = names[String(key.dropFirst(table.count))] else { return nil }
        return "\(key) is now called \(table)\(current.name), and takes \(current.example)"
    }

    /// The error for the old flag `--flag`, or nil for any other name.
    static func message(forFlag flag: String) -> String? {
        guard let current = names[flag.replacingOccurrences(of: "-", with: "_")] else { return nil }
        return
            "--\(flag) is now called --\(current.name.replacingOccurrences(of: "_", with: "-")), and takes \(current.example)"
    }

    /// The error for an old `value` of the setting `key`, which may have a table in front. Returns nil for any other value.
    static func message(forValue value: String, key: String) -> String? {
        guard let setting = key.split(separator: ".").last, let current = values[String(setting)]?[value] else {
            return nil
        }
        return "the value \(value) of \(key) is now called \(current)"
    }
}
