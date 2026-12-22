import Foundation
import Security

/// One API key entry parsed from a single-line or multi-line (`LABEL:KEY`) key file.
public struct APIKeyEntry: Equatable, Sendable {
    /// Optional human-readable device label (nil for legacy single-line key files).
    public let label: String?
    /// Secret token matched against `Authorization: Bearer` or `x-api-key`.
    public let secret: String

    /// Creates one API key entry.
    public init(label: String?, secret: String) {
        self.label = label
        self.secret = secret
    }
}

/// Reads, validates, lists, adds, and revokes named per-device API keys in mode-`0600` files while
/// remaining fully backwards compatible with existing single-line key files.
public enum APIKeyStore {
    /// Parses one or more keys from `content`, supporting both legacy `KEY` lines and `LABEL:KEY` lines.
    public static func parse(_ content: String) throws -> [APIKeyEntry] {
        var entries: [APIKeyEntry] = []
        var seenLabels: Set<String> = []
        for (lineIndex, rawLine) in content.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
            .enumerated()
        {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty || line.hasPrefix("#") { continue }
            if let colon = line.firstIndex(of: ":") {
                let label = String(line[..<colon]).trimmingCharacters(in: .whitespaces)
                let secret = String(line[line.index(after: colon)...]).trimmingCharacters(in: .whitespaces)
                guard isValidLabel(label) else {
                    throw ConfigurationError(
                        message: "invalid API key label on line \(lineIndex + 1): use letters, digits, '.', '_' or '-'"
                    )
                }
                guard !secret.isEmpty else {
                    throw ConfigurationError(message: "empty API key secret for label \"\(label)\"")
                }
                guard seenLabels.insert(label).inserted else {
                    throw ConfigurationError(message: "duplicate API key label \"\(label)\"")
                }
                entries.append(APIKeyEntry(label: label, secret: secret))
            } else {
                entries.append(APIKeyEntry(label: nil, secret: line))
            }
        }
        guard !entries.isEmpty else {
            throw ConfigurationError(message: "the API key file is empty")
        }
        return entries
    }

    /// Reads and parses all API keys from `path`.
    public static func read(at path: String) throws -> [APIKeyEntry] {
        let expanded = Configuration.expand(path)
        let content: String
        do {
            content = try String(contentsOfFile: expanded, encoding: .utf8)
        } catch {
            throw ConfigurationError(message: "cannot read API key file at \(expanded): \(error)")
        }
        return try parse(content)
    }

    /// Returns the non-secret label names stored in `path` (showing `(default)` for unnamed legacy lines).
    public static func listLabels(at path: String) throws -> [String] {
        try read(at: path).map { $0.label ?? "(default)" }
    }

    /// Generates a new 256-bit random key for `label`, writes `LABEL:KEY` atomically with mode `0600`,
    /// and returns the new secret once.
    public static func add(label: String, at path: String) throws -> String {
        guard isValidLabel(label) else {
            throw ConfigurationError(
                message: "invalid key label \"\(label)\": use letters, digits, '.', '_' or '-'")
        }
        let expanded = Configuration.expand(path)
        var existingEntries: [APIKeyEntry] = []
        if FileManager.default.fileExists(atPath: expanded) {
            existingEntries = try read(at: expanded)
            if existingEntries.contains(where: { $0.label == label }) {
                throw ConfigurationError(message: "an API key labeled \"\(label)\" already exists")
            }
        }
        let secret = try generateSecret()
        existingEntries.append(APIKeyEntry(label: label, secret: secret))
        try write(existingEntries, to: expanded)
        return secret
    }

    /// Removes the key with `label` from `path`, refusing to leave zero active keys behind.
    public static func revoke(label: String, at path: String) throws {
        guard isValidLabel(label) else {
            throw ConfigurationError(message: "invalid key label \"\(label)\"")
        }
        let expanded = Configuration.expand(path)
        let existingEntries = try read(at: expanded)
        let remaining = existingEntries.filter { $0.label != label }
        guard remaining.count < existingEntries.count else {
            throw ConfigurationError(message: "no API key labeled \"\(label)\" found")
        }
        guard !remaining.isEmpty else {
            throw ConfigurationError(
                message: "cannot revoke \"\(label)\" because it is the only remaining API key")
        }
        try write(remaining, to: expanded)
    }

    /// Checks whether `label` contains only safe identifier characters (`[A-Za-z0-9._-]+`).
    public static func isValidLabel(_ label: String) -> Bool {
        guard !label.isEmpty, label.count <= 64 else { return false }
        return label.unicodeScalars.allSatisfy { scalar in
            (scalar >= "a" && scalar <= "z")
                || (scalar >= "A" && scalar <= "Z")
                || (scalar >= "0" && scalar <= "9")
                || scalar == "." || scalar == "_" || scalar == "-"
        }
    }

    /// Serializes `entries` and writes them atomically with mode `0600`.
    private static func write(_ entries: [APIKeyEntry], to path: String) throws {
        let lines = entries.map { entry -> String in
            if let label = entry.label {
                return "\(label):\(entry.secret)"
            }
            return entry.secret
        }
        let data = Data((lines.joined(separator: "\n") + "\n").utf8)
        try PrivateFile.write(data, to: path)
    }

    /// Generates a 256-bit cryptographically random hex key with an `oiu_` prefix.
    private static func generateSecret() throws -> String {
        var bytes = [UInt8](repeating: 0, count: 32)
        let status = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        guard status == errSecSuccess else {
            throw ConfigurationError(message: "cannot generate random API key (SecRandomCopyBytes status \(status))")
        }
        return "oiu_" + bytes.map { String(format: "%02x", $0) }.joined()
    }
}
