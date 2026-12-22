import CryptoKit
import Foundation
import Jinja
import OIUConfig

/// Fetches a published Jinja chat template for a checkpoint whose authors ship Python chat-rendering code instead of a Jinja template.
///
/// The daemon itself never downloads files from the network. The user runs `oiu models template NAME` explicitly once, which reads `base_model` from `README.md`, downloads only a `.jinja` file from Hugging Face, saves it outside the checkpoint directory so other tools see the checkpoint unchanged, and sets `models.FOLDER.chat_template`.
public enum ChatTemplateFetcher {
    /// Injectable network fetch closure so tests verify Hugging Face discovery and saving offline.
    public typealias DataFetcher = @Sendable (URL) async throws -> (data: Data, statusCode: Int)

    /// Details reported after fetching and saving a chat template.
    public struct FetchResult: Sendable {
        public let model: String
        public let baseModel: String
        public let templatePath: String
        public let commit: String
        public let sha256: String
        public let changeStatus: String
        public let sourceURL: String
        public let savedPath: String
        public let metadataPath: String
        public let settingKey: String
        public let configPath: String
    }

    /// Minimal commit summary returned by the Hugging Face expanded tree API.
    private struct RepositoryCommitInfo: Decodable {
        let id: String
    }

    /// Minimal tree item returned by the Hugging Face model tree API.
    private struct RepositoryTreeEntry: Decodable {
        let type: String
        let path: String
        let lastCommit: RepositoryCommitInfo?
    }

    /// Minimal model metadata response returned by `/api/models/{repo}` when the tree omits `lastCommit`.
    private struct RepositoryMetadata: Decodable {
        let sha: String?
    }

    /// Maximum size accepted for a downloaded Hugging Face tree listing or Jinja template (1 MiB).
    public static let maxResponseBytes = 1024 * 1024
    /// Network timeout in seconds for `oiu models template` HTTP requests.
    public static let requestTimeoutSeconds: TimeInterval = 15

    /// Dedicated URLSession with a short 15-second request and resource timeout.
    private static let session: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = requestTimeoutSeconds
        configuration.timeoutIntervalForResource = requestTimeoutSeconds
        return URLSession(configuration: configuration)
    }()

    /// Default HTTP fetcher with a 15-second timeout and 1 MiB response size limit.
    public static let defaultFetch: DataFetcher = { url in
        var request = URLRequest(url: url)
        request.timeoutInterval = requestTimeoutSeconds
        request.setValue("oiu/\(BuildInfo.version)", forHTTPHeaderField: "User-Agent")
        let (bytes, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw ConfigurationError(message: "unexpected response from \(url.absoluteString)")
        }
        if http.expectedContentLength > Int64(maxResponseBytes) {
            throw ConfigurationError(
                message: "response from \(url.absoluteString) exceeds the 1 MiB limit")
        }
        var data = Data()
        for try await byte in bytes {
            data.append(byte)
            if data.count > maxResponseBytes {
                throw ConfigurationError(
                    message: "response from \(url.absoluteString) exceeds the 1 MiB limit")
            }
        }
        return (data, http.statusCode)
    }

    /// Extracts and validates the `base_model` repository ID from YAML front matter in `directory/README.md`.
    public static func baseModel(in directory: URL) -> String? {
        let readmeURL = directory.appendingPathComponent("README.md")
        guard let text = try? String(contentsOf: readmeURL, encoding: .utf8) else { return nil }
        return parseBaseModel(from: text)
    }

    /// Parses the first valid `base_model` repository ID from Markdown YAML front matter.
    static func parseBaseModel(from markdown: String) -> String? {
        let lines = markdown.components(separatedBy: .newlines).map {
            $0.hasSuffix("\r") ? String($0.dropLast()) : $0
        }
        guard lines.first?.trimmingCharacters(in: .whitespaces) == "---" else { return nil }
        var frontMatter: [String] = []
        var closed = false
        for line in lines.dropFirst() {
            if line.trimmingCharacters(in: .whitespaces) == "---" {
                closed = true
                break
            }
            frontMatter.append(line)
        }
        guard closed else { return nil }

        for index in frontMatter.indices {
            let trimmed = frontMatter[index].trimmingCharacters(in: .whitespaces)
            guard trimmed.hasPrefix("base_model:") else { continue }
            let remainder = trimmed.dropFirst("base_model:".count).trimmingCharacters(in: .whitespaces)
            if !remainder.isEmpty {
                // Handle inline list form such as `base_model: [Qwen/Qwen4-35B-A3B]`.
                if remainder.hasPrefix("[") && remainder.hasSuffix("]") {
                    let inner = remainder.dropFirst().dropLast()
                    for item in inner.split(separator: ",") {
                        let candidate = stripYAMLQuotes(String(item))
                        if isValidRepositoryID(candidate) { return candidate }
                    }
                    return nil
                }
                let candidate = stripYAMLQuotes(remainder)
                return isValidRepositoryID(candidate) ? candidate : nil
            }
            // Handle block list form where items appear on subsequent `- value` lines.
            for nextIndex in (index + 1)..<frontMatter.count {
                let nextLine = frontMatter[nextIndex].trimmingCharacters(in: .whitespaces)
                if nextLine.isEmpty || nextLine.hasPrefix("#") { continue }
                guard nextLine.hasPrefix("-") else { break }
                let candidate = stripYAMLQuotes(String(nextLine.dropFirst()))
                if isValidRepositoryID(candidate) { return candidate }
            }
            return nil
        }
        return nil
    }

    /// Strips whitespace and matching single or double quotes from a YAML scalar.
    private static func stripYAMLQuotes(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespaces)
        if trimmed.count >= 2,
            (trimmed.hasPrefix("\"") && trimmed.hasSuffix("\""))
                || (trimmed.hasPrefix("'") && trimmed.hasSuffix("'"))
        {
            return String(trimmed.dropFirst().dropLast())
        }
        return trimmed
    }

    /// Validates a Hugging Face repository ID (`owner/repo`) so it cannot inject path segments or URL components.
    public static func isValidRepositoryID(_ value: String) -> Bool {
        let parts = value.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return false }
        let allowed = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
        for part in parts {
            guard !part.isEmpty, part != ".", part != ".." else { return false }
            guard part.unicodeScalars.allSatisfy({ allowed.contains($0) }) else { return false }
        }
        return true
    }

    /// Validates a git commit hash (7 to 64 lowercase or uppercase hex characters).
    static func isValidCommitHash(_ value: String) -> Bool {
        guard (7...64).contains(value.count) else { return false }
        return value.allSatisfy(\.isHexDigit)
    }

    /// Resolves the Hugging Face repository to download from (`--from REPO` overrides `README.md` `base_model`).
    public static func resolveRepository(for model: Configuration, fromRepository: String? = nil) throws -> String {
        if let fromRepository {
            let trimmed = fromRepository.trimmingCharacters(in: .whitespacesAndNewlines)
            guard isValidRepositoryID(trimmed) else {
                throw ConfigurationError(message: "invalid Hugging Face repository: \(fromRepository)")
            }
            return trimmed
        }
        let directory = URL(fileURLWithPath: model.model)
        guard let base = baseModel(in: directory) else {
            throw ConfigurationError(
                message:
                    "cannot find base_model in \(directory.appendingPathComponent("README.md").path). Pass --from OWNER/REPO or set models.\(model.folderName).chat_template to a Jinja file"
            )
        }
        return base
    }

    /// Computes a lowercase SHA-256 hex digest for `data`.
    static func sha256Hex(of data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// Picks the preferred `chat_template.jinja` path from a list of repository file paths, never selecting `.py` files.
    static func selectTemplatePath(from paths: [String]) -> String? {
        let candidates = paths.filter { path in
            guard !path.hasPrefix("/"), !path.contains("..") else { return false }
            let components = path.split(separator: "/")
            guard let filename = components.last else { return false }
            return filename == "chat_template.jinja"
        }
        if candidates.contains("chat_template.jinja") {
            return "chat_template.jinja"
        }
        if candidates.contains("tokenizer-compat/chat_template.jinja") {
            return "tokenizer-compat/chat_template.jinja"
        }
        return candidates.sorted { left, right in
            if left.count != right.count { return left.count < right.count }
            return left < right
        }.first
    }

    /// Returns whether `directory` has a usable chat template from settings, `chat_template.jinja`, or `tokenizer_config.json`.
    public static func hasChatTemplate(in directory: URL, configuredPath: String?) -> Bool {
        if let configuredPath, !configuredPath.isEmpty {
            let expanded = Configuration.expand(configuredPath)
            if FileManager.default.isReadableFile(atPath: expanded) {
                return true
            }
            return false
        }
        let templateFile = directory.appendingPathComponent("chat_template.jinja")
        if FileManager.default.isReadableFile(atPath: templateFile.path) {
            return true
        }
        if let data = try? Data(contentsOf: directory.appendingPathComponent("tokenizer_config.json")),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let embedded = object["chat_template"] as? String, !embedded.isEmpty
        {
            return true
        }
        return false
    }

    /// Builds the guidance message shown in errors and `oiu status` when a checkpoint lacks a Jinja chat template.
    public static func missingTemplateMessage(for directory: URL, modelName: String, folderName: String) -> String {
        if let base = baseModel(in: directory) {
            return
                "This model has no chat template. Its authors render chats with Python code, which oiu does not run. Run `oiu models template \(modelName)` to download the Jinja template that \(base) publishes, or set `models.\(folderName).chat_template`."
        }
        return
            "This model has no chat template. Its authors render chats with Python code, which oiu does not run. Set `models.\(folderName).chat_template` to a Jinja template file."
    }

    /// Downloads `chat_template.jinja` from a pinned commit of the checkpoint's `base_model` (or explicit `--from`
    /// repository), stores the template and its `.meta.json` sidecar outside the checkpoint directory, and records
    /// `models.FOLDER.chat_template` in `settingsFile`.
    public static func fetch(
        for model: Configuration,
        settingsFile: URL,
        fromRepository: String? = nil,
        fetcher: DataFetcher = defaultFetch
    ) async throws -> FetchResult {
        let base = try resolveRepository(for: model, fromRepository: fromRepository)
        guard
            let treeURL = URL(
                string: "https://huggingface.co/api/models/\(base)/tree/main?recursive=true&expand=true")
        else {
            throw ConfigurationError(message: "invalid base_model repository: \(base)")
        }
        let (treeData, treeStatus) = try await fetcher(treeURL)
        guard treeData.count <= maxResponseBytes else {
            throw ConfigurationError(message: "file list from Hugging Face for \(base) exceeds the 1 MiB limit")
        }
        guard treeStatus == 200 else {
            throw ConfigurationError(
                message: "could not list Hugging Face repository \(base) (HTTP \(treeStatus))")
        }
        let entries: [RepositoryTreeEntry]
        do {
            entries = try JSONDecoder().decode([RepositoryTreeEntry].self, from: treeData)
        } catch {
            throw ConfigurationError(message: "unexpected file list from Hugging Face for \(base)")
        }
        let fileEntries = entries.filter { $0.type == "file" }
        guard let templatePath = selectTemplatePath(from: fileEntries.map(\.path)) else {
            throw ConfigurationError(
                message: "no chat_template.jinja found in Hugging Face repository \(base)")
        }
        // Defense in depth: never download anything other than a .jinja template file.
        guard templatePath.hasSuffix(".jinja") else {
            throw ConfigurationError(message: "refusing to download non-Jinja file \(templatePath)")
        }
        // Pin to the commit reported by the tree API, falling back to the model metadata endpoint for the repo head SHA.
        let selectedEntry = fileEntries.first { $0.path == templatePath }
        let resolvedCommit: String
        if let treeCommit = selectedEntry?.lastCommit?.id, isValidCommitHash(treeCommit) {
            resolvedCommit = treeCommit
        } else {
            guard let infoURL = URL(string: "https://huggingface.co/api/models/\(base)") else {
                throw ConfigurationError(message: "invalid repository metadata URL for \(base)")
            }
            let (infoData, infoStatus) = try await fetcher(infoURL)
            guard infoData.count <= maxResponseBytes, infoStatus == 200,
                let metadata = try? JSONDecoder().decode(RepositoryMetadata.self, from: infoData),
                let sha = metadata.sha, isValidCommitHash(sha)
            else {
                throw ConfigurationError(
                    message: "could not determine a fixed commit hash for Hugging Face repository \(base)")
            }
            resolvedCommit = sha
        }
        guard
            let rawURL = URL(
                string: "https://huggingface.co/\(base)/raw/\(resolvedCommit)/\(templatePath)")
        else {
            throw ConfigurationError(message: "invalid template URL for \(base)/\(templatePath)")
        }
        let (templateData, templateStatus) = try await fetcher(rawURL)
        guard templateData.count <= maxResponseBytes else {
            throw ConfigurationError(
                message: "template \(templatePath) from \(base) exceeds the 1 MiB limit")
        }
        guard templateStatus == 200 else {
            throw ConfigurationError(
                message: "could not download \(templatePath) from \(base) at \(resolvedCommit) (HTTP \(templateStatus))"
            )
        }
        guard let templateText = String(data: templateData, encoding: .utf8), !templateText.isEmpty else {
            throw ConfigurationError(message: "downloaded template from \(base)/\(templatePath) is empty or not UTF-8")
        }
        do {
            _ = try Template(templateText, with: .init(lstripBlocks: true, trimBlocks: true))
        } catch {
            throw ConfigurationError(
                message: "downloaded template from \(base)/\(templatePath) is not valid Jinja: \(error)")
        }

        let digest = sha256Hex(of: templateData)

        // Save outside the checkpoint folder so oMLX and other tools see the checkpoint untouched.
        let templatesDirectory = settingsFile.deletingLastPathComponent().appendingPathComponent(
            "templates", isDirectory: true)
        let destination = templatesDirectory.appendingPathComponent("\(model.folderName).jinja")
        let metadataPath = destination.path + ".meta.json"
        let previousDigest = (try? Data(contentsOf: destination)).map(sha256Hex(of:))
        let changeStatus: String
        if let previousDigest {
            changeStatus = previousDigest == digest ? "unchanged" : "updated"
        } else {
            changeStatus = "created"
        }

        try PrivateFile.write(templateData, to: destination.path)
        let metadataPayload: [String: String] = [
            "repository": base,
            "path": templatePath,
            "commit": resolvedCommit,
            "sha256": digest,
        ]
        let metadataData = try JSONSerialization.data(
            withJSONObject: metadataPayload, options: [.prettyPrinted, .sortedKeys])
        try PrivateFile.write(metadataData, to: metadataPath)

        let settingKey = "models.\(model.folderName).chat_template"
        try Settings.edit(file: settingsFile, arguments: [settingKey, destination.path], unset: false)
        return FetchResult(
            model: model.resolvedModelID,
            baseModel: base,
            templatePath: templatePath,
            commit: resolvedCommit,
            sha256: digest,
            changeStatus: changeStatus,
            sourceURL: "https://huggingface.co/\(base)/blob/\(resolvedCommit)/\(templatePath)",
            savedPath: destination.path,
            metadataPath: metadataPath,
            settingKey: settingKey,
            configPath: settingsFile.path)
    }
}
