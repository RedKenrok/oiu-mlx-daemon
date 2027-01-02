import Foundation
import OIUProtocol
import TOMLDecoder

/// Inspection uses the LaunchAgent's saved arguments unless the user selects another file.
public struct Settings {
    public let file: URL
    public let flags: [String: String]
    public let stored: [String: Any]
    public let configuration: Configuration
    /// The environment variables of the program to which the settings belong: the LaunchAgent, or the shell without one.
    public let environment: [String: String]
    /// Whether the settings are those of the LaunchAgent.
    private let isInstalled: Bool

    /// Keep the command descriptions and writable scalar types derived from `SettingDescriptor.all`.
    public static var fields: [String: (value: any Sendable, purpose: String)] {
        Dictionary(
            uniqueKeysWithValues: SettingDescriptor.all
                .filter { !$0.scopes.isDisjoint(with: [.global, .tls, .http]) }
                .map { ($0.key, ($0.defaultValue(), $0.purpose)) })
    }

    /// Resolve relative paths from the working directory recorded at installation. `shell` holds the variables of this process, which launchd does not pass on.
    public init(
        explicit: String?, installed: [String: Any]? = nil,
        shell: [String: String] = ProcessInfo.processInfo.environment
    ) throws {
        var overrides: [String: String] = [:]
        let working = installed?["WorkingDirectory"] as? String ?? FileManager.default.currentDirectoryPath
        if explicit == nil, let arguments = installed?["ProgramArguments"] as? [String] {
            var iterator = arguments.dropFirst(2).makeIterator()
            while let argument = iterator.next() {
                guard argument.hasPrefix("--") else { continue }
                let body = argument.dropFirst(2)
                if let equals = body.firstIndex(of: "=") {
                    let key = String(body[..<equals]).replacingOccurrences(of: "-", with: "_")
                    overrides[key] = String(body[body.index(after: equals)...])
                } else if let value = iterator.next() {
                    let key = String(body).replacingOccurrences(of: "-", with: "_")
                    overrides[key] = value
                }
            }
        }
        let savedPath = overrides.removeValue(forKey: "config")
        let directory = URL(fileURLWithPath: Configuration.expand("~/.config/oiu"))
        if let explicit {
            file = URL(fileURLWithPath: Configuration.expand(explicit))
        } else if let savedPath {
            file =
                URL(
                    fileURLWithPath: Configuration.expand(savedPath),
                    relativeTo: URL(fileURLWithPath: working, isDirectory: true)
                ).absoluteURL
        } else {
            file = Configuration.settingsFile(in: directory)
        }
        flags = overrides
        stored = try Configuration.readSettings(at: file)
        isInstalled = explicit == nil && installed != nil
        environment = isInstalled ? installed?["EnvironmentVariables"] as? [String: String] ?? [:] : shell
        var resolved = try Configuration.resolve(values: stored, flags: overrides, environment: environment)
        if isInstalled {
            let base = URL(fileURLWithPath: working, isDirectory: true)
            /// launchd runs relative paths under the install directory, even when inspection runs elsewhere.
            func absolute(_ path: String) -> String {
                URL(fileURLWithPath: path, relativeTo: base).standardizedFileURL.path
            }
            if !resolved.model.isEmpty, CheckpointName(setting: resolved.model) == nil {
                resolved.model = absolute(resolved.model)
            }
            resolved.searchDirectory = absolute(resolved.searchDirectory)
            resolved.modelsDirectory = resolved.modelsDirectory.map(absolute)
            resolved.cacheDirectory = absolute(resolved.cacheDirectory)
            resolved.socket = absolute(resolved.socket)
            if var tls = resolved.tls {
                tls.key = absolute(tls.key)
                tls.certificate = absolute(tls.certificate)
                tls.apiKeyFile = absolute(tls.apiKeyFile)
                resolved.tls = tls
            }
            if var http = resolved.http {
                http.apiKeyFile = absolute(http.apiKeyFile)
                resolved.http = http
            }
        }
        configuration = resolved
    }

    /// Split at the final dot because checkpoint names often include a version number.
    public static func profileKey(_ key: String) -> (folder: String, field: String)? {
        guard key.hasPrefix("models."), let separator = key.lastIndex(of: "."),
            key.distance(from: key.startIndex, to: separator) > 7
        else { return nil }
        let field = String(key[key.index(after: separator)...])
        guard SettingDescriptor.knownProfileKeys.contains(field) else { return nil }
        return (String(key[..<separator].dropFirst(7)), field)
    }

    /// Show `basic` settings first, then `tuning` settings, then per-model profile rows, so
    /// everyday options are easy to find and a stored flag cannot silently mask an edit.
    public func report(key requested: String?, describe: Bool) throws -> [[String: Any]] {
        let profiles = stored["models"] as? [String: [String: Any]] ?? [:]
        let catalog = try? ModelCatalog(configuration)
        let globalDescriptors = SettingDescriptor.all.filter { !$0.scopes.isDisjoint(with: [.global, .tls, .http]) }
        var keys =
            globalDescriptors.filter { $0.group == .basic }.map(\.key)
            + globalDescriptors.filter { $0.group == .tuning }.map(\.key)
        let effective = ["model_id", "context_window", "temperature", "draft_model", "chat_template"]
        for folder in Set(profiles.keys).union(catalog?.models.map(\.settingsName) ?? []).sorted() {
            let model = catalog?.models.first { $0.settingsName == folder }
            var fields = Set(profiles[folder]?.keys.map { $0 } ?? []).union(model == nil ? [] : effective)
            // The global row shows the default of the Mac, so a model with another default needs its own row.
            if model?.sources["prefill_step_size"] == "large dense model" { fields.insert("prefill_step_size") }
            // The global row only says `auto`, so each model shows the number that it gets.
            if model?.sources["kv_bits"] == "auto" { fields.insert("kv_bits") }
            keys += fields.sorted().map { "models.\(folder).\($0)" }
        }
        if let requested, !keys.contains(requested), Self.profileKey(requested) == nil {
            if let message = RenamedSettings.message(forKey: requested) { throw ConfigurationError(message: message) }
            throw ConfigurationError(message: "unknown setting: \(requested)")
        }
        let tls = stored["tls"] as? [String: Any] ?? [:]
        let http = stored["http"] as? [String: Any] ?? [:]
        return (requested.map { [$0] } ?? keys).compactMap { key in
            let profile = Self.profileKey(key)
            let name = profile?.field ?? key
            guard let descriptor = SettingDescriptor.descriptor(for: name, isProfile: profile != nil) else {
                return nil
            }
            var row: [String: Any] = ["key": key, "group": descriptor.group.rawValue]
            if describe || requested != nil { row["description"] = descriptor.purpose }
            if let profile, let model = catalog?.model(table: profile.folder),
                let (value, source) = describeEffective(name, of: model)
            {
                row["value"] = value
                row["source"] = source
                return row
            }
            let flag = name.replacingOccurrences(of: ".", with: "_")
            var saved: Any?
            if key.hasPrefix("tls.") {
                saved = tls[String(key.dropFirst(4))]
            } else if key.hasPrefix("http.") {
                saved = http[String(key.dropFirst(5))]
            } else {
                saved = stored[name]
            }
            if let profile {
                if name == "model_id" { saved = nil }
                saved = profiles[profile.folder]?[name] ?? saved
            }
            // The full name of a model is looked up in the directory, so that one still counts then.
            let usesDirectory = configuration.model.isEmpty || CheckpointName(setting: configuration.model) != nil
            let masked =
                (flags["model"] != nil && key == "models_directory" && !usesDirectory)
                || (flags["models_directory"] != nil && ["model", "model_id"].contains(key))
            let defaultVal = descriptor.defaultValue()
            var value: Any = masked ? "" : (flags[flag] ?? saved ?? defaultVal)
            if defaultVal is Int, let number = Int(String(describing: value)) { value = number }
            if defaultVal is Double, let number = Double(String(describing: value)) { value = number }
            if defaultVal is Bool, let boolean = Bool(String(describing: value)) { value = boolean }
            switch descriptor.valueType {
            case .size, .time: value = descriptor.valueType.canonical(String(describing: value))
            default: break
            }
            row["value"] = value
            row["source"] = masked || flags[flag] != nil ? "LaunchAgent" : saved != nil ? file.path : "default"
            if key == "model_id", !configuration.model.isEmpty { row["value"] = configuration.resolvedModelID }
            if key == "temperature", flags[flag] == nil, saved == nil {
                row["value"] = ""
                row["source"] = "default: each checkpoint's generation_config.json, then 0.7"
            }
            if key == "tls.port", configuration.tls == nil { row["value"] = "" }
            if key == "http.port", configuration.http == nil { row["value"] = "" }
            if key == "models_directory", !usesDirectory {
                row["value"] = ""
            } else if key == "models_directory", let cache = configuration.defaultCache {
                row["value"] = cache.path
                row["source"] = cache.variable.map { isInstalled ? "\($0) in the LaunchAgent" : $0 } ?? "default"
            }
            return row
        }
    }

    /// The value a checkpoint really gets after profiles, flags and its own files, with a readable source.
    func describeEffective(_ name: String, of model: Configuration) -> (Any, String)? {
        let table = model.settingsSources[name] ?? model.settingsName
        let profile = "\(file.path) [models.\(OrderedJSON.string(table).serialized)]"
        /// Translate the resolver's source names into the place the user can edit.
        func place(_ source: String?) -> String {
            switch source {
            case "flag": return "LaunchAgent"
            case "file": return file.path
            case "profile": return profile
            case "checkpoint": return "checkpoint limit in config.json"
            case "auto": return "auto"
            case "draft_model": return "config.json of the draft model"
            case "generation_config.json": return "generation_config.json"
            case "large dense model": return "default for large dense models"
            default: return "default"
            }
        }
        switch name {
        case "model_id":
            return (
                model.resolvedModelID,
                model.modelID != nil ? profile : model.name.owner == nil ? "folder name" : "repository name"
            )
        case "context_window":
            return (model.contextWindow, place(model.sources[name]))
        case "temperature":
            let folder = URL(fileURLWithPath: model.model)
            let value = model.temperature ?? ModelCatalog.declaredTemperature(modelDirectory: folder) ?? 0.7
            return (value, place(model.sources[name]))
        case "chat_template":
            guard let chatTemplate = model.chatTemplate else {
                let folder = URL(fileURLWithPath: model.model)
                let found = try? ChatTemplateLookup.find(in: folder, configuredPath: nil)
                return (found?.file.path ?? "", found == nil ? "none" : "checkpoint")
            }
            let expanded = Configuration.expand(chatTemplate)
            let metadataURL = URL(fileURLWithPath: expanded + ".meta.json")
            if let data = try? Data(contentsOf: metadataURL),
                let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                let commit = meta["commit"] as? String, !commit.isEmpty,
                let sha256 = meta["sha256"] as? String, !sha256.isEmpty
            {
                return (chatTemplate, "\(profile) (commit \(commit), sha256 \(sha256))")
            }
            return (chatTemplate, profile)
        case "draft_model":
            let folder = URL(fileURLWithPath: model.model)
            switch ModelCatalog.resolveDrafterSource(
                for: folder, configuredDraftModel: model.draftModel, mtpEnabled: model.mtp)
            {
            case .disabled:
                if let configured = model.draftModel {
                    return (configured, "\(profile) (off because drafting leaves out mtp)")
                }
                return ("", "off (drafting leaves out mtp)")
            case .configured(let directory):
                return (directory.path, profile)
            case .auxiliaryFile(let directory, let relativePath):
                return (directory.appendingPathComponent(relativePath).path, "checkpoint (\(relativePath))")
            case .embedded(let directory):
                return (directory.path, "checkpoint (embedded MTP head)")
            case .none:
                return ("", "none")
            }
        case "max_output_tokens":
            return (model.maxOutputTokens, place(model.sources[name]))
        case "prefill_step_size":
            return (model.prefillStepSize, place(model.sources[name]))
        case "snapshot_interval":
            return (model.snapshotInterval, place(model.sources[name]))
        case "memory_cache":
            return (model.memoryCache.description, place(model.sources[name]))
        case "disk_cache":
            return (model.diskCache.description, place(model.sources[name]))
        case "drafting":
            return (
                model.drafting.isEmpty ? "none" : model.drafting.joined(separator: ","), place(model.sources[name])
            )
        case "mtp_drafts":
            return (model.mtpDrafts, place(model.sources[name]))
        case "kv_bits":
            return (model.kvBits ?? "auto", place(model.sources[name]))
        case "prefill_bits":
            return (model.prefillBits, place(model.sources[name]))
        case "prompt_kernels":
            return (
                model.promptKernels.isEmpty ? "none" : model.promptKernels.joined(separator: ","),
                place(model.sources[name])
            )
        case "embedding_storage":
            return (model.embeddingStorage.rawValue, place(model.sources[name]))
        case "expert_memory":
            return (model.expertMemory.description, place(model.sources[name]))
        case "mtp_expert_streaming":
            return (model.mtpExpertStreaming, place(model.sources[name]))
        case "wire_memory":
            return (model.wireMemory, place(model.sources[name]))
        case "keep_warm":
            return (model.keepWarm.description, place(model.sources[name]))
        case "keep_warm_on_battery":
            return (model.keepWarmOnBattery, place(model.sources[name]))
        case "preload":
            return (model.preload, place(model.sources[name]))
        case "unload_after":
            return (model.unloadAfter.description, place(model.sources[name]))
        default:
            return nil
        }
    }

    /// Returns the scalar default and description for a global or per-model setting key from `SettingDescriptor`.
    public static func fieldDefinition(for name: String, isProfile: Bool) -> (value: any Sendable, purpose: String)? {
        guard let descriptor = SettingDescriptor.descriptor(for: name, isProfile: isProfile) else { return nil }
        return (descriptor.defaultValue(), descriptor.purpose)
    }

    /// Acquires an exclusive advisory `flock` on a sibling lock file while editing `target` so
    /// concurrent commands (`settings set`, `remote`, `calibrate`, `models template`) never lose edits.
    private static func withSettingsLock<T>(for target: URL, _ body: () throws -> T) throws -> T {
        let directory = target.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let lockPath = directory.appendingPathComponent(".\(target.lastPathComponent).lock").path
        let descriptor = open(lockPath, O_CREAT | O_RDWR, 0o600)
        guard descriptor >= 0 else {
            throw ConfigurationError(message: "cannot lock settings file \(target.path)")
        }
        defer {
            flock(descriptor, LOCK_UN)
            close(descriptor)
        }
        guard flock(descriptor, LOCK_EX) == 0 else {
            throw ConfigurationError(message: "cannot acquire lock for settings file \(target.path)")
        }
        return try body()
    }

    /// Edit scalar settings together under a file lock so a TLS listener can be configured in one
    /// valid write and concurrent editors never overwrite each other's changes.
    /// Returns true if the file changed, or false if the edit left every value identical. `environment` decides where the Hugging Face cache is, in which the names of models are checked.
    @discardableResult
    public static func edit(
        file: URL, arguments: [String], unset: Bool,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> Bool {
        guard !arguments.isEmpty, unset || arguments.count.isMultiple(of: 2) else {
            throw ConfigurationError(message: "expected settings set KEY VALUE ... or settings unset KEY ...")
        }
        guard file.pathExtension.lowercased() != "json" else {
            throw ConfigurationError(message: "edit legacy JSON by hand or select a TOML file with --config")
        }
        let target = try resolveWritableTarget(for: file)
        return try withSettingsLock(for: target) {
            let manager = FileManager.default
            let existed = manager.fileExists(atPath: target.path)
            let originalData = existed ? try Data(contentsOf: target) : Data()
            let source = String(decoding: originalData, as: UTF8.self)
            var text = source
            var touchedModelKeys = false
            var tablesToSet: Set<String> = []
            var iterator = arguments.makeIterator()
            while let key = iterator.next() {
                let profile = profileKey(key)
                let name = profile?.field ?? key
                guard let descriptor = SettingDescriptor.descriptor(for: name, isProfile: profile != nil)
                else {
                    throw ConfigurationError(message: RenamedSettings.message(forKey: key) ?? "unknown setting: \(key)")
                }
                if key == "model" || key == "models_directory" || profile != nil {
                    touchedModelKeys = true
                }
                var literal: String?
                if !unset, let input = iterator.next() {
                    literal = try descriptor.valueType.tomlLiteral(for: input, key: key)
                    if let profile { tablesToSet.insert(profile.folder) }
                }
                text = try replacing(key, with: literal, in: text)
            }
            let values = try Configuration.parseTOML(text)
            let resolved = try Configuration.resolve(values: values, flags: [:], environment: environment)
            // Always validate every per-model profile setting even in single-model mode so `settings set`
            // never saves a value that `serve` refuses on the next start.
            for (table, profileSettings) in resolved.profiles {
                try ModelCatalog.validateProfileSettings(table: table, settings: profileSettings)
            }
            // Only run model directory discovery when the edit touches model selection or per-model profiles,
            // so a folder without models never blocks unrelated edits such as `exit_after`.
            if touchedModelKeys, let directory = resolved.modelsDirectory,
                values["models_directory"] != nil || manager.fileExists(atPath: directory)
            {
                let catalog = try ModelCatalog(resolved)
                // The daemon only warns about such a table, but here the name is most likely a typing mistake.
                for table in tablesToSet.sorted() {
                    guard let reason = catalog.unappliedTables[table] else { continue }
                    throw ConfigurationError(message: "cannot set models.\(table): \(reason)")
                }
            }
            if existed, text == source {
                return false
            }
            // Re-verify the target file was not modified outside the lock since we read it.
            let currentData =
                manager.fileExists(atPath: target.path) ? (try? Data(contentsOf: target)) ?? Data() : Data()
            guard currentData == originalData else {
                throw ConfigurationError(
                    message: "settings file \(target.path) changed during edit; retry the command")
            }
            try manager.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(text.utf8).write(to: target, options: .atomic)
            return true
        }
    }

    /// Resolves any symlink on `file` or its parent folders so dotfile managers (GNU Stow, chezmoi,
    /// Home Manager) keep their symlinks intact, refusing any symlink or ancestor directory owned
    /// by another user or writable by group or others.
    public static func resolveWritableTarget(for file: URL) throws -> URL {
        let standardized = file.standardizedFileURL
        let resolved = standardized.resolvingSymlinksInPath()
        let isSymlinked = resolved.path != standardized.path
        guard isSymlinked else { return standardized }

        // Check ownership of the link itself when `file` itself is a symlink.
        var linkStat = stat()
        let currentUID = getuid()
        if lstat(standardized.path, &linkStat) == 0, (linkStat.st_mode & S_IFMT) == S_IFLNK {
            guard linkStat.st_uid == currentUID || linkStat.st_uid == 0 else {
                throw ConfigurationError(message: "refusing symlink \(file.path): not owned by current user or root")
            }
        }
        // Check every existing ancestor directory along the resolved target path.
        var current = resolved.deletingLastPathComponent()
        var visited: Set<String> = []
        while visited.insert(current.path).inserted {
            var dirStat = stat()
            if lstat(current.path, &dirStat) == 0 {
                guard dirStat.st_uid == currentUID || dirStat.st_uid == 0 else {
                    throw ConfigurationError(
                        message:
                            "refusing symlink target \(resolved.path): directory \(current.path) is not owned by current user or root"
                    )
                }
                let stickySystemTemp =
                    (dirStat.st_mode & S_ISVTX) != 0 && (current.path == "/tmp" || current.path == "/private/tmp")
                if !stickySystemTemp, (dirStat.st_mode & (S_IWGRP | S_IWOTH)) != 0 {
                    throw ConfigurationError(
                        message:
                            "refusing symlink target \(resolved.path): directory \(current.path) is writable by group or others"
                    )
                }
            }
            if current.path == "/" { break }
            current.deleteLastPathComponent()
        }
        return resolved
    }

    /// Limit automatic edits to plain keys and single-line values so unrelated tables and comments survive.
    private static func replacing(_ key: String, with literal: String?, in source: String) throws -> String {
        let profile = profileKey(key)
        let table =
            profile.map { "models." + OrderedJSON.string($0.folder).serialized }
            ?? (key.hasPrefix("tls.") ? "tls" : key.hasPrefix("http.") ? "http" : "")
        let name = String(key.split(separator: ".").last!)
        var lines = source.components(separatedBy: "\n")
        var section = ""
        var insert: Int? = table.isEmpty ? 0 : nil
        for index in lines.indices {
            let line = lines[index].trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("#") { continue }
            if line.contains("\"\"\"") || line.contains("'''") {
                throw ConfigurationError(message: "edit multiline TOML by hand")
            }
            if line.hasPrefix("[") {
                section = String(line.dropFirst().prefix(while: { $0 != "]" })).trimmingCharacters(in: .whitespaces)
                if let profile, section == "models." + profile.folder || section == "models.'" + profile.folder + "'" {
                    section = table
                }
                if section == table { insert = index + 1 }
                continue
            }
            guard let equals = line.firstIndex(of: "=") else { continue }
            let existing = line[..<equals].trimmingCharacters(in: .whitespaces)
            guard (section == table && existing == name) || (section.isEmpty && existing == key) else { continue }
            let tail = String(line[line.index(after: equals)...])
            let comment =
                tail.indices.first { position in
                    tail[position] == "#" && (try? TOMLTable(source: "value = " + tail[..<position])) != nil
                }.map { String(tail[$0...]) } ?? ""
            if let literal {
                lines[index] = existing + " = " + literal + (comment.isEmpty ? "" : " " + comment)
            } else if comment.isEmpty {
                lines.remove(at: index)
            } else {
                lines[index] = comment
            }
            return lines.joined(separator: "\n")
        }
        if let literal {
            let assignment = name + " = " + literal
            if let insert {
                lines.insert(assignment, at: insert)
            } else {
                lines.append("[\(table)]\n" + assignment + "\n")
            }
        }
        return lines.joined(separator: "\n")
    }
}
