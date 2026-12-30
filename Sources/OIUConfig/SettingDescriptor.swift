import Foundation
import OIUProtocol

/// Groups settings into everyday options (`basic`) and advanced knobs (`tuning`).
public enum SettingGroup: String, Sendable, Equatable {
    case basic
    case tuning
}

/// Where a setting key may be written in `config.toml` or CLI flags.
public enum SettingScope: Hashable, Sendable {
    case global
    case profile
    case tls
    case http
}

/// How a running daemon handles a change to this setting during `oiu reload` (`SIGHUP`).
public enum SettingReloadBehavior: String, Sendable, Equatable {
    /// Applied immediately to new requests, listeners, or timers without restarting.
    case immediate
    /// Drains the running request and exits so launchd starts a fresh daemon with the new setting.
    case restartDaemon
    /// Managed by launchd sockets; requires `oiu install` to take effect.
    case reinstallLaunchAgent
}

/// Value type and validation rule for a single setting.
public enum SettingValueType: Sendable, Equatable {
    case string(allowEmpty: Bool)
    case bool
    case int(min: Int, max: Int?)
    /// One of the listed numbers, or also `auto`.
    case intSet([Int], allowsAuto: Bool = false)
    case double(min: Double, max: Double?)
    /// A number above `above`, or one of `words`.
    case doubleOrWord(above: Double, words: [String])
    case enumeration([String])
    case stringList(allowed: [String])

    /// Validates raw string `input` for `key`, throwing `ConfigurationError` on mismatch.
    public func validate(_ input: String, key: String) throws {
        switch self {
        case .string(let allowEmpty):
            if !allowEmpty, input.isEmpty {
                throw ConfigurationError(message: "\(key) is empty")
            }
        case .bool:
            guard Bool(input) != nil else {
                throw ConfigurationError(message: "\(key) must be true or false")
            }
        case .int(let minimum, let maximum):
            guard let number = Int(input) else {
                throw ConfigurationError(message: "\(key) must be an integer")
            }
            if let maximum {
                guard (minimum...maximum).contains(number) else {
                    throw ConfigurationError(message: "\(key) must be from \(minimum) to \(maximum)")
                }
            } else if number < minimum {
                if minimum == 1 {
                    throw ConfigurationError(message: "\(key) must be at least 1")
                }
                throw ConfigurationError(message: "\(key) must be at least \(minimum)")
            }
        case .intSet(let allowed, let allowsAuto):
            guard (allowsAuto && input == "auto") || Int(input).map(allowed.contains) == true else {
                let list = allowed.map(String.init).joined(separator: " or ")
                throw ConfigurationError(message: "\(key) must be \(allowsAuto ? "auto, " : "")\(list)")
            }
        case .double(let minimum, let maximum):
            guard let number = Double(input), number.isFinite else {
                throw ConfigurationError(message: "\(key) must be a finite number")
            }
            if let maximum {
                guard (minimum...maximum).contains(number) else {
                    throw ConfigurationError(message: "\(key) must be between \(minimum) and \(maximum)")
                }
            } else if number < minimum {
                throw ConfigurationError(message: "\(key) must be a number of at least \(minimum)")
            }
        case .doubleOrWord(let bound, let words):
            guard words.contains(input) || Double(input).map({ $0.isFinite && $0 > bound }) == true else {
                let list = words.joined(separator: ", ")
                throw ConfigurationError(message: "\(key) must be \(list) or a number above \(Int(bound))")
            }
        case .enumeration(let allowed):
            guard allowed.contains(input) else {
                let list =
                    allowed.count > 1
                    ? allowed.dropLast().joined(separator: ", ") + " or " + allowed.last!
                    : (allowed.first ?? "")
                throw ConfigurationError(message: "\(key) must be \(list)")
            }
        case .stringList(let allowed):
            _ = try Configuration.parseAllowedList(input, allowed: allowed, key: key)
        }
    }

    /// Formats a TOML literal for `input` after validation, used by `Settings.edit`.
    public func tomlLiteral(for input: String, key: String) throws -> String {
        try validate(input, key: key)
        switch self {
        case .bool:
            return Bool(input)! ? "true" : "false"
        case .int:
            return String(Int(input)!)
        case .intSet:
            return Int(input).map { String($0) } ?? OrderedJSON.string(input).serialized
        case .double:
            return String(Double(input)!)
        case .doubleOrWord:
            return Double(input).map { String($0) } ?? OrderedJSON.string(input).serialized
        case .string, .enumeration:
            return OrderedJSON.string(input).serialized
        case .stringList(let allowed):
            let items = try Configuration.parseAllowedList(input, allowed: allowed, key: key)
            let formatted = items.map { OrderedJSON.string($0).serialized }.joined(separator: ", ")
            return "[\(formatted)]"
        }
    }

    /// Short argument placeholder used in generated `--help` and man page synopses.
    public var placeholder: String {
        switch self {
        case .bool: return "true|false"
        case .int: return "N"
        case .intSet(let allowed, let allowsAuto):
            return ((allowsAuto ? ["auto"] : []) + allowed.map(String.init)).joined(separator: "|")
        case .double: return "T"
        case .doubleOrWord(_, let words): return (words + ["N"]).joined(separator: "|")
        case .enumeration(let allowed): return allowed.joined(separator: "|")
        case .string: return "VALUE"
        case .stringList: return "LIST"
        }
    }
}

/// Single authoritative description of one configuration setting, driving parsing, validation,
/// `oiu settings`, `--help`, shell completions, the generated configuration reference, the man page,
/// and `oiu reload` classification.
public struct SettingDescriptor: Sendable {
    /// Canonical dot-separated key (for example `"context_window"`, `"tls.port"`, `"http.insecure_address"`).
    public let key: String
    /// CLI flag name without leading `--`, or nil for profile-only keys.
    public let flag: String?
    /// Normalized underscore flag key used internally during flag parsing.
    public var flagKey: String? { flag?.replacingOccurrences(of: "-", with: "_") }
    /// Leaf key inside its TOML table (for example `"port"` for `"tls.port"`).
    public var leafKey: String {
        key.split(separator: ".").last.map(String.init) ?? key
    }
    public let valueType: SettingValueType
    public let defaultDisplay: String
    public let defaultValue: @Sendable () -> any Sendable
    public let scopes: Set<SettingScope>
    public let group: SettingGroup
    public let reloadBehavior: SettingReloadBehavior
    public let purpose: String
    public let placeholderOverride: String?

    /// Creates a setting descriptor entry.
    public init(
        key: String,
        flag: String?,
        valueType: SettingValueType,
        defaultDisplay: String,
        defaultValue: @escaping @Sendable () -> any Sendable,
        scopes: Set<SettingScope>,
        group: SettingGroup,
        reloadBehavior: SettingReloadBehavior,
        purpose: String,
        placeholderOverride: String? = nil
    ) {
        self.key = key
        self.flag = flag
        self.valueType = valueType
        self.defaultDisplay = defaultDisplay
        self.defaultValue = defaultValue
        self.scopes = scopes
        self.group = group
        self.reloadBehavior = reloadBehavior
        self.purpose = purpose
        self.placeholderOverride = placeholderOverride
    }

    /// Complete ordered table of every oiu setting (`basic` first, then `tuning`, then profile-only keys).
    public static let all: [SettingDescriptor] = [
        // MARK: Basic settings
        SettingDescriptor(
            key: "model", flag: "model", valueType: .string(allowEmpty: true), defaultDisplay: "none",
            defaultValue: { "" }, scopes: [.global], group: .basic, reloadBehavior: .restartDaemon,
            purpose: "Path to one MLX checkpoint folder, with config.json, weights and tokenizer.",
            placeholderOverride: "DIR"),
        SettingDescriptor(
            key: "models_directory", flag: "models-directory", valueType: .string(allowEmpty: true),
            defaultDisplay: "`~/Models` when `model` is unset",
            defaultValue: { Configuration.defaultModelsDirectory }, scopes: [.global], group: .basic,
            reloadBehavior: .restartDaemon,
            purpose: "Parent directory of MLX checkpoints, used when model is unset.",
            placeholderOverride: "DIR"),
        SettingDescriptor(
            key: "model_id", flag: "model-id", valueType: .string(allowEmpty: false), defaultDisplay: "none",
            defaultValue: { "" }, scopes: [.global, .profile], group: .basic, reloadBehavior: .restartDaemon,
            purpose: "Alias listed by /v1/models instead of the checkpoint folder name.",
            placeholderOverride: "NAME"),
        SettingDescriptor(
            key: "context_window", flag: "context-window", valueType: .int(min: 1, max: nil),
            defaultDisplay: "32768, or 65536 on a Mac with 32 GB or more",
            defaultValue: { Configuration().contextWindow }, scopes: [.global, .profile], group: .basic,
            reloadBehavior: .restartDaemon,
            purpose: "Maximum prompt and answer tokens combined, capped at the checkpoint's limit."),
        SettingDescriptor(
            key: "max_output_tokens", flag: "max-output-tokens", valueType: .int(min: 1, max: nil),
            defaultDisplay: "16384",
            defaultValue: { Configuration().maxOutputTokens }, scopes: [.global, .profile], group: .basic,
            reloadBehavior: .immediate,
            purpose: "Default output token limit for requests that send no max_tokens or max_output_tokens."),
        SettingDescriptor(
            key: "temperature", flag: "temperature", valueType: .double(min: 0, max: nil),
            defaultDisplay: "checkpoint `generation_config.json`, then 0.7",
            defaultValue: { 0.7 }, scopes: [.global, .profile], group: .basic, reloadBehavior: .immediate,
            purpose: "Sampling temperature when a request sends none."),
        SettingDescriptor(
            key: "idle_seconds", flag: "idle-seconds", valueType: .int(min: Configuration.minimumIdleSeconds, max: nil),
            defaultDisplay: "600",
            defaultValue: { Configuration().idleSeconds }, scopes: [.global], group: .basic,
            reloadBehavior: .immediate,
            purpose: "Seconds without generation before an idle LaunchAgent exits."),
        SettingDescriptor(
            key: "model_idle_seconds", flag: "model-idle-seconds", valueType: .int(min: 0, max: nil),
            defaultDisplay: "300 (capped at `idle_seconds`)",
            defaultValue: { Configuration().modelIdleSeconds }, scopes: [.global, .profile], group: .basic,
            reloadBehavior: .immediate,
            purpose: "Seconds without generation before unloading model weights; zero disables unloading."),
        SettingDescriptor(
            key: "preload", flag: "preload", valueType: .bool, defaultDisplay: "false",
            defaultValue: { Configuration().preload }, scopes: [.global, .profile], group: .basic,
            reloadBehavior: .restartDaemon,
            purpose: "Load the model at startup instead of waiting for the first generation request."),
        SettingDescriptor(
            key: "ssd_cache_gb", flag: "ssd-cache-gb", valueType: .int(min: 0, max: nil),
            defaultDisplay: "5",
            defaultValue: { Configuration().ssdCacheGB }, scopes: [.global, .profile], group: .basic,
            reloadBehavior: .immediate,
            purpose: "Shared SSD prompt cache budget in GB; zero disables SSD persistence globally or per model."),
        SettingDescriptor(
            key: "memory_guard", flag: "memory-guard",
            valueType: .enumeration(["safe", "balanced", "aggressive", "off"]), defaultDisplay: "`balanced`",
            defaultValue: { Configuration().memoryGuard.rawValue }, scopes: [.global], group: .basic,
            reloadBehavior: .immediate,
            purpose: "How much memory pressure the daemon accepts before refusing prompts or freeing caches."),
        SettingDescriptor(
            key: "socket", flag: "socket", valueType: .string(allowEmpty: false), defaultDisplay: "`~/run/oiu.sock`",
            defaultValue: { Configuration().socket }, scopes: [.global], group: .basic,
            reloadBehavior: .reinstallLaunchAgent,
            purpose: "Unix socket path.", placeholderOverride: "PATH"),
        SettingDescriptor(
            key: "cache_directory", flag: "cache-directory", valueType: .string(allowEmpty: false),
            defaultDisplay: "`~/Library/Caches/oiu`",
            defaultValue: { Configuration().cacheDirectory }, scopes: [.global], group: .basic,
            reloadBehavior: .restartDaemon,
            purpose: "Directory for prompt caches, daemon state and recordings.", placeholderOverride: "DIR"),
        SettingDescriptor(
            key: "tls.address", flag: "tls-address", valueType: .string(allowEmpty: false),
            defaultDisplay: "`loopback`",
            defaultValue: { NetworkAddressResolver.loopback }, scopes: [.tls], group: .basic,
            reloadBehavior: .reinstallLaunchAgent,
            purpose: "Bind address for the HTTPS listener: loopback, lan, tailscale, all or one explicit IP.",
            placeholderOverride: "ADDRESS"),
        SettingDescriptor(
            key: "tls.port", flag: "tls-port", valueType: .int(min: 1, max: 65_535), defaultDisplay: "none",
            defaultValue: { 0 }, scopes: [.tls], group: .basic, reloadBehavior: .reinstallLaunchAgent,
            purpose: "HTTPS TCP port; setting a port enables the TLS listener.", placeholderOverride: "PORT"),
        SettingDescriptor(
            key: "tls.certificate", flag: "tls-certificate", valueType: .string(allowEmpty: false),
            defaultDisplay: "none",
            defaultValue: { "" }, scopes: [.tls], group: .basic, reloadBehavior: .immediate,
            purpose: "PEM certificate chain for HTTPS.", placeholderOverride: "FILE"),
        SettingDescriptor(
            key: "tls.key", flag: "tls-key", valueType: .string(allowEmpty: false), defaultDisplay: "none",
            defaultValue: { "" }, scopes: [.tls], group: .basic, reloadBehavior: .immediate,
            purpose: "PEM private key for HTTPS (mode 0600).", placeholderOverride: "FILE"),
        SettingDescriptor(
            key: "tls.api_key_file", flag: "tls-api-key-file", valueType: .string(allowEmpty: false),
            defaultDisplay: "none",
            defaultValue: { "" }, scopes: [.tls], group: .basic, reloadBehavior: .immediate,
            purpose: "File containing the Bearer / x-api-key secret for HTTPS.", placeholderOverride: "FILE"),
        SettingDescriptor(
            key: "tls.bonjour", flag: "tls-bonjour", valueType: .bool, defaultDisplay: "false",
            defaultValue: { false }, scopes: [.tls], group: .basic, reloadBehavior: .reinstallLaunchAgent,
            purpose: "Advertise the HTTPS socket over Bonjour as _oiu._tcp."),
        SettingDescriptor(
            key: "http.port", flag: "http-port", valueType: .int(min: 1, max: 65_535), defaultDisplay: "none",
            defaultValue: { 0 }, scopes: [.http], group: .basic, reloadBehavior: .reinstallLaunchAgent,
            purpose: "Plain HTTP TCP port (loopback by default); cannot match tls.port.",
            placeholderOverride: "PORT"),
        SettingDescriptor(
            key: "http.api_key_file", flag: "http-api-key-file", valueType: .string(allowEmpty: false),
            defaultDisplay: "`tls.api_key_file` when set, else required",
            defaultValue: { "" }, scopes: [.http], group: .basic, reloadBehavior: .immediate,
            purpose: "File containing the API key for the plain HTTP listener.", placeholderOverride: "FILE"),
        SettingDescriptor(
            key: "http.insecure_address", flag: "http-insecure-address", valueType: .string(allowEmpty: false),
            defaultDisplay: "`loopback`",
            defaultValue: { NetworkAddressResolver.loopback }, scopes: [.http], group: .basic,
            reloadBehavior: .reinstallLaunchAgent,
            purpose: "Bind address for the plain HTTP listener: loopback, lan, tailscale, all or an explicit IP.",
            placeholderOverride: "ADDRESS"),

        // MARK: Tuning settings
        SettingDescriptor(
            key: "queue_size", flag: "queue-size", valueType: .int(min: 0, max: nil), defaultDisplay: "32",
            defaultValue: { Configuration().queueSize }, scopes: [.global], group: .tuning,
            reloadBehavior: .immediate,
            purpose: "Waiting requests allowed besides the active request."),
        SettingDescriptor(
            key: "prefill_step_size", flag: "prefill-step-size", valueType: .int(min: 1, max: nil),
            defaultDisplay: "512, or 2048 on a Mac with 32 GB or more (512 for large dense models)",
            defaultValue: { Configuration().prefillStepSize }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .immediate,
            purpose: "Prompt tokens processed per forward pass during prefill."),
        SettingDescriptor(
            key: "cache_memory_mb", flag: "cache-memory-mb", valueType: .int(min: 0, max: nil),
            defaultDisplay: "512 (2048 on 32 GB, 4096 on 64 GB, 8192 on 128 GB+)",
            defaultValue: { Configuration().cacheMemoryMB }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .immediate,
            purpose: "Memory in MiB for older prompt caches besides the most recent conversation."),
        SettingDescriptor(
            key: "snapshot_interval", flag: "snapshot-interval", valueType: .int(min: 0, max: nil),
            defaultDisplay: "16384",
            defaultValue: { Configuration().snapshotInterval }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .immediate,
            purpose: "Tokens between extra snapshots during long prefills; zero disables them."),
        SettingDescriptor(
            key: "drafting", flag: "drafting",
            valueType: .stringList(allowed: Configuration.allDraftingMethods),
            defaultDisplay: "all",
            defaultValue: { Configuration().drafting.joined(separator: ",") },
            scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .restartDaemon,
            purpose:
                "Ways to draft tokens, comma-separated or TOML array (or none/all): mtp uses the checkpoint's MTP head or draft_model, "
                + "and copy repeats spans of the conversation."),
        SettingDescriptor(
            key: "mtp_drafts", flag: "mtp-drafts", valueType: .int(min: 1, max: 15),
            defaultDisplay: "1 (the whole block with a DFlash 2 draft model)",
            defaultValue: { Configuration().mtpDrafts }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .immediate,
            purpose: "Maximum tokens drafted per model step, from 1 to 15. An MTP head drafts at most 7. "
                + "Above 1, each step chooses how many. Use 3 for Qwen3.8-27B."),
        SettingDescriptor(
            key: "kv_bits", flag: "kv-bits", valueType: .intSet([8, 16], allowsAuto: true), defaultDisplay: "`auto`",
            defaultValue: { "auto" }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .restartDaemon,
            purpose:
                "Bit width of the attention KV caches. 8 fits more context, with small measured drift. auto takes 8 on M5 and newer GPUs when the model supports it, and otherwise 16."
        ),
        SettingDescriptor(
            key: "prefill_bits", flag: "prefill-bits", valueType: .intSet([8, 16]), defaultDisplay: "16",
            defaultValue: { Configuration().prefillBits }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .restartDaemon,
            purpose:
                "Bit width of the activations while a prompt is read. 8 reads long prompts faster on M5 and newer GPUs (Qwen3.5, Qwen3.8, Qwen4 and Muse Glimmer), with small measured drift."
        ),
        SettingDescriptor(
            key: "prompt_kernels", flag: "prompt-kernels",
            valueType: .stringList(allowed: Configuration.allPromptKernels),
            defaultDisplay: "all that beat MLX on this GPU",
            defaultValue: { Configuration.defaultPromptKernels.joined(separator: ",") },
            scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .immediate,
            purpose:
                "Enabled Qwen4 prompt-step Metal kernels, comma-separated or TOML array (or none/all). "
                + "By default, all five run on every Apple Silicon GPU (M5 and newer use tensor units; M1 to M4 use simdgroup_matrix)."
        ),
        SettingDescriptor(
            key: "embedding_storage", flag: "embedding-storage",
            valueType: .enumeration(["auto", "backed", "resident"]), defaultDisplay: "`auto`",
            defaultValue: { Configuration().embeddingStorage.rawValue }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .restartDaemon,
            purpose: "Keep lookup-only tables in the checkpoint file (backed), in memory (resident), or auto."),
        SettingDescriptor(
            key: "expert_memory_gb", flag: "expert-memory-gb",
            valueType: .doubleOrWord(above: 0, words: ["all", "auto"]),
            defaultDisplay: "`all`",
            defaultValue: { Configuration().expertMemory.settingValue }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .restartDaemon,
            purpose:
                "Most memory in GB for the routed experts of Qwen4 or Mistral 5 Nano, auto for as many as fit, or all. The others are read from the SSD when needed, which is slower. With all, some still leave memory when the weights are larger than the GPU working set."
        ),
        SettingDescriptor(
            key: "wire_memory", flag: "wire-memory", valueType: .bool, defaultDisplay: "true",
            defaultValue: { Configuration().wireMemory }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .restartDaemon,
            purpose: "Keep MLX weight and cache buffers wired up to the GPU working set between requests."),
        SettingDescriptor(
            key: "keep_warm_seconds", flag: "keep-warm-seconds", valueType: .int(min: 0, max: nil),
            defaultDisplay: "300",
            defaultValue: { Configuration().keepWarmSeconds }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .immediate,
            purpose: "Seconds to keep the GPU awake after the last request; zero disables keep-warm ticks."),
        SettingDescriptor(
            key: "keep_warm_on_battery", flag: "keep-warm-on-battery", valueType: .bool, defaultDisplay: "true",
            defaultValue: { Configuration().keepWarmOnBattery }, scopes: [.global, .profile], group: .tuning,
            reloadBehavior: .immediate,
            purpose: "Run keep-warm GPU ticks while the Mac is on battery power."),
        SettingDescriptor(
            key: "record_requests", flag: "record-requests", valueType: .bool, defaultDisplay: "false",
            defaultValue: { false }, scopes: [.global], group: .tuning, reloadBehavior: .immediate,
            purpose: "Write full request bodies into requests/ in cache_directory for local replay."),

        // MARK: Profile-only settings
        SettingDescriptor(
            key: "enabled", flag: nil, valueType: .bool, defaultDisplay: "true",
            defaultValue: { true }, scopes: [.profile], group: .basic, reloadBehavior: .immediate,
            purpose: "Include this checkpoint in model discovery."),
        SettingDescriptor(
            key: "chat_template", flag: nil, valueType: .string(allowEmpty: false), defaultDisplay: "none",
            defaultValue: { "" }, scopes: [.profile], group: .basic, reloadBehavior: .restartDaemon,
            purpose: "Path to a Jinja chat template file for a checkpoint that ships none."),
        SettingDescriptor(
            key: "draft_model", flag: nil, valueType: .string(allowEmpty: false), defaultDisplay: "none",
            defaultValue: { "" }, scopes: [.profile], group: .tuning, reloadBehavior: .restartDaemon,
            purpose: "Path to a separate MTP drafter checkpoint folder."),
    ]

    /// Lookup table keyed by canonical `key`.
    public static let byKey: [String: SettingDescriptor] = Dictionary(uniqueKeysWithValues: all.map { ($0.key, $0) })

    /// Top-level keys accepted in `config.toml` / `config.json`.
    public static let knownFileKeys: Set<String> = Set(
        all.filter { $0.scopes.contains(.global) }.map(\.key) + ["models", "tls", "http"])

    /// Keys accepted inside `[tls]`.
    public static let knownTLSKeys: Set<String> = Set(
        all.filter { $0.scopes.contains(.tls) }.map(\.leafKey))

    /// Keys accepted inside `[http]`.
    public static let knownHTTPKeys: Set<String> = Set(
        all.filter { $0.scopes.contains(.http) }.map(\.leafKey))

    /// Keys accepted inside each `[models."NAME"]` profile table.
    public static let knownProfileKeys: Set<String> = Set(
        all.filter { $0.scopes.contains(.profile) }.map(\.key))

    /// Normalized underscore CLI flags accepted by `serve` and `install`.
    public static let knownFlagKeys: Set<String> = Set(all.compactMap(\.flagKey))

    /// Returns the descriptor matching `key` for either global/network or per-model scope.
    public static func descriptor(for key: String, isProfile: Bool) -> SettingDescriptor? {
        guard let descriptor = byKey[key] else { return nil }
        if isProfile {
            return descriptor.scopes.contains(.profile) ? descriptor : nil
        }
        return !descriptor.scopes.isDisjoint(with: [.global, .tls, .http]) ? descriptor : nil
    }

    /// Generates the CLI `SETTINGS:` usage block from `all`.
    public static func cliUsageBlock() -> String {
        let tokens =
            ["[--config FILE]"]
            + all.compactMap { descriptor -> String? in
                guard let flag = descriptor.flag else { return nil }
                let placeholder = descriptor.placeholderOverride ?? descriptor.valueType.placeholder
                return "[--\(flag) \(placeholder)]"
            }
        var lines: [String] = []
        var current = "SETTINGS:"
        for token in tokens {
            if current.count + 1 + token.count > 98, current != "SETTINGS:" {
                lines.append(current)
                current = "          " + token
            } else {
                current += " " + token
            }
        }
        if current != "SETTINGS:" { lines.append(current) }
        return lines.joined(separator: "\n")
    }

    /// Generates the Markdown settings reference tables (`Basic` and `Tuning`) for `docs/reference/configuration.md`.
    public static func markdownSettingsTable() -> String {
        func table(for group: SettingGroup) -> String {
            let rows = all.filter { $0.group == group && !$0.scopes.isDisjoint(with: [.global, .tls, .http]) }
            var lines = [
                "| Key | Flag | Default | Reload | Meaning |",
                "|---|---|---|---|---|",
            ]
            for descriptor in rows {
                let flagCell = descriptor.flag.map { "`--\($0)`" } ?? "none"
                let reloadCell: String
                switch descriptor.reloadBehavior {
                case .immediate: reloadCell = "live"
                case .restartDaemon: reloadCell = "restart"
                case .reinstallLaunchAgent: reloadCell = "reinstall"
                }
                lines.append(
                    "| `\(descriptor.key)` | \(flagCell) | \(descriptor.defaultDisplay) | \(reloadCell) | \(descriptor.purpose) |"
                )
            }
            return lines.joined(separator: "\n")
        }
        return [
            "### Basic settings",
            "",
            table(for: .basic),
            "",
            "### Tuning settings",
            "",
            table(for: .tuning),
        ].joined(separator: "\n")
    }
}
