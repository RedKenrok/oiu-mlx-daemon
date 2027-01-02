import Foundation
import OIUConfig
import OIUProtocol

/// Implements `oiu remote enable | disable | status | renew | keys` for managing HTTPS, plain HTTP, and device keys.
enum RemoteCommand {
    /// Usage line printed by `oiu help remote`.
    static let usage =
        "remote enable (--tailscale | --lan | --local) [--port PORT] [--bonjour] | disable | status | renew | keys (list | add LABEL | revoke LABEL)"

    /// Injectable side effects for unit-testing `oiu remote` without touching the user's LaunchAgent or Tailscale.
    struct Environment {
        var runTailscale: NetworkAddressResolver.TailscaleCommand
        var localHostName: () -> String
        var localAddresses: () -> [String]
        var isLaunchAgentInstalled: () -> Bool
        var installedArguments: () -> [String]
        var reinstallLaunchAgent: ([String]) throws -> Void
        var now: () -> Date

        /// Default production environment talking to the local macOS system.
        static var live: Environment {
            Environment(
                runTailscale: NetworkAddressResolver.defaultRunTailscale,
                localHostName: NetworkAddressResolver.localHostName,
                localAddresses: { NetworkAddressResolver.localInterfaceAddresses(includeLoopback: false) },
                isLaunchAgentInstalled: {
                    FileManager.default.fileExists(atPath: LaunchAgent.propertyListFile.path)
                },
                installedArguments: {
                    guard let data = try? Data(contentsOf: LaunchAgent.propertyListFile),
                        let plist = try? PropertyListSerialization.propertyList(from: data, format: nil)
                            as? [String: Any],
                        let programArguments = plist["ProgramArguments"] as? [String],
                        programArguments.count >= 2
                    else { return [] }
                    return Array(programArguments.dropFirst(2))
                },
                reinstallLaunchAgent: { arguments in
                    try LaunchAgent.reinstall(arguments: arguments)
                },
                now: { Date() }
            )
        }
    }

    /// Dispatches `oiu remote ...` subcommands using the resolved `settings` and `environment`.
    static func run(
        _ words: [String],
        settings: Settings,
        explicitConfig: String?,
        environment: Environment = .live
    ) throws -> [String: Any] {
        guard let subcommand = words.first else {
            throw ConfigurationError(message: "usage: oiu \(usage)")
        }
        let rest = Array(words.dropFirst())
        switch subcommand {
        case "enable":
            return try enable(rest, settings: settings, explicitConfig: explicitConfig, environment: environment)
        case "disable":
            guard rest.isEmpty else { throw ConfigurationError(message: "usage: oiu remote disable [--config FILE]") }
            return try disable(settings: settings, explicitConfig: explicitConfig, environment: environment)
        case "status":
            guard rest.isEmpty else { throw ConfigurationError(message: "usage: oiu remote status [--config FILE]") }
            return try status(settings: settings, environment: environment)
        case "renew":
            guard rest.isEmpty else { throw ConfigurationError(message: "usage: oiu remote renew [--config FILE]") }
            return try renew(settings: settings, environment: environment)
        case "keys":
            return try keys(rest, settings: settings)
        default:
            throw ConfigurationError(message: "unknown remote subcommand: \(subcommand). Usage: oiu \(usage)")
        }
    }

    /// Lists, adds, or revokes named per-device API keys in the configured key file, reloading a running daemon.
    private static func keys(_ arguments: [String], settings: Settings) throws -> [String: Any] {
        guard let action = arguments.first else {
            throw ConfigurationError(message: "usage: oiu remote keys list | add LABEL | revoke LABEL")
        }
        let keyPath =
            settings.configuration.tls?.apiKeyFile
            ?? settings.configuration.http?.apiKeyFile
            ?? settings.file.deletingLastPathComponent().appendingPathComponent("api-key").path
        switch action {
        case "list":
            guard arguments.count == 1 else {
                throw ConfigurationError(message: "usage: oiu remote keys list")
            }
            let labels = try APIKeyStore.listLabels(at: keyPath)
            return [
                "api_key_file": keyPath,
                "keys": labels.map { ["label": $0] as [String: Any] },
                "count": labels.count,
            ]
        case "add":
            guard arguments.count == 2 else {
                throw ConfigurationError(message: "usage: oiu remote keys add LABEL")
            }
            let label = arguments[1]
            let secret = try APIKeyStore.add(label: label, at: keyPath)
            let reloaded = Commands.reloadIfRunning()
            return [
                "status": "added",
                "label": label,
                "api_key": secret,
                "api_key_file": keyPath,
                "reloaded": reloaded,
            ]
        case "revoke":
            guard arguments.count == 2 else {
                throw ConfigurationError(message: "usage: oiu remote keys revoke LABEL")
            }
            let label = arguments[1]
            try APIKeyStore.revoke(label: label, at: keyPath)
            let reloaded = Commands.reloadIfRunning()
            return [
                "status": "revoked",
                "label": label,
                "api_key_file": keyPath,
                "reloaded": reloaded,
            ]
        default:
            throw ConfigurationError(
                message:
                    "unknown remote keys subcommand: \(action). Usage: oiu remote keys list | add LABEL | revoke LABEL"
            )
        }
    }

    /// Enables HTTPS access in `--local`, `--lan`, or `--tailscale` mode, creating keys and certificates as needed.
    private static func enable(
        _ arguments: [String],
        settings: Settings,
        explicitConfig: String?,
        environment: Environment
    ) throws -> [String: Any] {
        enum Mode: String {
            case local
            case lan
            case tailscale
        }
        var selectedMode: Mode?
        var port = 8443
        var bonjour = false
        var index = 0
        while index < arguments.count {
            let token = arguments[index]
            switch token {
            case "--local":
                guard selectedMode == nil else {
                    throw ConfigurationError(message: "choose only one of --local, --lan, or --tailscale")
                }
                selectedMode = .local
            case "--lan":
                guard selectedMode == nil else {
                    throw ConfigurationError(message: "choose only one of --local, --lan, or --tailscale")
                }
                selectedMode = .lan
            case "--tailscale":
                guard selectedMode == nil else {
                    throw ConfigurationError(message: "choose only one of --local, --lan, or --tailscale")
                }
                selectedMode = .tailscale
            case "--bonjour":
                bonjour = true
            case "--port":
                guard index + 1 < arguments.count, let parsed = Int(arguments[index + 1]),
                    (1...65535).contains(parsed)
                else {
                    throw ConfigurationError(message: "--port needs a number between 1 and 65535")
                }
                port = parsed
                index += 1
            default:
                throw ConfigurationError(message: "unexpected argument \(token). Usage: oiu \(usage)")
            }
            index += 1
        }
        guard let mode = selectedMode else {
            throw ConfigurationError(message: "choose one of --tailscale, --lan, or --local")
        }
        if bonjour, mode != .lan {
            throw ConfigurationError(message: "--bonjour only applies to --lan")
        }

        let configDirectory = settings.file.deletingLastPathComponent()
        let tlsDirectory = configDirectory.appendingPathComponent("tls", isDirectory: true)
        try FileManager.default.createDirectory(
            at: tlsDirectory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])

        let apiKeyPath =
            settings.configuration.tls?.apiKeyFile
            ?? configDirectory.appendingPathComponent("api-key").path
        let createdKey = try CertificateManager.ensureAPIKeyFile(at: apiKeyPath)

        let bindAddress: String
        let certificatePath: String
        let keyPath: String
        let displayHost: String
        let certificateInfo: CertificateInfo
        var note: String?

        switch mode {
        case .local:
            bindAddress = NetworkAddressResolver.loopback
            certificatePath = tlsDirectory.appendingPathComponent("local-cert.pem").path
            keyPath = tlsDirectory.appendingPathComponent("local-key.pem").path
            displayHost = "localhost"
            certificateInfo = try CertificateManager.generateSelfSigned(
                commonName: "localhost",
                dnsNames: ["localhost"],
                ipAddresses: ["127.0.0.1", "::1"],
                certificatePath: certificatePath,
                keyPath: keyPath,
                now: environment.now()
            )
        case .lan:
            bindAddress = NetworkAddressResolver.lan
            certificatePath = tlsDirectory.appendingPathComponent("lan-cert.pem").path
            keyPath = tlsDirectory.appendingPathComponent("lan-key.pem").path
            let hostName = environment.localHostName()
            displayHost = hostName
            let ipAddresses = deduplicated(environment.localAddresses() + ["127.0.0.1", "::1"])
            let dnsNames = deduplicated([hostName, "localhost"])
            certificateInfo = try CertificateManager.generateSelfSigned(
                commonName: hostName,
                dnsNames: dnsNames,
                ipAddresses: ipAddresses,
                certificatePath: certificatePath,
                keyPath: keyPath,
                now: environment.now()
            )
            note =
                "The first connection from another device on the local network can trigger the macOS Local Network permission prompt."
        case .tailscale:
            bindAddress = NetworkAddressResolver.tailscale
            certificatePath = tlsDirectory.appendingPathComponent("tailscale-cert.pem").path
            keyPath = tlsDirectory.appendingPathComponent("tailscale-key.pem").path
            _ = try NetworkAddressResolver.tailscaleAddresses(runTailscale: environment.runTailscale)
            let dnsName = try NetworkAddressResolver.tailscaleDNSName(runTailscale: environment.runTailscale)
            displayHost = dnsName
            try fetchTailscaleCertificate(
                dnsName: dnsName, certificatePath: certificatePath, keyPath: keyPath,
                runTailscale: environment.runTailscale)
            certificateInfo = try CertificateManager.inspectCertificate(at: certificatePath, now: environment.now())
        }

        let previousSettings = try? Data(contentsOf: settings.file)
        try Settings.edit(
            file: settings.file,
            arguments: [
                "tls.address", bindAddress,
                "tls.port", String(port),
                "tls.certificate", certificatePath,
                "tls.key", keyPath,
                "tls.api_key_file", apiKeyPath,
                "tls.bonjour", bonjour ? "true" : "false",
            ],
            unset: false
        )
        let writtenSettings = try? Data(contentsOf: settings.file)

        let reinstalled: Bool
        do {
            reinstalled = try reinstallIfNeeded(
                explicitConfig: explicitConfig, stripNetworkFlags: true, environment: environment)
        } catch {
            restoreSettingsIfUnchanged(at: settings.file, written: writtenSettings, previous: previousSettings)
            throw error
        }
        let baseURL = "https://\(displayHost):\(port)/v1"
        let uioCommand =
            "export OIU_API_KEY=\"$(cat \(shellQuote(apiKeyPath)))\" && uio settings set providers.remote.protocol openai-chat providers.remote.base_url \(baseURL) providers.remote.api_key_env OIU_API_KEY providers.remote.chat.cache_key standard"

        var report: [String: Any] = [
            "mode": mode.rawValue,
            "address": bindAddress,
            "port": port,
            "bonjour": bonjour,
            "base_url": baseURL,
            "api_key_file": apiKeyPath,
            "api_key_created": createdKey,
            "certificate": certificatePath,
            "expires_at": ISO8601DateFormatter().string(from: certificateInfo.notValidAfter),
            "days_remaining": certificateInfo.daysRemaining,
            "sha256_fingerprint": certificateInfo.sha256Fingerprint,
            "uio_command": uioCommand,
            "config": settings.file.path,
            "reinstalled": reinstalled,
        ]
        if let note { report["note"] = note }
        return report
    }

    /// Removes all `[tls]` and `[http]` listener settings and reinstalls the LaunchAgent when installed.
    private static func disable(
        settings: Settings,
        explicitConfig: String?,
        environment: Environment
    ) throws -> [String: Any] {
        let previousSettings = try? Data(contentsOf: settings.file)
        try Settings.edit(
            file: settings.file,
            arguments: [
                "tls.address", "tls.port", "tls.certificate", "tls.key", "tls.api_key_file", "tls.bonjour",
                "http.port", "http.api_key_file", "http.insecure_address",
            ],
            unset: true
        )
        let writtenSettings = try? Data(contentsOf: settings.file)
        let reinstalled: Bool
        do {
            reinstalled = try reinstallIfNeeded(
                explicitConfig: explicitConfig, stripNetworkFlags: true, environment: environment)
        } catch {
            restoreSettingsIfUnchanged(at: settings.file, written: writtenSettings, previous: previousSettings)
            throw error
        }
        return [
            "status": "disabled",
            "config": settings.file.path,
            "reinstalled": reinstalled,
            "listeners": "unix socket only",
        ]
    }

    /// Restores the settings file to `previous` after a failed reinstall, only when the file on disk
    /// still matches `written` (so concurrent user edits are never overwritten).
    private static func restoreSettingsIfUnchanged(at file: URL, written: Data?, previous: Data?) {
        guard let written, let current = try? Data(contentsOf: file), current == written else { return }
        let target = (try? Settings.resolveWritableTarget(for: file)) ?? file
        if let previous {
            try? previous.write(to: target, options: .atomic)
        } else {
            try? FileManager.default.removeItem(at: target)
        }
    }

    /// Reports active HTTPS and plain HTTP listener configuration and certificate metadata without printing any API key.
    private static func status(settings: Settings, environment: Environment) throws -> [String: Any] {
        var report: [String: Any] = [
            "config": settings.file.path,
            "unix_socket": settings.configuration.socket,
            "https_enabled": settings.configuration.tls != nil,
            "http_enabled": settings.configuration.http != nil,
        ]
        if let tls = settings.configuration.tls {
            report["https_address"] = tls.address
            report["https_port"] = tls.port
            report["https_bonjour"] = tls.bonjour
            report["https_api_key_file"] = tls.apiKeyFile
            report["certificate"] = tls.certificate
            if let resolved = try? NetworkAddressResolver.resolve(tls.address, runTailscale: environment.runTailscale) {
                report["https_resolved_addresses"] = resolved.joined(separator: ", ")
            }
            if let info = try? CertificateManager.inspectCertificate(at: tls.certificate, now: environment.now()) {
                report["certificate_subject"] = info.subject
                report["certificate_dns_names"] = info.dnsNames.joined(separator: ", ")
                report["certificate_ip_addresses"] = info.ipAddresses.joined(separator: ", ")
                report["certificate_expires_at"] = ISO8601DateFormatter().string(from: info.notValidAfter)
                report["certificate_days_remaining"] = info.daysRemaining
                report["certificate_sha256_fingerprint"] = info.sha256Fingerprint
                if info.isExpired {
                    report["certificate_warning"] = "certificate has expired; run oiu remote renew"
                } else if info.isExpiringSoon {
                    report["certificate_warning"] =
                        "certificate expires in \(info.daysRemaining) day(s); run oiu remote renew"
                }
            } else {
                report["certificate_warning"] = "certificate could not be read at \(tls.certificate)"
            }
        }
        if let http = settings.configuration.http {
            report["http_address"] = http.address
            report["http_port"] = http.port
            report["http_api_key_file"] = http.apiKeyFile
            report["http_loopback_only"] = http.isLoopbackOnly
        }
        return report
    }

    /// Fetches a Tailscale certificate and private key into a private 0700 staging directory first,
    /// then installs the key atomically with mode 0600 so the key is never readable by other users.
    private static func fetchTailscaleCertificate(
        dnsName: String, certificatePath: String, keyPath: String,
        runTailscale: NetworkAddressResolver.TailscaleCommand
    ) throws {
        let manager = FileManager.default
        let keyDirectory = URL(fileURLWithPath: keyPath).deletingLastPathComponent()
        try manager.createDirectory(
            at: keyDirectory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let stagingDirectory = keyDirectory.appendingPathComponent(".tailscale-\(UUID().uuidString)")
        try manager.createDirectory(
            at: stagingDirectory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        defer { try? manager.removeItem(at: stagingDirectory) }
        let stagedCert = stagingDirectory.appendingPathComponent("cert.pem").path
        let stagedKey = stagingDirectory.appendingPathComponent("key.pem").path
        _ = try runTailscale(["cert", "--cert-file", stagedCert, "--key-file", stagedKey, dnsName])
        let keyData = try Data(contentsOf: URL(fileURLWithPath: stagedKey))
        let certData = try Data(contentsOf: URL(fileURLWithPath: stagedCert))
        try CertificateManager.writePrivateFile(keyData, to: keyPath)
        try CertificateManager.writePublicFile(certData, to: certificatePath)
    }

    /// Renews the configured Tailscale or self-signed TLS certificate in place.
    private static func renew(settings: Settings, environment: Environment) throws -> [String: Any] {
        guard let tls = settings.configuration.tls else {
            throw ConfigurationError(message: "no HTTPS listener is configured; run oiu remote enable first")
        }
        let info: CertificateInfo
        if tls.address == NetworkAddressResolver.tailscale {
            let dnsName = try NetworkAddressResolver.tailscaleDNSName(runTailscale: environment.runTailscale)
            try fetchTailscaleCertificate(
                dnsName: dnsName, certificatePath: tls.certificate, keyPath: tls.key,
                runTailscale: environment.runTailscale)
            info = try CertificateManager.inspectCertificate(at: tls.certificate, now: environment.now())
        } else {
            let existing = try? CertificateManager.inspectCertificate(at: tls.certificate, now: environment.now())
            let dnsNames: [String]
            let ipAddresses: [String]
            let commonName: String
            if tls.address == NetworkAddressResolver.all {
                let hostName = environment.localHostName()
                commonName = hostName
                dnsNames = deduplicated([hostName, "localhost"] + (existing?.dnsNames ?? []))
                ipAddresses = deduplicated(environment.localAddresses() + ["127.0.0.1", "::1"])
            } else {
                commonName = existing?.dnsNames.first ?? "localhost"
                dnsNames = deduplicated((existing?.dnsNames ?? ["localhost"]))
                ipAddresses = deduplicated(existing?.ipAddresses ?? ["127.0.0.1", "::1"])
            }
            info = try CertificateManager.generateSelfSigned(
                commonName: commonName,
                dnsNames: dnsNames,
                ipAddresses: ipAddresses,
                certificatePath: tls.certificate,
                keyPath: tls.key,
                now: environment.now()
            )
        }
        let reloaded = Commands.reloadIfRunning()
        return [
            "status": "renewed",
            "certificate": tls.certificate,
            "expires_at": ISO8601DateFormatter().string(from: info.notValidAfter),
            "days_remaining": info.daysRemaining,
            "sha256_fingerprint": info.sha256Fingerprint,
            "reloaded": reloaded,
            "applies": reloaded ? "reloaded running daemon via SIGHUP" : "at the next daemon start",
        ]
    }

    /// Reinstalls the LaunchAgent when one is already installed and no explicit `--config` override was requested.
    private static func reinstallIfNeeded(
        explicitConfig: String?,
        stripNetworkFlags: Bool,
        environment: Environment
    ) throws -> Bool {
        guard explicitConfig == nil, environment.isLaunchAgentInstalled() else { return false }
        let savedArguments = environment.installedArguments()
        let cleaned = stripNetworkFlags ? strippingNetworkFlags(from: savedArguments) : savedArguments
        try environment.reinstallLaunchAgent(cleaned)
        return true
    }

    /// Drops saved `--tls-*` and `--http-*` CLI flags so TOML changes written by `oiu remote` are not masked.
    static func strippingNetworkFlags(from arguments: [String]) -> [String] {
        var result: [String] = []
        var index = 0
        while index < arguments.count {
            let flag = arguments[index]
            if flag.hasPrefix("--tls-") || flag.hasPrefix("--http-") {
                index += 2
                continue
            }
            result.append(flag)
            index += 1
        }
        return result
    }

    /// Wraps a path in single quotes for safe shell copy-paste output.
    private static func shellQuote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    /// Preserves first-seen order while removing duplicate values.
    private static func deduplicated(_ items: [String]) -> [String] {
        var seen: Set<String> = []
        var result: [String] = []
        for item in items where seen.insert(item).inserted {
            result.append(item)
        }
        return result
    }
}
