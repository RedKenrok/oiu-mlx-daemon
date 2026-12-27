import Foundation

/// Writes and reads the `endpoint.json` discovery file (`~/Library/Application Support/oiu/endpoint.json`)
/// and formats shell environment variables for `oiu env`, so scripts and HTTP clients can locate
/// the daemon without parsing `config.toml`.
public enum EndpointDiscovery {
    /// Public schema version recorded in `endpoint.json`.
    public static let schemaVersion = 1

    /// API families served by the daemon.
    public static let servedAPIs = ["openai-chat", "openai-completions", "openai-responses", "anthropic-messages"]

    /// Default location of the discovery file in the current user's Application Support directory.
    public static var defaultFile: URL {
        FileManager.default.homeDirectoryForCurrentUser.appending(path: "Library/Application Support/oiu/endpoint.json")
    }

    /// Builds the versioned JSON dictionary describing active listeners for `configuration`.
    /// Never includes API key contents or model names.
    public static func document(
        for configuration: Configuration,
        runTailscale: NetworkAddressResolver.TailscaleCommand = NetworkAddressResolver.defaultRunTailscale
    ) -> [String: Any] {
        var result: [String: Any] = [
            "version": schemaVersion,
            "socket": configuration.socket,
            "apis": servedAPIs,
        ]
        if let tls = configuration.tls {
            let host = preferredHost(for: tls.address, runTailscale: runTailscale)
            result["https"] = [
                "url": "https://\(formatHostForURL(host)):\(tls.port)",
                "api_key_file": tls.apiKeyFile,
            ]
        }
        if let http = configuration.http {
            let host = preferredHost(for: http.address, runTailscale: runTailscale)
            result["http"] = [
                "url": "http://\(formatHostForURL(host)):\(http.port)",
                "api_key_file": http.apiKeyFile,
            ]
        }
        return result
    }

    /// Writes `endpoint.json` atomically with mode 0600 (inside a 0700 parent directory).
    public static func write(
        for configuration: Configuration,
        to file: URL = EndpointDiscovery.defaultFile,
        runTailscale: NetworkAddressResolver.TailscaleCommand = NetworkAddressResolver.defaultRunTailscale
    ) throws {
        let payload = document(for: configuration, runTailscale: runTailscale)
        let data = try JSONSerialization.data(
            withJSONObject: payload, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        try PrivateFile.write(data + Data("\n".utf8), to: file.path)
    }

    /// Removes `endpoint.json` when the LaunchAgent is uninstalled.
    public static func remove(at file: URL = EndpointDiscovery.defaultFile) {
        try? FileManager.default.removeItem(at: file)
    }

    /// Reads and parses `endpoint.json` if it exists.
    public static func read(from file: URL = EndpointDiscovery.defaultFile) -> [String: Any]? {
        guard let data = try? Data(contentsOf: file),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        return object
    }

    /// Formats POSIX shell lines for `eval "$(oiu env)"` and a matching JSON report.
    /// Emits `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` only when the loopback HTTP listener is enabled.
    public static func environmentReport(
        for configuration: Configuration,
        endpointFile: URL = EndpointDiscovery.defaultFile
    ) -> (shell: String, json: [String: Any]) {
        var shellLines = ["export OIU_SOCKET=\(shellQuote(configuration.socket))"]
        var json: [String: Any] = [
            "version": schemaVersion,
            "socket": configuration.socket,
            "endpoint_file": endpointFile.path,
        ]
        if let http = configuration.http, NetworkAddressResolver.isLoopbackSpecification(http.address) {
            let base = "http://127.0.0.1:\(http.port)"
            let openAIBase = "\(base)/v1"
            let anthropicBase = base
            shellLines.append("export OPENAI_BASE_URL=\(shellQuote(openAIBase))")
            shellLines.append("export ANTHROPIC_BASE_URL=\(shellQuote(anthropicBase))")
            json["openai_base_url"] = openAIBase
            json["anthropic_base_url"] = anthropicBase
            json["api_key_file"] = http.apiKeyFile
        } else {
            shellLines.append("# HTTP clients need loopback HTTP (oiu remote) or a Unix-socket transport.")
        }
        return (shell: shellLines.joined(separator: "\n"), json: json)
    }

    /// Selects a concrete client-usable host address for a configured listener address specification.
    private static func preferredHost(
        for specification: String,
        runTailscale: NetworkAddressResolver.TailscaleCommand
    ) -> String {
        if NetworkAddressResolver.isLoopbackSpecification(specification) {
            return "127.0.0.1"
        }
        if let resolved = try? NetworkAddressResolver.resolve(specification, runTailscale: runTailscale) {
            // Prefer IPv4 when both IPv4 and IPv6 addresses are returned.
            if let ipv4 = resolved.first(where: { !$0.contains(":") }) {
                return ipv4
            }
            if let first = resolved.first {
                return first
            }
        }
        return specification
    }

    /// Wraps IPv6 literals in brackets so they form valid URLs.
    private static func formatHostForURL(_ host: String) -> String {
        host.contains(":") && !host.hasPrefix("[") ? "[\(host)]" : host
    }

    /// Escapes a string with POSIX single quotes so `eval` never interprets special characters.
    private static func shellQuote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\"'\"'") + "'"
    }
}
