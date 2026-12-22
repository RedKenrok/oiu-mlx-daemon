import Darwin
import Foundation

/// Resolves named bind address choices (`loopback`, `tailscale`, `all`) and validates IP literals.
public enum NetworkAddressResolver {
    /// Named bind address choice for loopback interfaces on this Mac.
    public static let loopback = "loopback"
    /// Named bind address choice accepting LAN private/link-local/ULA peers across address changes.
    public static let lan = "lan"
    /// Named bind address choice accepting Tailscale peers across address changes.
    public static let tailscale = "tailscale"
    /// Named bind address choice for all network interfaces (`0.0.0.0` and `::`).
    public static let all = "all"

    /// Peer source-address filter applied by the daemon before the TLS handshake.
    public enum PeerAccessMode: Equatable, Sendable {
        case any
        case loopback
        case lan
        case tailscale
    }

    /// Signature for invoking the `tailscale` CLI, injectable in tests.
    public typealias TailscaleCommand = @Sendable ([String]) throws -> String

    /// Validates that `specification` is a named address choice (`loopback`, `lan`, `tailscale`, `all`) or an IP literal.
    public static func validateSpecification(_ specification: String) throws {
        switch specification {
        case loopback, lan, tailscale, all:
            return
        default:
            guard parseIPBytes(specification) != nil else {
                throw ConfigurationError(
                    message:
                        "invalid address \(specification): use loopback, lan, tailscale, all, or an IPv4 or IPv6 address"
                )
            }
        }
    }

    /// Returns whether `specification` represents loopback-only binding.
    public static func isLoopbackSpecification(_ specification: String) -> Bool {
        specification == loopback || specification == "127.0.0.1" || specification == "::1"
    }

    /// Returns whether `specification` is a fixed explicit IP literal rather than a named choice.
    public static func isFixedIPAddress(_ specification: String) -> Bool {
        specification != loopback && specification != lan && specification != tailscale && specification != all
            && parseIPBytes(specification) != nil
    }

    /// Returns the daemon-side peer source-address filter corresponding to `specification`.
    public static func peerAccessMode(for specification: String) -> PeerAccessMode {
        switch specification {
        case loopback, "127.0.0.1", "::1":
            return .loopback
        case lan:
            return .lan
        case tailscale:
            return .tailscale
        default:
            return .any
        }
    }

    /// Returns whether a connecting peer IP address is permitted under `mode`.
    ///
    /// Supports both IPv4 and IPv6 literals, strips IPv6 zone suffixes (`%en0`), and unwraps
    /// IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) so dual-stack sockets filter accurately.
    public static func isPeerAllowed(_ peerAddress: String, mode: PeerAccessMode) -> Bool {
        if mode == .any { return true }
        let stripped = peerAddress.split(separator: "%", maxSplits: 1).first.map(String.init) ?? peerAddress
        guard var bytes = parseIPBytes(stripped) else { return false }
        // Unwrap IPv4-mapped IPv6 (::ffff:0:0/96) to its underlying 4-byte IPv4 address.
        if bytes.count == 16,
            bytes[0..<10].allSatisfy({ $0 == 0 }),
            bytes[10] == 0xFF, bytes[11] == 0xFF
        {
            bytes = Array(bytes[12..<16])
        }
        if bytes.count == 4 {
            let a = bytes[0]
            let b = bytes[1]
            let isLoopback = a == 127
            switch mode {
            case .any:
                return true
            case .loopback:
                return isLoopback
            case .lan:
                let isPrivate10 = a == 10
                let isPrivate172 = a == 172 && (16...31).contains(b)
                let isPrivate192 = a == 192 && b == 168
                let isLinkLocal = a == 169 && b == 254
                return isLoopback || isPrivate10 || isPrivate172 || isPrivate192 || isLinkLocal
            case .tailscale:
                // Tailscale IPv4 uses CGNAT 100.64.0.0/10 (100.64.0.0 - 100.127.255.255).
                let isTailscaleCGNAT = a == 100 && (64...127).contains(b)
                return isLoopback || isTailscaleCGNAT
            }
        }
        guard bytes.count == 16 else { return false }
        let isLoopbackV6 = bytes[0..<15].allSatisfy({ $0 == 0 }) && bytes[15] == 1
        switch mode {
        case .any:
            return true
        case .loopback:
            return isLoopbackV6
        case .lan:
            // Unique local addresses (fc00::/7) and link-local addresses (fe80::/10).
            let isUniqueLocal = (bytes[0] & 0xFE) == 0xFC
            let isLinkLocal = bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0x80
            return isLoopbackV6 || isUniqueLocal || isLinkLocal
        case .tailscale:
            // Tailscale IPv6 ULA prefix fd7a:115c:a1e0::/48.
            let isTailscaleV6 =
                bytes[0] == 0xFD && bytes[1] == 0x7A && bytes[2] == 0x11
                && bytes[3] == 0x5C && bytes[4] == 0xA1 && bytes[5] == 0xE0
            return isLoopbackV6 || isTailscaleV6
        }
    }

    /// Expands `specification` into concrete IPv4/IPv6 addresses to bind.
    ///
    /// `lan` and `tailscale` bind all interfaces (`0.0.0.0` and `::`) so launchd sockets survive
    /// DHCP and Tailscale address changes while the daemon filters peer source addresses before TLS.
    public static func resolve(
        _ specification: String, runTailscale: TailscaleCommand = defaultRunTailscale
    ) throws -> [String] {
        try validateSpecification(specification)
        switch specification {
        case loopback:
            return ["127.0.0.1", "::1"]
        case lan, tailscale, all:
            return ["0.0.0.0", "::"]
        default:
            return [specification]
        }
    }

    /// Queries the Mac's currently assigned Tailscale IP addresses via `tailscale ip`.
    public static func tailscaleAddresses(
        runTailscale: TailscaleCommand = defaultRunTailscale
    ) throws -> [String] {
        let output = try runTailscale(["ip"])
        let addresses =
            output
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && parseIPBytes($0) != nil }
        guard !addresses.isEmpty else {
            throw ConfigurationError(
                message: "tailscale ip returned no addresses; check that Tailscale is connected")
        }
        return deduplicated(addresses)
    }

    /// Returns the launchd `SockFamily` value (`IPv4` or `IPv6`) for an IP literal.
    public static func socketFamily(for address: String) -> String {
        address.contains(":") ? "IPv6" : "IPv4"
    }

    /// Formats an IP literal for display in a URL authority (`[::1]` for IPv6, `127.0.0.1` for IPv4).
    public static func formattedHost(_ address: String) -> String {
        address.contains(":") ? "[\(address)]" : address
    }

    /// Parses an IPv4 (4 bytes) or IPv6 (16 bytes) literal using `inet_pton`.
    public static func parseIPBytes(_ address: String) -> [UInt8]? {
        var ipv4 = in_addr()
        if inet_pton(AF_INET, address, &ipv4) == 1 {
            return withUnsafeBytes(of: &ipv4) { Array($0) }
        }
        var ipv6 = in6_addr()
        if inet_pton(AF_INET6, address, &ipv6) == 1 {
            return withUnsafeBytes(of: &ipv6) { Array($0) }
        }
        return nil
    }

    /// Formats 4-byte IPv4 or 16-byte IPv6 raw bytes into a canonical string using `inet_ntop`.
    public static func formatIPBytes(_ bytes: [UInt8]) -> String? {
        if bytes.count == 4 {
            var address = in_addr()
            withUnsafeMutableBytes(of: &address) { $0.copyBytes(from: bytes) }
            var buffer = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
            guard inet_ntop(AF_INET, &address, &buffer, socklen_t(INET_ADDRSTRLEN)) != nil else { return nil }
            return String(decoding: buffer.prefix(while: { $0 != 0 }).map(UInt8.init), as: UTF8.self)
        }
        if bytes.count == 16 {
            var address = in6_addr()
            withUnsafeMutableBytes(of: &address) { $0.copyBytes(from: bytes) }
            var buffer = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
            guard inet_ntop(AF_INET6, &address, &buffer, socklen_t(INET6_ADDRSTRLEN)) != nil else { return nil }
            return String(decoding: buffer.prefix(while: { $0 != 0 }).map(UInt8.init), as: UTF8.self)
        }
        return nil
    }

    /// Returns whether an HTTP `Host` header refers strictly to `localhost`, `127.0.0.1`, or `[::1]`.
    public static func isLoopbackHostHeader(_ headerValue: String) -> Bool {
        let trimmed = headerValue.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty, !trimmed.contains(where: \.isWhitespace), !trimmed.contains("@") else {
            return false
        }
        let hostOnly: String
        if trimmed.hasPrefix("[") {
            guard let closeBracket = trimmed.firstIndex(of: "]") else { return false }
            let inner = String(trimmed[trimmed.index(after: trimmed.startIndex)..<closeBracket])
            let remainder = trimmed[trimmed.index(after: closeBracket)...]
            if !remainder.isEmpty {
                guard remainder.hasPrefix(":"), let port = Int(remainder.dropFirst()), (1...65535).contains(port)
                else { return false }
            }
            hostOnly = inner.lowercased()
            return hostOnly == "::1"
        }
        let parts = trimmed.split(separator: ":", omittingEmptySubsequences: false)
        if parts.count == 2 {
            guard let port = Int(parts[1]), (1...65535).contains(port) else { return false }
            hostOnly = String(parts[0]).lowercased()
        } else if parts.count == 1 {
            hostOnly = trimmed.lowercased()
        } else {
            return false
        }
        return hostOnly == "localhost" || hostOnly == "127.0.0.1"
    }

    /// Lists all active IPv4 and IPv6 addresses currently assigned to interfaces on this Mac.
    public static func localInterfaceAddresses(includeLoopback: Bool = true) -> [String] {
        var pointer: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&pointer) == 0, let first = pointer else { return [] }
        defer { freeifaddrs(first) }
        var addresses: [String] = []
        var cursor: UnsafeMutablePointer<ifaddrs>? = first
        while let current = cursor {
            defer { cursor = current.pointee.ifa_next }
            let flags = Int32(current.pointee.ifa_flags)
            guard (flags & IFF_UP) != 0, let socketAddress = current.pointee.ifa_addr else { continue }
            if !includeLoopback, (flags & IFF_LOOPBACK) != 0 { continue }
            let family = Int32(socketAddress.pointee.sa_family)
            if family == AF_INET {
                var hostBuffer = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                if getnameinfo(
                    socketAddress, socklen_t(MemoryLayout<sockaddr_in>.size),
                    &hostBuffer, socklen_t(hostBuffer.count), nil, 0, NI_NUMERICHOST) == 0
                {
                    let ip = String(decoding: hostBuffer.prefix(while: { $0 != 0 }).map(UInt8.init), as: UTF8.self)
                    if !ip.hasPrefix("169.254.") { addresses.append(ip) }
                }
            } else if family == AF_INET6 {
                var hostBuffer = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                if getnameinfo(
                    socketAddress, socklen_t(MemoryLayout<sockaddr_in6>.size),
                    &hostBuffer, socklen_t(hostBuffer.count), nil, 0, NI_NUMERICHOST) == 0
                {
                    let raw = String(decoding: hostBuffer.prefix(while: { $0 != 0 }).map(UInt8.init), as: UTF8.self)
                    let ip = raw.split(separator: "%", maxSplits: 1).first.map(String.init) ?? raw
                    // Skip link-local fe80:: addresses, which require a zone index and are not stable certificate SANs.
                    if !ip.lowercased().hasPrefix("fe80:") { addresses.append(ip) }
                }
            }
        }
        return deduplicated(addresses)
    }

    /// Returns this Mac's `.local` mDNS hostname for LAN certificates and Bonjour URLs.
    public static func localHostName() -> String {
        let host = ProcessInfo.processInfo.hostName.trimmingCharacters(in: CharacterSet(charactersIn: ". "))
        guard !host.isEmpty else { return "localhost" }
        if host.lowercased().hasSuffix(".local") || host == "localhost" {
            return host
        }
        return "\(host).local"
    }

    /// Locates the `tailscale` executable on PATH or inside the macOS Tailscale app bundle and executes it.
    public static func defaultRunTailscale(_ arguments: [String]) throws -> String {
        let candidates = [
            "/opt/homebrew/bin/tailscale",
            "/usr/local/bin/tailscale",
            "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
        ]
        var executablePath = candidates.first { FileManager.default.isExecutableFile(atPath: $0) }
        if executablePath == nil {
            let pathEntries = (ProcessInfo.processInfo.environment["PATH"] ?? "").split(separator: ":")
            for directory in pathEntries {
                let candidate = "\(directory)/tailscale"
                if FileManager.default.isExecutableFile(atPath: candidate) {
                    executablePath = candidate
                    break
                }
            }
        }
        guard let executablePath else {
            throw ConfigurationError(
                message: "tailscale CLI not found; install Tailscale or add tailscale to PATH")
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executablePath)
        process.arguments = arguments
        let outputPipe = Pipe()
        let errorPipe = Pipe()
        process.standardOutput = outputPipe
        process.standardError = errorPipe
        try process.run()
        let outputData = outputPipe.fileHandleForReading.readDataToEndOfFile()
        let errorData = errorPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let outputText = String(decoding: outputData, as: UTF8.self)
        guard process.terminationStatus == 0 else {
            let errorText = String(decoding: errorData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            let detail = errorText.isEmpty ? outputText.trimmingCharacters(in: .whitespacesAndNewlines) : errorText
            throw ConfigurationError(
                message: "tailscale \(arguments.joined(separator: " ")) failed: \(detail)")
        }
        return outputText
    }

    /// Reads this Mac's MagicDNS name from `tailscale status --json`.
    public static func tailscaleDNSName(runTailscale: TailscaleCommand = defaultRunTailscale) throws -> String {
        let output = try runTailscale(["status", "--json"])
        guard let data = output.data(using: .utf8),
            let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
            let selfNode = root["Self"] as? [String: Any],
            let rawName = selfNode["DNSName"] as? String
        else {
            throw ConfigurationError(message: "tailscale status --json did not include Self.DNSName")
        }
        let dnsName = rawName.trimmingCharacters(in: CharacterSet(charactersIn: ". "))
        guard !dnsName.isEmpty else {
            throw ConfigurationError(
                message: "Tailscale MagicDNS name is empty; enable MagicDNS and HTTPS certificates in your tailnet")
        }
        return dnsName
    }

    /// Preserves first-seen order while removing duplicate addresses.
    private static func deduplicated(_ items: [String]) -> [String] {
        var seen: Set<String> = []
        var result: [String] = []
        for item in items where seen.insert(item).inserted {
            result.append(item)
        }
        return result
    }
}
