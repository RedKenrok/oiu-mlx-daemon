import Darwin
import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOHTTP1
import NIOPosix
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// Tests for named bind addresses, swift-certificates generation and expiry, plain HTTP guards, Bonjour, and `oiu remote`.
struct NetworkAccessTests {
    /// Creates an isolated temporary directory for one test case.
    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-net-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    /// Creates a minimal valid checkpoint folder so ModelCatalog succeeds in offline tests.
    private func makeFakeCheckpoint(in parent: URL, name: String = "Tiny-Model") throws -> URL {
        let folder = parent.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("{\"model_type\":\"llama\",\"max_position_embeddings\":4096}".utf8).write(
            to: folder.appendingPathComponent("config.json"))
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent("tokenizer.json"))
        try Data().write(to: folder.appendingPathComponent("model.safetensors"))
        return folder
    }

    /// Reads POSIX permission bits (`0o777`) for a path.
    private func posixMode(at path: String) throws -> UInt16 {
        let attributes = try FileManager.default.attributesOfItem(atPath: path)
        let number = try #require(attributes[.posixPermissions] as? NSNumber)
        return UInt16(number.uint16Value & 0o777)
    }

    /// Resolves loopback, lan, all, tailscale, and explicit IPs, and validates daemon-side peer IP
    /// filtering across IPv4, IPv6, and IPv4-mapped IPv6 ranges.
    @Test func addressResolverHandlesNamedAndExplicitAddresses() throws {
        #expect(try NetworkAddressResolver.resolve("loopback") == ["127.0.0.1", "::1"])
        #expect(try NetworkAddressResolver.resolve("lan") == ["0.0.0.0", "::"])
        #expect(try NetworkAddressResolver.resolve("tailscale") == ["0.0.0.0", "::"])
        #expect(try NetworkAddressResolver.resolve("all") == ["0.0.0.0", "::"])
        #expect(try NetworkAddressResolver.resolve("127.0.0.1") == ["127.0.0.1"])
        #expect(try NetworkAddressResolver.resolve("100.64.1.2") == ["100.64.1.2"])
        #expect(try NetworkAddressResolver.resolve("::1") == ["::1"])

        let tailscaleAddresses = try NetworkAddressResolver.tailscaleAddresses { arguments in
            #expect(arguments == ["ip"])
            return "100.64.10.20\nfd7a:115c:a1e0::1\n"
        }
        #expect(tailscaleAddresses == ["100.64.10.20", "fd7a:115c:a1e0::1"])

        #expect(!NetworkAddressResolver.isFixedIPAddress("lan"))
        #expect(!NetworkAddressResolver.isFixedIPAddress("tailscale"))
        #expect(NetworkAddressResolver.isFixedIPAddress("192.168.1.50"))

        // Peer source-address filtering for LAN mode (private IPv4, link-local, ULA, loopback).
        for allowed in [
            "10.0.0.1", "172.16.0.1", "172.31.255.254", "192.168.1.42", "169.254.1.2",
            "127.0.0.1", "::1", "fc00::1", "fd12:3456::1", "fe80::1%en0", "::ffff:192.168.1.5",
        ] {
            #expect(NetworkAddressResolver.isPeerAllowed(allowed, mode: .lan), "lan should allow \(allowed)")
        }
        for denied in ["8.8.8.8", "172.15.255.255", "172.32.0.1", "100.64.0.1", "2606:4700::1", "::ffff:1.1.1.1"] {
            #expect(!NetworkAddressResolver.isPeerAllowed(denied, mode: .lan), "lan should refuse \(denied)")
        }

        // Peer source-address filtering for Tailscale mode (100.64.0.0/10, fd7a:115c:a1e0::/48, loopback).
        for allowed in [
            "100.64.0.1", "100.127.255.254", "127.0.0.1", "::1",
            "fd7a:115c:a1e0::1234", "::ffff:100.100.1.2",
        ] {
            #expect(
                NetworkAddressResolver.isPeerAllowed(allowed, mode: .tailscale), "tailscale should allow \(allowed)")
        }
        for denied in ["100.63.255.255", "100.128.0.1", "192.168.1.5", "10.0.0.5", "fd7a:115c:a1e1::1", "8.8.8.8"] {
            #expect(
                !NetworkAddressResolver.isPeerAllowed(denied, mode: .tailscale), "tailscale should refuse \(denied)")
        }

        #expect(throws: ConfigurationError.self) {
            _ = try NetworkAddressResolver.resolve("not-an-ip.example")
        }
        #expect(throws: ConfigurationError.self) {
            _ = try NetworkAddressResolver.resolve("")
        }
    }

    /// Enforces strict localhost / 127.0.0.1 / [::1] matching to stop DNS rebinding on loopback HTTP.
    @Test func loopbackHostHeaderValidationBlocksDNSRebinding() {
        #expect(NetworkAddressResolver.isLoopbackHostHeader("localhost"))
        #expect(NetworkAddressResolver.isLoopbackHostHeader("LOCALHOST:8080"))
        #expect(NetworkAddressResolver.isLoopbackHostHeader("127.0.0.1"))
        #expect(NetworkAddressResolver.isLoopbackHostHeader("127.0.0.1:8080"))
        #expect(NetworkAddressResolver.isLoopbackHostHeader("[::1]"))
        #expect(NetworkAddressResolver.isLoopbackHostHeader("[::1]:8080"))

        #expect(!NetworkAddressResolver.isLoopbackHostHeader(""))
        #expect(!NetworkAddressResolver.isLoopbackHostHeader("localhost.evil.com"))
        #expect(!NetworkAddressResolver.isLoopbackHostHeader("evil.com:8080"))
        #expect(!NetworkAddressResolver.isLoopbackHostHeader("127.0.0.1.evil.com"))
        #expect(!NetworkAddressResolver.isLoopbackHostHeader("user@localhost"))
        #expect(!NetworkAddressResolver.isLoopbackHostHeader("localhost:99999"))
        #expect(!NetworkAddressResolver.isLoopbackHostHeader("192.168.1.10:8080"))
    }

    /// Generates self-signed P-256 certificates in Swift, enforces 0600 key mode, and rejects expired certificates.
    @Test func certificateGenerationInspectionAndExpiryEnforcement() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let certPath = directory.appendingPathComponent("cert.pem").path
        let keyPath = directory.appendingPathComponent("key.pem").path
        let apiKeyPath = directory.appendingPathComponent("api-key").path

        let baseDate = Date(timeIntervalSince1970: 1_800_000_000)
        let info = try CertificateManager.generateSelfSigned(
            commonName: "studio.local",
            dnsNames: ["studio.local", "localhost"],
            ipAddresses: ["192.168.1.42", "127.0.0.1", "::1"],
            validityDays: 30,
            certificatePath: certPath,
            keyPath: keyPath,
            now: baseDate
        )
        #expect(try posixMode(at: keyPath) == 0o600)
        #expect(info.dnsNames == ["studio.local", "localhost"])
        #expect(info.ipAddresses == ["192.168.1.42", "127.0.0.1", "::1"])
        #expect(info.daysRemaining == 30)
        #expect(!info.isExpired)
        #expect(!info.isExpiringSoon)
        #expect(info.sha256Fingerprint.split(separator: ":").count == 32)

        // Expiring within 14 days sets isExpiringSoon.
        let tenDaysLeft = baseDate.addingTimeInterval(20 * 86_400)
        let soonInfo = try CertificateManager.inspectCertificate(at: certPath, now: tenDaysLeft)
        #expect(soonInfo.daysRemaining == 10)
        #expect(soonInfo.isExpiringSoon)
        #expect(!soonInfo.isExpired)

        // Valid certificate builds a NIOSSLContext; expired certificate is refused.
        _ = try CertificateManager.ensureAPIKeyFile(at: apiKeyPath)
        #expect(try posixMode(at: apiKeyPath) == 0o600)
        let firstKey = try String(contentsOfFile: apiKeyPath, encoding: .utf8)
        #expect(try !CertificateManager.ensureAPIKeyFile(at: apiKeyPath))
        #expect(try String(contentsOfFile: apiKeyPath, encoding: .utf8) == firstKey)

        let tlsConfig = Configuration.TLS(
            address: "loopback", port: 8443, certificate: certPath, key: keyPath, apiKeyFile: apiKeyPath)
        _ = try Server.makeTLSContext(tlsConfig, now: baseDate, logWarnings: false)

        let afterExpiry = baseDate.addingTimeInterval(31 * 86_400)
        #expect(throws: ConfigurationError.self) {
            _ = try Server.makeTLSContext(tlsConfig, now: afterExpiry, logWarnings: false)
        }
    }

    /// LaunchAgent declares sockets for all/tailscale/http listeners and sets Bonjour when requested.
    @Test func launchAgentDeclaresMultiAddressHTTPAndBonjourSockets() throws {
        let configuration = try Configuration.resolve(
            values: [
                "model": "/m",
                "socket": "/tmp/o.sock",
                "tls": [
                    "address": "all",
                    "port": 8443,
                    "certificate": "/c",
                    "key": "/k",
                    "api_key_file": "/a",
                    "bonjour": true,
                ],
                "http": [
                    "port": 8080
                ],
            ],
            flags: [:]
        )
        #expect(configuration.tls?.bonjour == true)
        #expect(configuration.http?.address == "loopback")
        #expect(configuration.http?.apiKeyFile == "/a")

        let plist = try LaunchAgent.propertyList(
            configuration: configuration, program: "/bin/oiu", arguments: [])
        let sockets = try #require(plist["Sockets"] as? [String: Any])
        let httpsEntries = try #require(sockets[LaunchdSockets.httpsName] as? [[String: Any]])
        #expect(httpsEntries.map { $0["SockNodeName"] as? String } == ["0.0.0.0", "::"])
        #expect(httpsEntries.map { $0["SockFamily"] as? String } == ["IPv4", "IPv6"])
        #expect(httpsEntries.allSatisfy { $0["Bonjour"] as? String == "oiu" })

        let httpEntries = try #require(sockets[LaunchdSockets.httpName] as? [[String: Any]])
        #expect(httpEntries.map { $0["SockNodeName"] as? String } == ["127.0.0.1", "::1"])
        #expect(httpEntries.allSatisfy { $0["Bonjour"] == nil })

        // Tailscale mode binds 0.0.0.0 and :: so launchd survives Tailscale IP changes while the daemon filters peers.
        let tailscaleConfiguration = try Configuration.resolve(
            values: [
                "model": "/m",
                "tls": [
                    "address": "tailscale",
                    "port": 8443,
                    "certificate": "/c",
                    "key": "/k",
                    "api_key_file": "/a",
                ],
            ],
            flags: [:]
        )
        let tailscalePlist = try LaunchAgent.propertyList(
            configuration: tailscaleConfiguration, program: "/bin/oiu", arguments: [])
        let tailscaleSockets = try #require(tailscalePlist["Sockets"] as? [String: Any])
        let tailscaleHTTPS = try #require(tailscaleSockets[LaunchdSockets.httpsName] as? [[String: Any]])
        #expect(tailscaleHTTPS.map { $0["SockNodeName"] as? String } == ["0.0.0.0", "::"])

        // An explicit fixed IP address keeps exact single-address binding.
        let explicitConfiguration = try Configuration.resolve(
            values: [
                "model": "/m",
                "tls": [
                    "address": "100.64.5.6",
                    "port": 8443,
                    "certificate": "/c",
                    "key": "/k",
                    "api_key_file": "/a",
                ],
            ],
            flags: [:]
        )
        let explicitPlist = try LaunchAgent.propertyList(
            configuration: explicitConfiguration, program: "/bin/oiu", arguments: [])
        let explicitSockets = try #require(explicitPlist["Sockets"] as? [String: Any])
        let singleHTTPS = try #require(explicitSockets[LaunchdSockets.httpsName] as? [String: Any])
        #expect(singleHTTPS["SockNodeName"] as? String == "100.64.5.6")
        #expect(singleHTTPS["SockFamily"] as? String == "IPv4")
    }

    /// Plain HTTP requires an API key file and cannot share a port with HTTPS.
    @Test func configurationRejectsHTTPWithoutKeyOrDuplicatePort() {
        #expect(throws: ConfigurationError.self) {
            _ = try Configuration.resolve(values: ["model": "/m", "http": ["port": 8080]], flags: [:])
        }
        #expect(throws: ConfigurationError.self) {
            _ = try Configuration.resolve(
                values: [
                    "model": "/m",
                    "tls": [
                        "port": 8443, "certificate": "/c", "key": "/k", "api_key_file": "/a",
                    ],
                    "http": ["port": 8443],
                ],
                flags: [:])
        }
    }

    /// Enforces Origin blocking, loopback Host checks, and API key checks on plain HTTP and HTTPS listeners.
    @Test func serverCheckAccessEnforcesBrowserAndKeyGuards() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try makeFakeCheckpoint(in: directory)
        let keyFile = directory.appendingPathComponent("api-key")
        try Data("secret-token\n".utf8).write(to: keyFile)

        var configuration = Configuration()
        configuration.model = model.path
        configuration.http = Configuration.HTTP(address: "loopback", port: 8080, apiKeyFile: keyFile.path)
        configuration.tls = Configuration.TLS(
            address: "loopback", port: 8443, certificate: "/unused", key: "/unused", apiKeyFile: keyFile.path)
        let server = try Server(configuration: configuration, sockets: nil)

        // Unix socket allows requests with no key.
        let plainHead = HTTPRequestHead(version: .http1_1, method: .GET, uri: "/v1/models")
        #expect(server.checkAccess(plainHead, kind: .unix, format: .openAIChat) == nil)

        // HTTPS refuses missing/wrong key with 401 and accepts valid Bearer token.
        #expect(server.checkAccess(plainHead, kind: .https, format: .openAIChat)?.status == 401)
        let authedHead = HTTPRequestHead(
            version: .http1_1, method: .GET, uri: "/v1/models",
            headers: HTTPHeaders([("Host", "localhost:8080"), ("Authorization", "Bearer secret-token")]))
        #expect(server.checkAccess(authedHead, kind: .https, format: .openAIChat) == nil)

        // Loopback plain HTTP accepts valid localhost Host + Bearer key, refuses Origin and bad Host with 403.
        #expect(server.checkAccess(authedHead, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat) == nil)

        let withOrigin = HTTPRequestHead(
            version: .http1_1, method: .GET, uri: "/v1/models",
            headers: HTTPHeaders([
                ("Host", "localhost:8080"), ("Origin", "https://evil.example"),
                ("Authorization", "Bearer secret-token"),
            ]))
        #expect(
            server.checkAccess(withOrigin, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat)?.status == 403)

        let badHost = HTTPRequestHead(
            version: .http1_1, method: .GET, uri: "/v1/models",
            headers: HTTPHeaders([("Host", "evil.example:8080"), ("Authorization", "Bearer secret-token")]))
        #expect(server.checkAccess(badHost, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat)?.status == 403)

        // Insecure non-loopback plain HTTP still blocks Origin (403) and still requires key (401), but allows non-loopback Host.
        #expect(server.checkAccess(badHost, kind: .plainHTTP(loopbackOnly: false), format: .openAIChat) == nil)
        #expect(
            server.checkAccess(withOrigin, kind: .plainHTTP(loopbackOnly: false), format: .openAIChat)?.status == 403)
        let noKeyRemote = HTTPRequestHead(
            version: .http1_1, method: .GET, uri: "/v1/models",
            headers: HTTPHeaders([("Host", "studio.tailnet.ts.net:8080")]))
        #expect(
            server.checkAccess(noKeyRemote, kind: .plainHTTP(loopbackOnly: false), format: .openAIChat)?.status == 401)
    }

    /// Exercises `oiu remote enable` (--local, --lan --bonjour, --tailscale), `status`, `renew`, `doctor`, and `disable`.
    @Test func remoteCommandLifecycleAndDoctorDiagnostics() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try makeFakeCheckpoint(in: directory)
        let configFile = directory.appendingPathComponent("config.toml")
        try Data("{% for m in messages %}{{ m.content }}{% endfor %}".utf8).write(
            to: model.appendingPathComponent("chat_template.jinja"))
        try Data("model = \"\(model.path)\"\n".utf8).write(to: configFile)

        var reinstallCalls: [[String]] = []
        let fixedNow = Date(timeIntervalSince1970: 1_800_000_000)
        let currentNow = NIOLockedValueBox(fixedNow)
        let environment = RemoteCommand.Environment(
            runTailscale: { arguments in
                if arguments == ["ip"] { return "100.64.9.9\n" }
                if arguments == ["status", "--json"] {
                    return #"{"Self":{"DNSName":"studio.tailnet.ts.net."}}"#
                }
                if arguments.first == "cert",
                    let certIdx = arguments.firstIndex(of: "--cert-file"),
                    let keyIdx = arguments.firstIndex(of: "--key-file")
                {
                    let certFile = arguments[certIdx + 1]
                    let keyFile = arguments[keyIdx + 1]
                    let host = arguments.last ?? "studio.tailnet.ts.net"
                    _ = try CertificateManager.generateSelfSigned(
                        commonName: host, dnsNames: [host], ipAddresses: ["100.64.9.9"],
                        validityDays: 90, certificatePath: certFile, keyPath: keyFile,
                        now: currentNow.withLockedValue { $0 })
                    return ""
                }
                throw ConfigurationError(message: "unexpected tailscale invocation: \(arguments)")
            },
            localHostName: { "studio.local" },
            localAddresses: { ["192.168.1.55"] },
            isLaunchAgentInstalled: { true },
            installedArguments: { ["--model", model.path, "--tls-port", "9999"] },
            reinstallLaunchAgent: { arguments in reinstallCalls.append(arguments) },
            now: { currentNow.withLockedValue { $0 } }
        )

        // 1. Enable --lan --bonjour --port 9443
        var settings = try Settings(explicit: configFile.path)
        let lanReport = try RemoteCommand.run(
            ["enable", "--lan", "--bonjour", "--port", "9443"],
            settings: settings, explicitConfig: nil, environment: environment)
        #expect(lanReport["mode"] as? String == "lan")
        #expect(lanReport["address"] as? String == "lan")
        #expect(lanReport["port"] as? Int == 9443)
        #expect(lanReport["bonjour"] as? Bool == true)
        #expect(lanReport["reinstalled"] as? Bool == true)
        #expect(reinstallCalls.last == ["--model", model.path])
        let apiKeyPath = try #require(lanReport["api_key_file"] as? String)
        let secretKey = try String(contentsOfFile: apiKeyPath, encoding: .utf8).trimmingCharacters(
            in: .whitespacesAndNewlines)
        // Neither enable nor status may ever include the raw API key in its output.
        #expect(!String(describing: lanReport).contains(secretKey))

        // 2. Status shows certificate names, fingerprint, days remaining, and never the key.
        settings = try Settings(explicit: configFile.path)
        let statusReport = try RemoteCommand.run(
            ["status"], settings: settings, explicitConfig: configFile.path, environment: environment)
        #expect(statusReport["https_enabled"] as? Bool == true)
        #expect(statusReport["https_bonjour"] as? Bool == true)
        #expect((statusReport["certificate_dns_names"] as? String)?.contains("studio.local") == true)
        #expect(statusReport["certificate_days_remaining"] as? Int == 365)
        #expect(!String(describing: statusReport).contains(secretKey))

        // 3. Doctor reports resolved addresses, certificate days, and warns on stale fixed IP.
        let catalog = try ModelCatalog(settings.configuration)
        let doctorOK = try Commands.diagnose(
            settings.configuration, catalog: catalog, live: false,
            localAddresses: { ["127.0.0.1", "192.168.1.55"] }, now: fixedNow,
            propertyListExists: { false },
            checkMetalToolchain: { (true, "Apple metal ok") },
            availableDiskBytes: { _ in 50_000_000_000 },
            wiredLimitMB: { 0 })
        #expect(doctorOK["tls_addresses"] as? String == "0.0.0.0, ::")
        #expect(doctorOK["tls_certificate_days_remaining"] as? Int == 365)
        #expect(doctorOK["warnings"] == nil)

        var staleIPConfig = settings.configuration
        staleIPConfig.tls?.address = "192.0.2.99"
        let doctorStale = try Commands.diagnose(
            staleIPConfig, catalog: catalog, live: false,
            localAddresses: { ["127.0.0.1"] }, now: fixedNow.addingTimeInterval(355 * 86_400),
            propertyListExists: { false })
        let warningText = try #require(doctorStale["warnings"] as? String)
        #expect(warningText.contains("192.0.2.99"))
        #expect(warningText.contains("expires in 10 day(s)"))

        // 4. Enable --tailscale and renew it.
        let tsReport = try RemoteCommand.run(
            ["enable", "--tailscale", "--port", "8443"],
            settings: settings, explicitConfig: configFile.path, environment: environment)
        #expect(tsReport["address"] as? String == "tailscale")
        #expect(tsReport["base_url"] as? String == "https://studio.tailnet.ts.net:8443/v1")
        #expect(tsReport["days_remaining"] as? Int == 90)

        currentNow.withLockedValue { $0 = fixedNow.addingTimeInterval(60 * 86_400) }
        settings = try Settings(explicit: configFile.path)
        let renewReport = try RemoteCommand.run(
            ["renew"], settings: settings, explicitConfig: configFile.path, environment: environment)
        #expect(renewReport["status"] as? String == "renewed")
        #expect(renewReport["days_remaining"] as? Int == 90)

        // 5. Disable removes all network listeners and keeps only the Unix socket.
        settings = try Settings(explicit: configFile.path)
        let disableReport = try RemoteCommand.run(
            ["disable"], settings: settings, explicitConfig: nil, environment: environment)
        #expect(disableReport["status"] as? String == "disabled")
        #expect(disableReport["reinstalled"] as? Bool == true)
        let afterDisable = try Settings(explicit: configFile.path)
        #expect(afterDisable.configuration.tls == nil)
        #expect(afterDisable.configuration.http == nil)
    }

    /// Verifies that dual-stack IPv4+IPv6 binding on loopback (`127.0.0.1` + `::1`) works without EADDRINUSE.
    @Test func dualStackLoopbackTCPBindingSucceeds() async throws {
        let group = MultiThreadedEventLoopGroup.singleton
        let v4 = try await Server.bindTCP(group: group, address: "127.0.0.1", port: 0, tls: nil)
        let boundPort = try #require(v4.channel.localAddress?.port)
        let v6 = try await Server.bindTCP(group: group, address: "::1", port: boundPort, tls: nil)
        #expect(v6.channel.localAddress?.port == boundPort)
        try await v4.channel.close()
        try await v6.channel.close()
    }

    /// Verifies legacy single-key compatibility, named `LABEL:KEY` files, `oiu remote keys` CLI
    /// management, live key revocation on reload, and per-IP HTTP 429 failed-auth rate limiting.
    @Test func namedMultiKeyAuthAndRateLimiting() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try makeFakeCheckpoint(in: directory)
        let keyFile = directory.appendingPathComponent("api-keys")
        let configFile = directory.appendingPathComponent("config.toml")
        try PrivateFile.write(Data("legacy-key\n".utf8), to: keyFile.path)
        try Data(
            """
            model = "\(model.path)"
            [http]
            port = 18082
            api_key_file = "\(keyFile.path)"
            """.utf8
        ).write(to: configFile)

        // Add two named keys alongside the legacy key via `oiu remote keys`.
        let settings = try Settings(explicit: configFile.path)
        let addedLaptop = try RemoteCommand.run(
            ["keys", "add", "laptop"], settings: settings, explicitConfig: configFile.path)
        let laptopSecret = try #require(addedLaptop["api_key"] as? String)
        let addedPhone = try RemoteCommand.run(
            ["keys", "add", "phone"], settings: settings, explicitConfig: configFile.path)
        let phoneSecret = try #require(addedPhone["api_key"] as? String)

        // Listing returns labels only and never exposes secrets.
        let listed = try RemoteCommand.run(["keys", "list"], settings: settings, explicitConfig: configFile.path)
        let rows = try #require(listed["keys"] as? [[String: Any]])
        let labels = rows.compactMap { $0["label"] as? String }
        #expect(labels == ["(default)", "laptop", "phone"])
        let encodedList = String(decoding: try JSONSerialization.data(withJSONObject: listed), as: UTF8.self)
        #expect(!encodedList.contains(laptopSecret))
        #expect(!encodedList.contains(phoneSecret))

        let configuration = try Configuration.load(arguments: ["--config", configFile.path])
        let server = try Server(
            configuration: configuration, sockets: nil, reloadArguments: ["--config", configFile.path])

        // All three keys authenticate cleanly.
        for token in ["legacy-key", laptopSecret, phoneSecret] {
            let head = HTTPRequestHead(
                version: .http1_1, method: .GET, uri: "/v1/models",
                headers: HTTPHeaders([("Host", "localhost:18082"), ("Authorization", "Bearer \(token)")]))
            #expect(
                server.checkAccess(head, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat, peerIP: "127.0.0.1")
                    == nil)
        }

        // Revoking `phone` takes effect live after `reload()`, while `laptop` still works.
        let revoked = try RemoteCommand.run(
            ["keys", "revoke", "phone"], settings: settings, explicitConfig: configFile.path)
        #expect(revoked["status"] as? String == "revoked")
        #expect(await server.reload() == true)

        let revokedHead = HTTPRequestHead(
            version: .http1_1, method: .GET, uri: "/v1/models",
            headers: HTTPHeaders([("Host", "localhost:18082"), ("Authorization", "Bearer \(phoneSecret)")]))
        #expect(
            server.checkAccess(
                revokedHead, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat, peerIP: "127.0.0.1")?.status
                == 401)

        let laptopHead = HTTPRequestHead(
            version: .http1_1, method: .GET, uri: "/v1/models",
            headers: HTTPHeaders([("Host", "localhost:18082"), ("Authorization", "Bearer \(laptopSecret)")]))
        #expect(
            server.checkAccess(
                laptopHead, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat, peerIP: "127.0.0.1") == nil)

        // Per-IP failed-auth rate limiter throttles after 10 failures with 429 + Retry-After, and never throttles Unix socket.
        let attackerIP = "198.51.100.42"
        for _ in 0..<10 {
            _ = server.authRateLimiter.recordFailure(for: attackerIP)
        }
        let throttled = server.checkAccess(
            laptopHead, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat, peerIP: attackerIP)
        #expect(throttled?.status == 429)
        #expect(throttled?.code == "rate_limit_exceeded")
        #expect((throttled?.retryAfter ?? 0) >= 1)
        #expect(server.checkAccess(laptopHead, kind: .unix, format: .openAIChat, peerIP: attackerIP) == nil)
        server.authRateLimiter.recordSuccess(for: attackerIP)
        #expect(
            server.checkAccess(
                laptopHead, kind: .plainHTTP(loopbackOnly: true), format: .openAIChat, peerIP: attackerIP) == nil)
    }
}
