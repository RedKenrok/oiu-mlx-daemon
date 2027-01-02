import Darwin
import Foundation
import OIUConfig
import OIUNetwork
import OIUPrompt

/// Status, version/daemon parity, and offline/live doctor checks for `Commands`.
extension Commands {
    /// Returns the installed LaunchAgent executable (`oiud` when referenced by the LaunchAgent
    /// property list or present in the program directory, falling back to `oiu`).
    static func installedLaunchAgentExecutable(
        propertyListFile: URL = LaunchAgent.propertyListFile,
        programDirectory: URL = LaunchAgent.programDirectory
    ) -> URL {
        if let data = try? Data(contentsOf: propertyListFile),
            let plist = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
            let programArguments = plist["ProgramArguments"] as? [String],
            let first = programArguments.first, !first.isEmpty
        {
            return URL(fileURLWithPath: first)
        }
        let daemon = programDirectory.appendingPathComponent("oiud")
        if FileManager.default.isExecutableFile(atPath: daemon.path) {
            return daemon
        }
        return programDirectory.appendingPathComponent("oiu")
    }

    /// Reads the version and revision reported by an `oiu` or `oiud` executable, or nil when
    /// it does not exist or predates `--version`.
    static func installedProgramVersion(
        at executable: URL = Commands.installedLaunchAgentExecutable()
    ) -> (version: String, revision: String)? {
        guard FileManager.default.isExecutableFile(atPath: executable.path) else { return nil }
        let process = Process()
        process.executableURL = executable
        process.arguments = ["--version", "--json"]
        let output = Pipe()
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        guard (try? process.run()) != nil else { return nil }
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        let data = output.fileHandleForReading.readDataToEndOfFile()
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let version = object["version"] as? String,
            let revision = object["revision"] as? String
        else { return nil }
        return (version: version, revision: revision)
    }

    /// Checks that the sibling `oiud` daemon executable next to `oiu` exists and matches this
    /// CLI's version and revision. Returns `(nil, nil)` when invoked outside an `oiu` binary
    /// (for example inside the test runner).
    static func siblingDaemonParity(
        currentExecutable: URL? = Bundle.main.executableURL?.resolvingSymlinksInPath(),
        readVersion: (URL) -> (version: String, revision: String)? = { Commands.installedProgramVersion(at: $0) },
        currentVersion: String = Commands.version,
        currentRevision: String = Commands.revision
    ) -> (status: String?, warning: String?) {
        guard let executable = currentExecutable, executable.lastPathComponent == "oiu" else {
            return (nil, nil)
        }
        let daemonURL = executable.deletingLastPathComponent().appendingPathComponent("oiud")
        guard FileManager.default.isExecutableFile(atPath: daemonURL.path) else {
            return (
                "missing",
                "sibling daemon binary not found at \(daemonURL.path); rebuild with make build so oiu serve and oiu calibrate can launch oiud"
            )
        }
        guard let daemon = readVersion(daemonURL) else {
            return (
                "unknown",
                "sibling daemon binary at \(daemonURL.path) does not report its version (this oiu is \(currentVersion) \(currentRevision)); rebuild with make build"
            )
        }
        guard daemon.version == currentVersion && daemon.revision == currentRevision else {
            return (
                "mismatch (\(daemon.version) \(daemon.revision))",
                "sibling daemon binary at \(daemonURL.path) is \(daemon.version) (\(daemon.revision)), while this oiu is \(currentVersion) (\(currentRevision)); rebuild with make build so CLI and daemon match"
            )
        }
        return ("ok (\(daemon.version) \(daemon.revision))", nil)
    }

    /// Returns a warning when the installed LaunchAgent program differs from the currently running
    /// `oiu` binary (for example after `brew upgrade` or `make build`), or nil when up to date.
    static func installedProgramMismatchWarning(
        propertyListExists: () -> Bool = { FileManager.default.fileExists(atPath: LaunchAgent.propertyListFile.path) },
        installedBinaryPath: String = Commands.installedLaunchAgentExecutable().path,
        readInstalledVersion: () -> (version: String, revision: String)? = { Commands.installedProgramVersion() },
        currentVersion: String = Commands.version,
        currentRevision: String = Commands.revision
    ) -> String? {
        guard propertyListExists() else { return nil }
        guard let installed = readInstalledVersion() else {
            return
                "installed program at \(installedBinaryPath) does not report its version (this oiu is \(currentVersion) \(currentRevision)); run oiu install to update it"
        }
        guard installed.version != currentVersion || installed.revision != currentRevision else { return nil }
        return
            "installed program at \(installedBinaryPath) is \(installed.version) (\(installed.revision)), while this oiu is \(currentVersion) (\(currentRevision)); run oiu install to update it"
    }

    /// The LaunchAgent's state (or a live foreground daemon started with `oiu serve`), and its
    /// process, memory and requests, all without connecting to the socket.
    static func status(
        cacheDirectory: String?,
        configuration: Configuration? = nil,
        propertyListExists: () -> Bool = { FileManager.default.fileExists(atPath: LaunchAgent.propertyListFile.path) },
        launchctlPrint: () -> String? = {
            try? LaunchAgent.launchctl("print", LaunchAgent.domain + "/" + LaunchAgent.label)
        },
        readInstalledVersion: () -> (version: String, revision: String)? = { Commands.installedProgramVersion() },
        siblingDaemonCheck: () -> (status: String?, warning: String?) = { Commands.siblingDaemonParity() },
        isProcessAlive: (Int32) -> Bool = { kill($0, 0) == 0 }
    ) -> [String: Any] {
        let installed = propertyListExists()
        let details = launchctlPrint()
        let launchdPID = details.flatMap(processIdentifier)
        let launchdRunning = details?.contains("state = running") == true
        var state =
            launchdRunning ? "running" : details != nil ? "waiting" : installed ? "inactive" : "not installed"
        var report: [String: Any] = [
            "state": state, "installed": installed, "log": "unified log (subsystem \(LogConfiguration.subsystem))",
        ]
        var warnings: [String] = []
        if let mismatch = installedProgramMismatchWarning(
            propertyListExists: { installed }, readInstalledVersion: readInstalledVersion)
        {
            warnings.append(mismatch)
        }
        let sibling = siblingDaemonCheck()
        if let siblingWarning = sibling.warning {
            warnings.append(siblingWarning)
        }
        if let configuration, let catalog = try? ModelCatalog(configuration) {
            let missingTemplates = catalog.models.compactMap { model -> String? in
                guard !catalog.capabilities(for: model).embeddings else { return nil }
                let folder = URL(fileURLWithPath: model.model)
                guard !ChatTemplateFetcher.hasChatTemplate(in: folder, configuredPath: model.chatTemplate) else {
                    return nil
                }
                return ChatTemplateFetcher.missingTemplateMessage(
                    for: folder, modelName: model.resolvedModelID, settingsName: model.settingsName)
            }
            warnings.append(contentsOf: missingTemplates)
            warnings.append(contentsOf: CalibrationMetadata.warnings(for: catalog.models))
        }
        if let cacheDirectory {
            let recorded = RecordedRequestsStore.usage(in: cacheDirectory)
            if recorded.count > 0 || configuration?.recordRequests == true {
                report["recorded_requests_count"] = recorded.count
                report["recorded_requests_bytes"] = recorded.bytes
            }
        }
        if !warnings.isEmpty {
            report["warning"] = warnings.joined(separator: "\n")
        }
        if launchdRunning, let pid = launchdPID {
            report["pid"] = Int(pid)
            if let footprint = footprintBytes(pid) { report["memory_mb"] = Int(footprint >> 20) }
            if let cacheDirectory, let daemon = DaemonState.report(cacheDirectory: cacheDirectory, pid: pid) {
                report.merge(daemon) { $1 }
            }
            return report
        }
        // Check `daemon.json` in the configured cache directory so `oiu status` also reports a
        // foreground daemon started with `oiu serve` without connecting to its socket.
        if let cacheDirectory,
            let foreground = DaemonState.liveReport(cacheDirectory: cacheDirectory, isProcessAlive: isProcessAlive)
        {
            state = "running (foreground)"
            report["state"] = state
            report["pid"] = Int(foreground.pid)
            if let footprint = footprintBytes(foreground.pid) { report["memory_mb"] = Int(footprint >> 20) }
            report.merge(foreground.fields) { $1 }
        }
        return report
    }

    /// Parsed options for `oiu status`.
    struct StatusOptions: Equatable {
        let watch: Bool
        let intervalSeconds: Double
        let explicitConfig: String?
    }

    /// Parses optional `--watch`, `--interval SECONDS`, and `--config FILE` arguments for `oiu status`.
    static func parseStatusOptions(_ words: [String]) throws -> StatusOptions {
        var watch = false
        var intervalSeconds = 1.0
        var hasInterval = false
        var explicitConfig: String?
        var index = 0
        while index < words.count {
            let word = words[index]
            switch word {
            case "--watch":
                watch = true
                index += 1
            case "--interval":
                guard index + 1 < words.count,
                    let value = Double(words[index + 1]), value.isFinite, value >= 0.2
                else {
                    throw ConfigurationError(
                        message: "usage: oiu status [--watch [--interval SECONDS]] (interval >= 0.2)")
                }
                intervalSeconds = value
                hasInterval = true
                index += 2
            case let prefixed where prefixed.hasPrefix("--interval="):
                let raw = String(prefixed.dropFirst("--interval=".count))
                guard let value = Double(raw), value.isFinite, value >= 0.2 else {
                    throw ConfigurationError(
                        message: "usage: oiu status [--watch [--interval SECONDS]] (interval >= 0.2)")
                }
                intervalSeconds = value
                hasInterval = true
                index += 1
            case "--config":
                guard index + 1 < words.count else { throw ConfigurationError(message: "missing --config path") }
                explicitConfig = words[index + 1]
                index += 2
            case let prefixed where prefixed.hasPrefix("--config="):
                let value = String(prefixed.dropFirst("--config=".count))
                guard !value.isEmpty else { throw ConfigurationError(message: "missing --config path") }
                explicitConfig = value
                index += 1
            default:
                throw ConfigurationError(message: "usage: oiu status [--watch [--interval SECONDS]]")
            }
        }
        if hasInterval && !watch {
            throw ConfigurationError(message: "--interval requires --watch")
        }
        return StatusOptions(watch: watch, intervalSeconds: intervalSeconds, explicitConfig: explicitConfig)
    }

    /// Streams live `oiu status` ticks at `intervalSeconds` without waking an asleep LaunchAgent,
    /// redrawing in place on a terminal or printing one JSON object per line when `json` is true.
    static func runStatusWatch(_ words: [String], json: Bool) throws {
        let options = try parseStatusOptions(words)
        let installed = (try? Data(contentsOf: LaunchAgent.propertyListFile)).flatMap {
            try? PropertyListSerialization.propertyList(from: $0, format: nil) as? [String: Any]
        }
        let loadedSettings = try? Settings(explicit: options.explicitConfig, installed: installed)
        let isTTY = !json && isatty(STDOUT_FILENO) != 0
        let sleepMicros = useconds_t(max(200_000, Int(options.intervalSeconds * 1_000_000)))
        var previousDiskRead: Int?
        var previousDiskWritten: Int?
        var previousAnswerTokens: Int?
        while true {
            var snapshot = status(
                cacheDirectory: loadedSettings?.configuration.cacheDirectory,
                configuration: loadedSettings?.configuration)
            if let counters = snapshot["counters"] as? [String: Any] {
                let diskRead = counters["disk_bytes_read"] as? Int ?? 0
                let diskWritten = counters["disk_bytes_written"] as? Int ?? 0
                let answerTokens = counters["answer_tokens"] as? Int ?? 0
                if let prevRead = previousDiskRead, let prevWritten = previousDiskWritten,
                    let prevAnswer = previousAnswerTokens
                {
                    let deltaRead = max(0, diskRead - prevRead)
                    let deltaWritten = max(0, diskWritten - prevWritten)
                    let deltaAnswer = max(0, answerTokens - prevAnswer)
                    snapshot["delta_disk_bytes_read"] = deltaRead
                    snapshot["delta_disk_bytes_written"] = deltaWritten
                    snapshot["delta_answer_tokens"] = deltaAnswer
                }
                previousDiskRead = diskRead
                previousDiskWritten = diskWritten
                previousAnswerTokens = answerTokens
            }
            if isTTY {
                FileHandle.standardOutput.write(Data("\u{001B}[2J\u{001B}[H".utf8))
            }
            try output(snapshot, json: json)
            fflush(stdout)
            usleep(sleepMicros)
        }
    }

    /// Checks whether the Xcode Metal shader compiler (`xcrun metal -v`) is installed and working.
    static func defaultCheckMetalToolchain() -> (available: Bool, detail: String) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        process.arguments = ["metal", "-v"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        guard (try? process.run()) != nil else {
            return (false, "could not launch xcrun metal -v")
        }
        process.waitUntilExit()
        let text = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        let firstLine =
            text.split(separator: "\n", omittingEmptySubsequences: true).first.map(String.init) ?? ""
        return (process.terminationStatus == 0, firstLine.isEmpty ? "ok" : firstLine)
    }

    /// Reads free disk space in bytes on the volume containing `directory`.
    static func defaultAvailableDiskBytes(at directory: URL) -> Int64? {
        guard
            let values = try? directory.resourceValues(
                forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey])
        else { return nil }
        if let important = values.volumeAvailableCapacityForImportantUsage, important > 0 {
            return important
        }
        if let basic = values.volumeAvailableCapacity {
            return Int64(basic)
        }
        return nil
    }

    /// Reads `iogpu.wired_limit_mb` via `sysctlbyname` (returns 0 when macOS uses the default working set).
    static func defaultWiredLimitMB() -> Int {
        var value: Int64 = 0
        var size = MemoryLayout<Int64>.size
        if sysctlbyname("iogpu.wired_limit_mb", &value, &size, nil, 0) == 0 {
            return Int(value)
        }
        var value32: Int32 = 0
        var size32 = MemoryLayout<Int32>.size
        if sysctlbyname("iogpu.wired_limit_mb", &value32, &size32, nil, 0) == 0 {
            return Int(value32)
        }
        return 0
    }

    /// The configuration of the LaunchAgent when it reads the settings file of `settings`, or nil otherwise. With `--config`, `settings` uses the variables of the shell, while the daemon uses those of its installation.
    static func serviceConfiguration(for settings: Settings, installed: [String: Any]?) -> Configuration? {
        guard let installed, let service = try? Settings(explicit: nil, installed: installed) else { return nil }
        let files = [settings, service].map { $0.file.standardizedFileURL.resolvingSymlinksInPath().path }
        return files[0] == files[1] ? service.configuration : nil
    }

    /// Warns when the LaunchAgent looks for models in another Hugging Face cache than the tools in this shell, whose variables are in `shell`. New downloads then do not appear. Returns nil when the settings name the folder or one path.
    static func movedCacheWarning(_ configuration: Configuration, shell: [String: String]) -> String? {
        let usesDirectory = configuration.modelsDirectory != nil || CheckpointName(setting: configuration.model) != nil
        guard usesDirectory, let installed = configuration.defaultCache else { return nil }
        let current = HuggingFaceCache(environment: shell)
        let paths = [installed, current].map { URL(fileURLWithPath: $0.path).standardizedFileURL.path }
        guard paths[0] != paths[1] else { return nil }
        let reason = current.variable.map { " because of \($0)" } ?? ""
        return
            "the LaunchAgent looks for models in \(paths[0]), but the Hugging Face tools in this shell use \(paths[1])\(reason); run oiu install to use that folder"
    }

    /// Catch missing files and unusable paths without allocating weights or opening a listener.
    /// Also checks Metal toolchain, chat templates, cache free disk space, calibration freshness,
    /// `iogpu.wired_limit_mb`, resolved network addresses, and certificate expiry; `--live` probes
    /// Unix socket, HTTPS, and plain HTTP listeners using SwiftNIO without spawning curl.
    /// `service` is the configuration of the LaunchAgent when it differs from `configuration`.
    @discardableResult
    static func diagnose(
        _ configuration: Configuration,
        catalog: ModelCatalog,
        service: Configuration? = nil,
        live: Bool,
        runTailscale: NetworkAddressResolver.TailscaleCommand = NetworkAddressResolver.defaultRunTailscale,
        localAddresses: () -> [String] = { NetworkAddressResolver.localInterfaceAddresses(includeLoopback: true) },
        now: Date = Date(),
        propertyListExists: () -> Bool = { FileManager.default.fileExists(atPath: LaunchAgent.propertyListFile.path) },
        readInstalledVersion: () -> (version: String, revision: String)? = { Commands.installedProgramVersion() },
        siblingDaemonCheck: () -> (status: String?, warning: String?) = { Commands.siblingDaemonParity() },
        checkMetalToolchain: () -> (available: Bool, detail: String) = Commands.defaultCheckMetalToolchain,
        availableDiskBytes: (URL) -> Int64? = Commands.defaultAvailableDiskBytes,
        wiredLimitMB: () -> Int = Commands.defaultWiredLimitMB,
        totalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory,
        shell: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> [String: Any] {
        let manager = FileManager.default
        for model in catalog.models {
            let folder = URL(fileURLWithPath: model.model)
            guard ModelCatalog.isCheckpoint(folder) else {
                throw ConfigurationError(message: "incomplete checkpoint: \(model.model)")
            }
            let data = try Data(contentsOf: folder.appendingPathComponent("config.json"))
            _ = try JSONSerialization.jsonObject(with: data)
        }
        guard configuration.socket.utf8.count < MemoryLayout.size(ofValue: sockaddr_un().sun_path) else {
            throw ConfigurationError(message: "Unix socket path is too long")
        }
        var writableCacheParent = URL(fileURLWithPath: configuration.cacheDirectory).standardizedFileURL
        for path in [configuration.cacheDirectory, (configuration.socket as NSString).deletingLastPathComponent] {
            var parent = URL(fileURLWithPath: path).standardizedFileURL
            while !manager.fileExists(atPath: parent.path) { parent.deleteLastPathComponent() }
            if path == configuration.cacheDirectory {
                writableCacheParent = parent
            }
            guard manager.isWritableFile(atPath: parent.path),
                try parent.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true
            else { throw ConfigurationError(message: "cannot create files under \(path)") }
        }
        var extra: [String: Any] = [:]
        var warnings: [String] = []
        if let mismatch = installedProgramMismatchWarning(
            propertyListExists: propertyListExists, readInstalledVersion: readInstalledVersion)
        {
            warnings.append(mismatch)
        }
        let sibling = siblingDaemonCheck()
        if let siblingStatus = sibling.status {
            extra["sibling_daemon"] = siblingStatus
        }
        if let siblingWarning = sibling.warning {
            warnings.append(siblingWarning)
        }

        // Check Metal toolchain availability (`xcrun metal -v`).
        let metal = checkMetalToolchain()
        extra["metal_toolchain"] = metal.available ? metal.detail : "missing"
        if !metal.available {
            warnings.append(
                "Metal toolchain check failed (xcrun metal -v: \(metal.detail)); install it with xcodebuild -downloadComponent MetalToolchain"
            )
        }

        // Check missing chat templates for non-embedding checkpoints.
        for model in catalog.models where !catalog.capabilities(for: model).embeddings {
            let folder = URL(fileURLWithPath: model.model)
            if !ChatTemplateFetcher.hasChatTemplate(in: folder, configuredPath: model.chatTemplate) {
                warnings.append(
                    ChatTemplateFetcher.missingTemplateMessage(
                        for: folder, modelName: model.resolvedModelID, settingsName: model.settingsName))
            }
        }

        if let warning = movedCacheWarning(service ?? configuration, shell: shell) { warnings.append(warning) }
        warnings.append(contentsOf: catalog.warnings)
        warnings.append(contentsOf: catalog.memoryCacheWarnings(totalMemory: totalMemory))

        // Check free disk space in cache_directory against disk_cache.
        let requiredCacheBytes = max(
            configuration.diskCache.bytes, catalog.models.map(\.diskCache.bytes).max() ?? 0)
        if let freeBytes = availableDiskBytes(writableCacheParent) {
            let freeGB = (Double(freeBytes) / 1e9 * 10).rounded() / 10
            extra["cache_free_gb"] = freeGB
            if freeBytes < Int64(requiredCacheBytes) {
                warnings.append(
                    String(
                        format:
                            "free disk space in %@ (%.1f GB) is smaller than disk_cache (%@)",
                        configuration.cacheDirectory, freeGB, ByteSize(bytes: requiredCacheBytes).description))
            }
        }

        // Check stale calibrations and `iogpu.wired_limit_mb` against calibrated working sets.
        warnings.append(contentsOf: CalibrationMetadata.warnings(for: catalog.models))
        let currentWiredLimitMB = wiredLimitMB()
        extra["wired_limit_mb"] = currentWiredLimitMB
        if currentWiredLimitMB > 0 {
            let wiredLimitBytes = currentWiredLimitMB * 1024 * 1024
            let calibrationRecords = CalibrationMetadata.Record.load(cacheDirectory: configuration.cacheDirectory)
            for model in catalog.models {
                guard let record = calibrationRecords[model.name.fullName],
                    wiredLimitBytes < record.workingSetBytes
                else { continue }
                warnings.append(
                    String(
                        format:
                            "iogpu.wired_limit_mb (%d MB, %.1f GB) is below the calibrated working set (%.1f GB) for %@",
                        currentWiredLimitMB, Double(wiredLimitBytes) / 1e9, Double(record.workingSetBytes) / 1e9,
                        model.resolvedModelID))
            }
        }

        let activeLocalAddresses = Set(localAddresses())
        var resolvedTLSAddresses: [String] = []
        if let tls = configuration.tls {
            let info = try CertificateManager.inspectCertificate(at: tls.certificate, now: now)
            _ = try TLSContextBuilder.makeTLSContext(tls, now: now, logWarnings: false)
            _ = try APIKeyStore.read(at: tls.apiKeyFile)
            resolvedTLSAddresses = try NetworkAddressResolver.resolve(tls.address, runTailscale: runTailscale)
            extra["tls_addresses"] = resolvedTLSAddresses.joined(separator: ", ")
            extra["tls_certificate_days_remaining"] = info.daysRemaining
            if info.isExpiringSoon {
                warnings.append(
                    "TLS certificate at \(tls.certificate) expires in \(info.daysRemaining) day(s); run oiu remote renew"
                )
            }
            if NetworkAddressResolver.isFixedIPAddress(tls.address), !activeLocalAddresses.contains(tls.address) {
                warnings.append(
                    "tls.address \(tls.address) is not currently assigned to any local interface on this Mac")
            }
        }
        var resolvedHTTPAddresses: [String] = []
        if let http = configuration.http {
            _ = try APIKeyStore.read(at: http.apiKeyFile)
            resolvedHTTPAddresses = try NetworkAddressResolver.resolve(http.address, runTailscale: runTailscale)
            extra["http_addresses"] = resolvedHTTPAddresses.joined(separator: ", ")
            if NetworkAddressResolver.isFixedIPAddress(http.address), !activeLocalAddresses.contains(http.address) {
                warnings.append(
                    "http.insecure_address \(http.address) is not currently assigned to any local interface on this Mac"
                )
            }
        }
        if !warnings.isEmpty {
            extra["warnings"] = warnings.joined(separator: "; ")
        }
        guard live else { return extra }
        for endpoint in ["/health", "/v1/models"] {
            let status = try LiveListenerProbe.probeUnixSocket(at: configuration.socket, endpoint: endpoint)
            guard status == 200 else {
                throw ConfigurationError(message: "socket check failed for \(endpoint) (HTTP \(status))")
            }
        }
        extra["live_socket"] = "ok"
        if let tls = configuration.tls {
            let host = LiveListenerProbe.probeHost(for: tls.address, resolvedAddresses: resolvedTLSAddresses)
            let status = try LiveListenerProbe.probeHTTPS(
                host: host, port: tls.port, certificatePath: tls.certificate)
            guard status == 401 else {
                throw ConfigurationError(
                    message:
                        "HTTPS listener at \(host):\(tls.port) returned HTTP \(status) without an API key (expected 401)"
                )
            }
            extra["live_https"] = "ok (TLS verified, 401 without key)"
        }
        if let http = configuration.http {
            let host = LiveListenerProbe.probeHost(for: http.address, resolvedAddresses: resolvedHTTPAddresses)
            let status = try LiveListenerProbe.probePlainHTTP(host: host, port: http.port)
            guard status == 401 else {
                throw ConfigurationError(
                    message:
                        "HTTP listener at \(host):\(http.port) returned HTTP \(status) without an API key (expected 401)"
                )
            }
            extra["live_http"] = "ok (401 without key)"
        }
        return extra
    }
}
