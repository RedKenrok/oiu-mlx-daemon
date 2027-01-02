import Foundation
import OIUConfig

/// Installs and removes the LaunchAgent that starts the daemon on demand.
///
/// The LaunchAgent runs in the user's login session, so installing it needs no
/// root rights. A LaunchDaemon would also run after a logout and does get the
/// GPU, but it needs sudo and the Mac sleeps at the login window anyway.
/// launchd keeps the sockets open while the daemon is gone and starts it on the
/// first connection.
public enum LaunchAgent {
    public static let label = "local.oiu"

    static var home: URL { FileManager.default.homeDirectoryForCurrentUser }
    public static var propertyListFile: URL { home.appending(path: "Library/LaunchAgents/\(label).plist") }
    /// The program and its resource bundles are copied here, so a rebuild or a
    /// cleaned build folder never changes or removes the program launchd runs.
    static var programDirectory: URL { home.appending(path: "Library/Application Support/oiu/bin") }
    /// Legacy log file removed on `oiu install` now that operational logs go to the unified log (`local.oiu`).
    static var logFile: URL { home.appending(path: "Library/Logs/oiu.log") }
    static var domain: String { "gui/\(getuid())" }

    /// The LaunchAgent's contents.
    ///
    /// Every path is absolute, because launchd does not expand `~`. The arguments
    /// are the settings flags given to `oiu install`, so the daemon reads the same
    /// configuration file and flags that were checked at installation. launchd does not
    /// pass on the variables of the shell, so `variables` adds those that the daemon needs.
    static func propertyList(
        configuration: Configuration,
        program: String,
        arguments: [String],
        variables: [String: String] = [:],
        runTailscale: NetworkAddressResolver.TailscaleCommand = NetworkAddressResolver.defaultRunTailscale
    ) throws -> [String: Any] {
        var sockets: [String: Any] = [
            // 384 is mode 0600: the socket file is the access control on this Mac.
            LaunchdSocketNames.unixName: ["SockPathName": configuration.socket, "SockPathMode": 384]
        ]
        if let tls = configuration.tls {
            let addresses = try NetworkAddressResolver.resolve(tls.address, runTailscale: runTailscale)
            sockets[LaunchdSocketNames.httpsName] = socketEntries(
                addresses: addresses, port: tls.port, bonjour: tls.bonjour)
        }
        if let http = configuration.http {
            let addresses = try NetworkAddressResolver.resolve(http.address, runTailscale: runTailscale)
            sockets[LaunchdSocketNames.httpName] = socketEntries(
                addresses: addresses, port: http.port, bonjour: false)
        }
        var contents: [String: Any] = [
            "Label": label,
            "ProgramArguments": [program, "serve"] + arguments,
            // Relative paths in the arguments then mean what they meant at installation.
            "WorkingDirectory": FileManager.default.currentDirectoryPath,
            "Sockets": sockets,
            // Without KeepAlive, launchd does not restart the daemon after an idle exit.
            "KeepAlive": false,
            "RunAtLoad": false,
            // The default type lets macOS slow a background job down, and a model
            // turn is work the user is waiting for.
            "ProcessType": "Interactive",
            // Give a running answer and disk cache writes room to finish cleanly instead of
            // launchd's 20 s default before SIGKILL.
            "ExitTimeOut": 120,
            // launchd defaults to a soft limit of 256 open files, which multi-shard checkpoints,
            // listeners, queued connections, and SSD segment reads can exhaust.
            "SoftResourceLimits": ["NumberOfFiles": 4096],
        ]
        if !variables.isEmpty { contents["EnvironmentVariables"] = variables }
        return contents
    }

    /// Formats one or more resolved IP addresses into a launchd Sockets entry (dictionary or array of dictionaries).
    static func socketEntries(addresses: [String], port: Int, bonjour: Bool) -> Any {
        let entries: [[String: Any]] = addresses.map { address in
            var entry: [String: Any] = [
                "SockFamily": NetworkAddressResolver.socketFamily(for: address),
                "SockNodeName": address,
                "SockServiceName": String(port),
                "SockType": "stream",
            ]
            if bonjour {
                entry["Bonjour"] = "oiu"
            }
            return entry
        }
        return entries.count == 1 ? entries[0] : entries
    }

    /// Injectable environment for testing installation, rollback, and uninstallation with a fake launchctl.
    struct Environment {
        var propertyListFile: URL
        var programDirectory: URL
        var logFile: URL
        var endpointFile: URL? = nil
        var sourceExecutable: URL?
        var domain: String
        var runLaunchctl: ([String]) throws -> String
        var waitForSocket: (String) -> Bool
        var runTailscale: NetworkAddressResolver.TailscaleCommand = NetworkAddressResolver.defaultRunTailscale
        var isProcessAlive: (Int32) -> Bool = { kill($0, 0) == 0 }
        var sleepMilliseconds: (Int) -> Void = { usleep(UInt32($0) * 1000) }
        var unloadTimeoutSeconds: Int = Commands.defaultUnloadTimeout
        var cutShortGraceSeconds: Int = Commands.defaultCutShortGraceSeconds
        /// The environment variables of the shell, of which the installation saves those that can move the Hugging Face cache.
        var variables: [String: String] = ProcessInfo.processInfo.environment

        /// Default production environment using the current user's Library folders and /bin/launchctl.
        static var live: Environment {
            Environment(
                propertyListFile: LaunchAgent.propertyListFile,
                programDirectory: LaunchAgent.programDirectory,
                logFile: LaunchAgent.logFile,
                endpointFile: EndpointDiscovery.defaultFile,
                sourceExecutable: Bundle.main.executableURL?.resolvingSymlinksInPath(),
                domain: LaunchAgent.domain,
                runLaunchctl: { try LaunchAgent.runSystemLaunchctl($0) },
                waitForSocket: { socketPath in
                    LaunchAgent.waitForPrivateSocket(at: socketPath)
                })
        }
    }

    /// Waits up to 5 seconds for `socketPath` to appear as a Unix domain socket with mode 0600.
    static func waitForPrivateSocket(at socketPath: String, attempts: Int = 50) -> Bool {
        for _ in 0..<attempts {
            var status = stat()
            if lstat(socketPath, &status) == 0,
                (status.st_mode & S_IFMT) == S_IFSOCK,
                (status.st_mode & 0o777) == 0o600
            {
                return true
            }
            usleep(100_000)
        }
        return false
    }

    /// Copies the program into a staging folder, swaps it into place, writes the LaunchAgent and loads it.
    /// Rolls back the program, property list, and previous job if any step fails.
    public static func install(arguments: [String]) throws {
        try install(arguments: arguments, environment: .live)
    }

    /// Installs again for a change of the listeners. The daemon keeps the variables of its first installation, because the user did not ask for another folder with models.
    static func reinstall(arguments: [String], environment: Environment = .live) throws {
        let saved = (try? Data(contentsOf: environment.propertyListFile)).flatMap {
            try? PropertyListSerialization.propertyList(from: $0, format: nil) as? [String: Any]
        }
        var environment = environment
        environment.variables = saved?["EnvironmentVariables"] as? [String: String] ?? [:]
        try install(arguments: arguments, environment: environment)
    }

    /// Testable implementation of `install` using an explicit `Environment`.
    static func install(arguments: [String], environment: Environment) throws {
        let variables = HuggingFaceCache.variables(in: environment.variables)
        let configuration = try Configuration.load(arguments: arguments, environment: variables)
        _ = try ModelCatalog(configuration)
        let fileManager = FileManager.default

        // launchd does not create the parent directory of a socket.
        for directory in [(configuration.socket as NSString).deletingLastPathComponent, configuration.cacheDirectory] {
            try fileManager.createDirectory(
                atPath: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        }

        // MLX loads its Metal shaders from a bundle next to the program, so the bundles move with it.
        guard let source = environment.sourceExecutable else {
            throw ConfigurationError(message: "cannot find the path of the running program")
        }
        let sourceDirectory = source.deletingLastPathComponent()
        let parentDirectory = environment.programDirectory.deletingLastPathComponent()
        try fileManager.createDirectory(at: parentDirectory, withIntermediateDirectories: true)

        // Stage the new program and bundles BEFORE stopping the job or deleting the installed copy,
        // so installing from the installed copy itself works and a copy error leaves everything intact.
        let stagingDirectory = parentDirectory.appending(path: ".bin-staging-\(UUID().uuidString)")
        let backupDirectory = parentDirectory.appending(path: ".bin-backup-\(UUID().uuidString)")
        defer { try? fileManager.removeItem(at: stagingDirectory) }

        try fileManager.createDirectory(at: stagingDirectory, withIntermediateDirectories: true)
        let stagedCLI = stagingDirectory.appending(path: "oiu")
        try fileManager.copyItem(at: source, to: stagedCLI)
        let sourceDaemon = sourceDirectory.appending(path: "oiud")
        let hasDaemonBinary = fileManager.isExecutableFile(atPath: sourceDaemon.path)
        if hasDaemonBinary {
            try fileManager.copyItem(at: sourceDaemon, to: stagingDirectory.appending(path: "oiud"))
        }
        for name in try fileManager.contentsOfDirectory(atPath: sourceDirectory.path) where name.hasSuffix(".bundle") {
            try fileManager.copyItem(
                at: sourceDirectory.appending(path: name), to: stagingDirectory.appending(path: name))
        }

        try fileManager.createDirectory(
            at: environment.propertyListFile.deletingLastPathComponent(), withIntermediateDirectories: true)

        let program = environment.programDirectory.appending(path: hasDaemonBinary ? "oiud" : "oiu")
        let contents = try propertyList(
            configuration: configuration, program: program.path, arguments: arguments, variables: variables,
            runTailscale: environment.runTailscale)
        let newPropertyListData = try PropertyListSerialization.data(
            fromPropertyList: contents, format: .xml, options: 0)

        let previousPropertyListData = try? Data(contentsOf: environment.propertyListFile)
        let existingDetails = try? environment.runLaunchctl(["print", "\(environment.domain)/\(label)"])
        let wasLoaded = existingDetails != nil
        var swappedProgram = false
        var hadBackup = false
        var wrotePropertyList = false

        // Unload a running daemon with the unload timeout before bootout so an active answer
        // finishes or cuts short cleanly and writes its caches even if the old plist had a
        // shorter ExitTimeOut.
        if let existingDetails, existingDetails.contains("state = running"),
            let pid = Commands.processIdentifier(existingDetails)
        {
            try? Commands.stopRunningService(
                pid: pid, domain: environment.domain, label: label,
                timeoutSeconds: environment.unloadTimeoutSeconds,
                cutShortGraceSeconds: environment.cutShortGraceSeconds,
                runLaunchctl: environment.runLaunchctl, isProcessAlive: environment.isProcessAlive,
                sleepMilliseconds: environment.sleepMilliseconds)
        }
        // A loaded job holds the sockets, and its daemon may run the old program.
        bootOut(environment: environment)

        do {
            if fileManager.fileExists(atPath: environment.programDirectory.path) {
                try fileManager.moveItem(at: environment.programDirectory, to: backupDirectory)
                hadBackup = true
            }
            try fileManager.moveItem(at: stagingDirectory, to: environment.programDirectory)
            swappedProgram = true

            try newPropertyListData.write(to: environment.propertyListFile, options: .atomic)
            wrotePropertyList = true

            // A socket file left by a daemon started by hand would keep launchd from creating its own.
            try SocketFile.removeStaleSocket(at: configuration.socket)
            _ = try environment.runLaunchctl(["bootstrap", environment.domain, environment.propertyListFile.path])
            // launchctl returns before launchd has created the socket file. Verify the socket appears
            // with the expected type and 0600 mode before discarding the backup.
            guard environment.waitForSocket(configuration.socket) else {
                bootOut(environment: environment)
                throw ConfigurationError(
                    message:
                        "launchd did not create the Unix socket at \(configuration.socket) with mode 0600"
                )
            }
        } catch {
            // Roll back program folder, property list, and previous launchd job on failure,
            // surfacing any rollback failure instead of hiding it.
            var rollbackErrors: [String] = []
            if swappedProgram {
                do {
                    try fileManager.removeItem(at: environment.programDirectory)
                } catch {
                    rollbackErrors.append("remove staged program: \(error.localizedDescription)")
                }
            }
            if hadBackup {
                do {
                    try fileManager.moveItem(at: backupDirectory, to: environment.programDirectory)
                } catch {
                    rollbackErrors.append("restore previous program: \(error.localizedDescription)")
                }
            }
            if wrotePropertyList {
                do {
                    if let previousPropertyListData {
                        try previousPropertyListData.write(to: environment.propertyListFile, options: .atomic)
                    } else {
                        try fileManager.removeItem(at: environment.propertyListFile)
                    }
                } catch {
                    rollbackErrors.append("restore LaunchAgent plist: \(error.localizedDescription)")
                }
            }
            if wasLoaded, previousPropertyListData != nil {
                do {
                    _ = try environment.runLaunchctl([
                        "bootstrap", environment.domain, environment.propertyListFile.path,
                    ])
                } catch {
                    rollbackErrors.append("reload previous LaunchAgent: \(error)")
                }
            }
            if !rollbackErrors.isEmpty {
                throw ConfigurationError(
                    message: "\(error); rollback also failed (\(rollbackErrors.joined(separator: "; ")))")
            }
            throw error
        }

        if hadBackup {
            try? fileManager.removeItem(at: backupDirectory)
        }
        // Remove the legacy log file now that launchd logs go to the macOS unified log (local.oiu).
        try? fileManager.removeItem(at: environment.logFile)
        if let endpointFile = environment.endpointFile {
            try? EndpointDiscovery.write(
                for: configuration, to: endpointFile, runTailscale: environment.runTailscale)
        }
        var endpoints = [configuration.socket]
        if let tls = configuration.tls {
            endpoints.append("https \(tls.address):\(tls.port)")
        }
        if let http = configuration.http {
            endpoints.append("http \(http.address):\(http.port)")
        }
        print(
            """
            installed \(label): launchd listens on \(endpoints.joined(separator: ", "))
            program: \(program.path)
            logs: unified log (subsystem \(label); run oiu logs)
            """)
    }

    /// Unloads the LaunchAgent and removes it and the installed program. The cache directory stays.
    public static func uninstall() throws {
        try uninstall(environment: .live)
    }

    /// Testable implementation of `uninstall` using an explicit `Environment`.
    static func uninstall(environment: Environment) throws {
        let fileManager = FileManager.default
        let socket =
            (try? PropertyListSerialization.propertyList(
                from: Data(contentsOf: environment.propertyListFile), format: nil))
            .flatMap { ($0 as? [String: Any])?["Sockets"] as? [String: Any] }
            .flatMap { ($0[LaunchdSocketNames.unixName] as? [String: Any])?["SockPathName"] as? String }
        bootOut(environment: environment)
        if let socket { try? SocketFile.removeStaleSocket(at: socket) }
        try? fileManager.removeItem(at: environment.propertyListFile)
        try? fileManager.removeItem(at: environment.programDirectory)
        if let endpointFile = environment.endpointFile {
            EndpointDiscovery.remove(at: endpointFile)
        }
        print("removed \(label)")
    }

    /// Unloads the LaunchAgent and waits until launchd has removed it.
    ///
    /// `bootout` returns while a running daemon still finishes its request and writes its
    /// prompt caches. Until launchd has removed the job, loading it again fails, so this waits,
    /// at most a little longer than the 120 s ExitTimeOut launchd gives the daemon before it kills it.
    static func bootOut(environment: Environment = .live) {
        guard (try? environment.runLaunchctl(["bootout", "\(environment.domain)/\(label)"])) != nil else { return }
        for _ in 0..<1300 {
            guard (try? environment.runLaunchctl(["print", "\(environment.domain)/\(label)"])) != nil else { return }
            environment.sleepMilliseconds(100)
        }
    }

    /// Runs launchctl and throws with its output when it fails.
    @discardableResult
    static func launchctl(_ arguments: String...) throws -> String {
        try runSystemLaunchctl(arguments)
    }

    /// Executes /bin/launchctl with `arguments` and throws ConfigurationError on non-zero exit.
    @discardableResult
    static func runSystemLaunchctl(_ arguments: [String]) throws -> String {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        process.arguments = arguments
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        try process.run()
        let output = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw ConfigurationError(
                message:
                    "launchctl \(arguments.joined(separator: " ")) failed: \(output.trimmingCharacters(in: .whitespacesAndNewlines))"
            )
        }
        return output
    }
}
