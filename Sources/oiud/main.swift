import Foundation
import OIUCommands
import OIUConfig
import OIUEngine
import OIUServer
import os

let arguments = Array(CommandLine.arguments.dropFirst())
do {
    switch arguments.first {
    case "serve" where arguments.dropFirst() != ["--help"]:
        try await serve(arguments: Array(arguments.dropFirst()))
    case "calibrate" where arguments.dropFirst() != ["--help"]:
        try await runCalibrate(arguments: Array(arguments.dropFirst()))
    case "--version", "help", "--help", nil:
        exit(try Commands.run(arguments))
    default:
        throw ConfigurationError(
            message: "oiud only runs \"serve\" and \"calibrate\". Use \"oiu\" for management commands.")
    }
} catch {
    FileHandle.standardError.write(Data("oiud: \(error)\n".utf8))
    exit(1)
}

/// Runs `oiu calibrate` with LaunchAgent and service-PID hooks supplied from `OIUCommands`.
func runCalibrate(arguments: [String]) async throws {
    let installed = (try? Data(contentsOf: LaunchAgent.propertyListFile)).flatMap {
        try? PropertyListSerialization.propertyList(from: $0, format: nil) as? [String: Any]
    }
    try await Calibration.run(
        arguments: arguments,
        installedPropertyList: installed,
        isLaunchAgentInstalled: { FileManager.default.fileExists(atPath: LaunchAgent.propertyListFile.path) },
        servicePID: { Commands.servicePID() })
}

/// Runs the daemon until a signal, or until the idle exit when launchd started it.
func serve(arguments: [String]) async throws {
    Server.raiseFileDescriptorLimit()
    let configuration = try Configuration.load(arguments: arguments)
    let sockets = try LaunchdSockets.activate()
    // Under launchd, write only to the macOS unified log (local.oiu). When started by hand,
    // also mirror operational lines to standard error so the terminal stays readable.
    LogConfiguration.setMirrorToStandardError(sockets == nil)
    // Keep the cache directory lock alive for the entire lifetime of `serve`.
    let cacheLock = try CacheLock(directory: configuration.cacheDirectory)
    defer { withExtendedLifetime(cacheLock) {} }
    if sockets == nil, Server.socketAnswers(configuration.socket) {
        throw ConfigurationError(
            message:
                "something already listens on \(configuration.socket), such as the LaunchAgent. Choose another --socket, or run oiu uninstall first"
        )
    }
    let server = try Server(configuration: configuration, sockets: sockets, reloadArguments: arguments)
    let stopRequested = OSAllocatedUnfairLock(initialState: false)
    var signalSources: [DispatchSourceSignal] = []
    defer {
        for source in signalSources { source.cancel() }
    }
    for signalNumber in [SIGINT, SIGTERM] {
        signal(signalNumber, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: signalNumber, queue: .main)
        source.setEventHandler {
            // The first SIGINT or SIGTERM stops the daemon cleanly so the running answer finishes,
            // prompt caches are written to the SSD, and an owned Unix socket is removed safely.
            let isFirstSignal = stopRequested.withLock { alreadyRequested -> Bool in
                guard !alreadyRequested else { return false }
                alreadyRequested = true
                return true
            }
            if isFirstSignal {
                server.stop()
                return
            }
            // A second signal exits at once with 128 + signal (130 for SIGINT, 143 for SIGTERM),
            // removing only the Unix socket this daemon created.
            server.removeOwnedSocket()
            // `exit` would first destroy MLX's and Metal's global objects, while the generation thread still uses them. That crashes with a segmentation fault instead of this status.
            _exit(Commands.forcedExitCode(for: signalNumber))
        }
        source.resume()
        signalSources.append(source)
    }
    signal(SIGUSR1, SIG_IGN)
    let cutShortSource = DispatchSource.makeSignalSource(signal: SIGUSR1, queue: .main)
    cutShortSource.setEventHandler {
        // SIGUSR1 asks the daemon to stop the running request after its current prefill chunk or
        // generated token and write its newest prompt caches to the SSD before exiting cleanly.
        server.stop(stopRunning: true)
    }
    cutShortSource.resume()
    signalSources.append(cutShortSource)
    signal(SIGHUP, SIG_IGN)
    let reloadSource = DispatchSource.makeSignalSource(signal: SIGHUP, queue: .main)
    reloadSource.setEventHandler {
        // SIGHUP reloads settings, API keys, TLS certificates, and the model list without dropping active requests.
        Task { await server.reload() }
    }
    reloadSource.resume()
    signalSources.append(reloadSource)
    try await server.run()
}
