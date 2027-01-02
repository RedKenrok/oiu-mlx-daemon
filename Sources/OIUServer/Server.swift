import CryptoKit
import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOHTTP1
import NIOPosix
import NIOSSL
import OIUConfig
import OIUEngine
import OIUNetwork
import OIUPrompt
import OIUProtocol

typealias HTTPChannel = NIOAsyncChannel<HTTPServerRequestPart, HTTPServerResponsePart>

/// The HTTP layer: the OpenAI Chat Completions API on a Unix socket, and
/// optionally over HTTPS on a TCP port with an API key.
public final class Server: Sendable {
    /// Mutable settings swapped atomically on `SIGHUP` (`oiu reload`) or directory catalog rescan
    /// without dropping active requests or unloading the active engine.
    struct LiveSettings {
        var configuration: Configuration
        var catalog: ModelCatalog
        /// The state of the models directory for which the last scan gave an error, such as an ambiguous name. The daemon then keeps its catalog, and does not scan again until something changes.
        var unusableDirectoryState: ModelsDirectoryState?
        /// How often `oiu reload` replaced the settings. A scan that started before a reload must not undo it.
        var reloads = 0
        var tlsAPIKeys: [APIKeyEntry]?
        var httpAPIKeys: [APIKeyEntry]?
        var tlsContext: NIOSSLContext?
    }

    /// Bounded per-IP sliding-window rate limiter for failed authentication attempts on network listeners.
    final class AuthRateLimiter: Sendable {
        private struct PeerState {
            var failures: [ContinuousClock.Instant] = []
            var lastLogged: ContinuousClock.Instant?
            var lastSeen: ContinuousClock.Instant
        }

        private let maxFailures: Int
        private let window: Duration
        private let logInterval: Duration
        private let maxTrackedPeers: Int
        private let state = NIOLockedValueBox<[String: PeerState]>([:])

        /// Creates a rate limiter allowing `maxFailures` failed auth attempts per IP within `window`.
        init(
            maxFailures: Int = 10,
            window: Duration = .seconds(60),
            logInterval: Duration = .seconds(10),
            maxTrackedPeers: Int = 1024
        ) {
            self.maxFailures = maxFailures
            self.window = window
            self.logInterval = logInterval
            self.maxTrackedPeers = maxTrackedPeers
        }

        /// Returns a `Retry-After` delay in seconds when `peerIP` is currently throttled, or nil otherwise.
        func retryAfterSeconds(for peerIP: String, now: ContinuousClock.Instant = .now) -> Int? {
            state.withLockedValue { peers in
                guard var entry = peers[peerIP] else { return nil }
                entry.failures.removeAll { $0.duration(to: now) >= window }
                if entry.failures.isEmpty {
                    peers.removeValue(forKey: peerIP)
                    return nil
                }
                peers[peerIP] = entry
                guard entry.failures.count >= maxFailures, let oldest = entry.failures.first else {
                    return nil
                }
                let remaining = window - oldest.duration(to: now)
                return max(1, Int(ceil(remaining.secondsDouble)))
            }
        }

        /// Records one failed authentication attempt for `peerIP`, returning whether to log it and any active backoff.
        func recordFailure(
            for peerIP: String, now: ContinuousClock.Instant = .now
        ) -> (shouldLog: Bool, retryAfter: Int?) {
            state.withLockedValue { peers in
                if peers[peerIP] == nil, peers.count >= maxTrackedPeers,
                    let oldestKey = peers.min(by: { $0.value.lastSeen < $1.value.lastSeen })?.key
                {
                    peers.removeValue(forKey: oldestKey)
                }
                var entry = peers[peerIP] ?? PeerState(failures: [], lastLogged: nil, lastSeen: now)
                entry.failures.removeAll { $0.duration(to: now) >= window }
                entry.failures.append(now)
                entry.lastSeen = now
                let shouldLog = entry.lastLogged.map { $0.duration(to: now) >= logInterval } ?? true
                if shouldLog {
                    entry.lastLogged = now
                }
                peers[peerIP] = entry
                if entry.failures.count >= maxFailures, let oldest = entry.failures.first {
                    let remaining = window - oldest.duration(to: now)
                    return (shouldLog, max(1, Int(ceil(remaining.secondsDouble))))
                }
                return (shouldLog, nil)
            }
        }

        /// Clears failure history for `peerIP` after a valid authenticated request.
        func recordSuccess(for peerIP: String) {
            state.withLockedValue { peers in
                peers.removeValue(forKey: peerIP)
            }
        }
    }

    let liveSettings: NIOLockedValueBox<LiveSettings>
    /// CLI flags passed when `serve` started, reused when `SIGHUP` re-reads the settings file.
    let reloadArguments: [String]
    /// Default config directory used when `reloadArguments` does not include `--config`.
    let reloadDirectory: URL
    let host: ModelHost
    let scheduler: Scheduler
    let preparationLimiter: PreparationLimiter
    let preparationQueue = DispatchQueue(
        label: "oiu.prompt-preparation", qos: .userInitiated, attributes: .concurrent)

    /// Active configuration snapshot (updated atomically on `oiu reload`).
    var configuration: Configuration { liveSettings.withLockedValue { $0.configuration } }
    /// Active model catalog snapshot (updated atomically on `oiu reload`).
    var catalog: ModelCatalog { liveSettings.withLockedValue { $0.catalog } }
    /// Active HTTPS API keys (updated atomically on `oiu reload`).
    var tlsAPIKeys: [APIKeyEntry]? { liveSettings.withLockedValue { $0.tlsAPIKeys } }
    /// Active plain HTTP API keys (updated atomically on `oiu reload`).
    var httpAPIKeys: [APIKeyEntry]? { liveSettings.withLockedValue { $0.httpAPIKeys } }
    /// Per-IP failed-authentication rate limiter for HTTPS and plain HTTP listeners.
    let authRateLimiter: AuthRateLimiter
    /// Active TLS context served to newly accepted HTTPS connections.
    var currentTLSContext: NIOSSLContext? { liveSettings.withLockedValue { $0.tlsContext } }
    /// The sockets launchd handed over, or nil when the daemon creates its own.
    let sockets: LaunchdSockets?
    let idleMonitor = IdleMonitor()
    /// Lowers process priority (`PRIO_DARWIN_BG`) while no request is being worked on.
    let priorityController: ProcessPriorityController
    /// Optional test override for `unload_after`, allowing sub-second model unload tests.
    let modelIdleDurationOverride: Duration?
    /// Set when the daemon exits under critical memory pressure. Requests that have not
    /// started generating then get 503, and the exit writes only the latest prompt cache.
    let stoppingForPressure = NIOLockedValueBox(false)
    /// Set when the daemon was asked to stop. The running request finishes, and requests that
    /// have not started get 503.
    let stoppingOnRequest = NIOLockedValueBox(false)
    /// Request to stop the daemon cleanly, optionally cutting the running request short and capping cache writes.
    struct StopRequest: Sendable, Equatable {
        let stopRunning: Bool
        let deadline: ContinuousClock.Instant?
    }

    /// Default time allowed for cache writes during an idle exit or requested stop.
    static let defaultStopWriteBudget: Duration = .seconds(15)
    /// Default time allowed for cache writes during a critical memory pressure exit.
    static let defaultPressureWriteBudget: Duration = .seconds(5)

    /// What the daemon does, for `oiu status`.
    let state: DaemonState
    private let stops: AsyncStream<StopRequest>
    private let stopSignal: AsyncStream<StopRequest>.Continuation
    /// Request body limit on HTTPS and plain HTTP network listeners (32 MiB).
    static let bodyLimit = 32 * 1024 * 1024
    /// Request body limit on the local Unix socket (256 MiB) for long multi-image conversations.
    static let unixBodyLimit = 256 * 1024 * 1024
    /// Default shared byte budget for in-flight request bodies across all connections before preparation finishes.
    static let defaultBodyBudgetBytes = unixBodyLimit

    /// Returns the maximum request body size and human-readable label for `listenerKind`.
    static func bodyLimit(for listenerKind: ListenerKind) -> (bytes: Int, label: String) {
        switch listenerKind {
        case .unix:
            return (unixBodyLimit, "256 MiB")
        case .https, .plainHTTP:
            return (bodyLimit, "32 MiB")
        }
    }
    /// Identity (device and inode) of the Unix socket this daemon created, or nil under launchd.
    let ownedSocketIdentity = NIOLockedValueBox<SocketFile.Identity?>(nil)
    /// Maximum number of concurrently open client connections accepted before new ones are closed at accept time.
    let maxConnections: Int
    /// Currently open client connections tracked against `maxConnections`.
    let openConnections = NIOLockedValueBox(0)
    /// Number of currently open client connections, exposed for tests.
    var openConnectionCount: Int { openConnections.withLockedValue { $0 } }
    /// Total connections closed before TLS handshake because the peer IP did not match the listener mode.
    private let refusedPeers = NIOLockedValueBox(0)
    /// Total peer connections refused by source-address filtering, exposed for tests.
    var refusedPeerCount: Int { refusedPeers.withLockedValue { $0 } }
    /// Interval between streaming keep-alive comments or pings while waiting or reading a prompt.
    let keepAliveInterval: Duration
    /// Poll cadence for checking whether `keepAliveInterval` has elapsed.
    let keepAlivePollInterval: Duration
    /// Monotonic counter appended to recorded request filenames so concurrent requests never overwrite each other.
    let recordSequence = NIOLockedValueBox<UInt64>(0)
    /// Maximum total bytes kept in `<cache_directory>/requests` when `record_requests` is enabled.
    let recordedRequestsMaxBytes: Int
    /// Maximum age kept in `<cache_directory>/requests` when `record_requests` is enabled.
    let recordedRequestsMaxAgeSeconds: TimeInterval
    /// Shared byte budget capping total in-flight request body memory before requests finish preparation.
    let bodyBudget: BodyByteBudget
    /// Maximum time a client may pause between request parts before the connection closes.
    let readTimeout: Duration
    /// Total monotonic deadline from accept to receiving the HTTP request head.
    let headReadDeadline: Duration
    /// Total monotonic deadline from accept to finishing reading the HTTP request body.
    let bodyReadDeadline: Duration
    /// Maximum time a response write may stall without progress before the connection closes.
    let writeTimeout: Duration
    /// Time allowed for disk cache writes during an idle exit or requested stop.
    let stopWriteBudget: Duration
    /// Time allowed for disk cache writes during a critical memory pressure exit.
    let pressureWriteBudget: Duration
    /// Discovery file written on startup (`~/Library/Application Support/oiu/endpoint.json`), or nil in tests.
    let endpointFile: URL?

    /// Build the model list without loading every checkpoint.
    public convenience init(
        configuration: Configuration, sockets: LaunchdSockets?, readTimeout: Duration = .seconds(30),
        writeTimeout: Duration = .seconds(60),
        reloadArguments: [String] = [],
        reloadDirectory: URL = URL(fileURLWithPath: Configuration.expand("~/.config/oiu"))
    ) throws {
        try self.init(
            configuration: configuration, sockets: sockets, readTimeout: readTimeout, writeTimeout: writeTimeout,
            priorityController: ProcessPriorityController(),
            endpointFile: EndpointDiscovery.defaultFile,
            reloadArguments: reloadArguments,
            reloadDirectory: reloadDirectory,
            host: ModelHost())
    }

    /// A server whose models come from `host`. Tests pass a host whose engine loader makes a fake engine.
    init(
        configuration: Configuration, sockets: LaunchdSockets?, readTimeout: Duration,
        headReadDeadline: Duration = .seconds(60),
        bodyReadDeadline: Duration = .seconds(300),
        writeTimeout: Duration = ResponseWriter.defaultWriteTimeout,
        maxConnections: Int? = nil,
        bodyBudgetBytes: Int = Server.defaultBodyBudgetBytes,
        stopWriteBudget: Duration = Server.defaultStopWriteBudget,
        pressureWriteBudget: Duration = Server.defaultPressureWriteBudget,
        keepAliveInterval: Duration = .seconds(15),
        keepAlivePollInterval: Duration = .seconds(5),
        modelIdleDurationOverride: Duration? = nil,
        priorityController: ProcessPriorityController = ProcessPriorityController(applyPriority: { _ in }),
        endpointFile: URL? = nil,
        counterWriteInterval: Duration = .seconds(1),
        reloadArguments: [String] = [],
        reloadDirectory: URL = URL(fileURLWithPath: Configuration.expand("~/.config/oiu")),
        recordedRequestsMaxBytes: Int = RecordedRequestsStore.defaultMaxBytes,
        recordedRequestsMaxAgeSeconds: TimeInterval = RecordedRequestsStore.defaultMaxAgeSeconds,
        host: ModelHost
    ) throws {
        self.host = host
        let initialCatalog = try ModelCatalog(configuration)
        let initialTLSKeys = try configuration.tls.map { try Server.readAPIKeys(at: $0.apiKeyFile) }
        let initialHTTPKeys = try configuration.http.map { try Server.readAPIKeys(at: $0.apiKeyFile) }
        self.liveSettings = NIOLockedValueBox(
            LiveSettings(
                configuration: configuration, catalog: initialCatalog,
                tlsAPIKeys: initialTLSKeys, httpAPIKeys: initialHTTPKeys, tlsContext: nil))
        self.authRateLimiter = AuthRateLimiter()
        self.reloadArguments = reloadArguments
        self.reloadDirectory = reloadDirectory
        self.recordedRequestsMaxBytes = recordedRequestsMaxBytes
        self.recordedRequestsMaxAgeSeconds = recordedRequestsMaxAgeSeconds
        self.sockets = sockets
        self.keepAliveInterval = keepAliveInterval
        self.keepAlivePollInterval = keepAlivePollInterval
        self.priorityController = priorityController
        self.modelIdleDurationOverride = modelIdleDurationOverride
        self.endpointFile = endpointFile
        scheduler = Scheduler(capacity: configuration.queueSize)
        preparationLimiter = PreparationLimiter(limit: max(2, min(4, configuration.queueSize + 1)))
        self.maxConnections = max(1, maxConnections ?? max(64, 2 * configuration.queueSize))
        self.bodyBudget = BodyByteBudget(limit: max(1, bodyBudgetBytes))
        self.readTimeout = readTimeout
        self.headReadDeadline = headReadDeadline
        self.bodyReadDeadline = bodyReadDeadline
        self.writeTimeout = writeTimeout
        self.stopWriteBudget = stopWriteBudget
        self.pressureWriteBudget = pressureWriteBudget
        state = DaemonState(cacheDirectory: configuration.cacheDirectory, counterWriteInterval: counterWriteInterval)
        (stops, stopSignal) = AsyncStream<StopRequest>.makeStream(bufferingPolicy: .bufferingNewest(1))
    }

    /// Raises the process's soft open-file limit (`RLIMIT_NOFILE`) up to `target` (capped by the
    /// hard limit) so a daemon started by hand has room for multi-shard checkpoints, listeners,
    /// connections, and disk cache files.
    @discardableResult
    public static func raiseFileDescriptorLimit(to target: rlim_t = 4096) -> rlim_t {
        var limit = rlimit()
        guard getrlimit(RLIMIT_NOFILE, &limit) == 0 else { return 0 }
        let desired = min(target, limit.rlim_max)
        if limit.rlim_cur < desired {
            limit.rlim_cur = desired
            _ = setrlimit(RLIMIT_NOFILE, &limit)
        }
        return limit.rlim_cur
    }

    /// Reads and parses all API keys (`KEY` or `LABEL:KEY` lines) from `path`.
    public static func readAPIKeys(at path: String) throws -> [APIKeyEntry] {
        try APIKeyStore.read(at: path)
    }

    /// Reads the first API key secret from `path` (kept for compatibility with single-key callers).
    public static func readAPIKey(at path: String) throws -> String {
        let entries = try APIKeyStore.read(at: path)
        return entries[0].secret
    }

    /// Identifies the transport and access-control rules of an active listener.
    enum ListenerKind: Sendable, Equatable {
        case unix
        case https
        case plainHTTP(loopbackOnly: Bool)
    }

    /// Stops the daemon. When `stopRunning` is false, the running request finishes first and
    /// waiting requests get 503. When `stopRunning` is true, the running request stops at its
    /// next prefill chunk or generated token. Prompt caches are written newest first until
    /// `deadline` (or the default write budget when `deadline` is nil).
    public func stop(by deadline: ContinuousClock.Instant? = nil, stopRunning: Bool = false) {
        stopSignal.yield(StopRequest(stopRunning: stopRunning, deadline: deadline))
        if stopRunning {
            // Cut short any running request even if a graceful stop already closed the listeners.
            stoppingOnRequest.withLockedValue { $0 = true }
            state.update { $0.stopping = true }
            Task { await self.host.requestStop(reason: .shuttingDown) }
        }
    }

    /// Checks cheap checkpoint facts (required files exist and `config.json` parses) before binding
    /// sockets so broken single-model or directory setups still fail immediately without loading weights.
    private func validateCheckpointsAtStartup() throws {
        for model in catalog.models {
            let folder = URL(fileURLWithPath: model.model)
            guard ModelCatalog.isCheckpoint(folder) else {
                throw ConfigurationError(message: "incomplete checkpoint: \(model.model)")
            }
            let configData = try Data(contentsOf: folder.appendingPathComponent("config.json"))
            _ = try JSONSerialization.jsonObject(with: configData)
        }
    }

    /// Starts listeners and memory monitoring without loading model weights unless `preload = true`.
    /// Both single-model and directory modes share the same lazy-loading path.
    public func run() async throws {
        log(BuildInfo.startupBanner)
        try validateCheckpointsAtStartup()
        let initialTLSContext = try configuration.tls.map { try Server.makeTLSContext($0) }
        liveSettings.withLockedValue { $0.tlsContext = initialTLSContext }
        let tlsProvider: @Sendable () -> NIOSSLContext? = { [weak self] in
            self?.currentTLSContext
        }
        state.publish()
        defer {
            priorityController.disableAndRestore()
            state.remove()
            removeOwnedSocket()
        }
        let description = catalog.models.map { "\($0.resolvedModelID), context window \($0.contextWindow)" }.joined(
            separator: "; ")
        let group = MultiThreadedEventLoopGroup.singleton
        var listeners: [(listener: NIOAsyncChannel<HTTPChannel, Never>, kind: ListenerKind)] = []

        if let sockets {
            for descriptor in sockets.unix {
                let listener = try await Server.makeBootstrap(group: group).bind(descriptor) { channel in
                    Server.makeHTTPChannel(channel, tlsProvider: nil)
                }
                listeners.append((listener, .unix))
            }
            if let tls = configuration.tls, initialTLSContext != nil {
                guard !sockets.https.isEmpty else {
                    throw ConfigurationError(
                        message: "the LaunchAgent declares no TCP socket, run oiu install again after changing tls")
                }
                let tlsPeerMode = NetworkAddressResolver.peerAccessMode(for: tls.address)
                for descriptor in sockets.https {
                    let listener = try await Server.makeBootstrap(group: group).bind(descriptor) { channel in
                        Server.makeHTTPChannel(
                            channel, tlsProvider: tlsProvider, peerMode: tlsPeerMode,
                            onPeerRefused: { self.recordRefusedPeer() })
                    }
                    listeners.append((listener, .https))
                }
                log("took over HTTPS listener from launchd on \(tls.address):\(tls.port) (TLS)")
            }
            if let http = configuration.http {
                guard !sockets.http.isEmpty else {
                    throw ConfigurationError(
                        message:
                            "the LaunchAgent declares no HTTP socket, run oiu install again after changing http")
                }
                let httpPeerMode = NetworkAddressResolver.peerAccessMode(for: http.address)
                for descriptor in sockets.http {
                    let listener = try await Server.makeBootstrap(group: group).bind(descriptor) { channel in
                        Server.makeHTTPChannel(
                            channel, tlsProvider: nil, peerMode: httpPeerMode,
                            onPeerRefused: { self.recordRefusedPeer() })
                    }
                    listeners.append((listener, .plainHTTP(loopbackOnly: http.isLoopbackOnly)))
                }
                log("took over plain HTTP listener from launchd on \(http.address):\(http.port) (plain HTTP, no TLS)")
            }
            log("took over the sockets from launchd as \(description) (unix socket \(configuration.socket), no TLS)")
        } else {
            let socket = configuration.socket
            // The socket file is the access control on this Mac: only its owner may connect.
            try FileManager.default.createDirectory(
                atPath: (socket as NSString).deletingLastPathComponent, withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
            try SocketFile.removeStaleSocket(at: socket)
            let unixListener = try await Server.makeBootstrap(group: group)
                .serverChannelOption(.backlog, value: 256)
                .bind(unixDomainSocketPath: socket, cleanupExistingSocketFile: false) { channel in
                    Server.makeHTTPChannel(channel, tlsProvider: nil)
                }
            chmod(socket, 0o600)
            ownedSocketIdentity.withLockedValue { $0 = SocketFile.identity(of: socket) }
            listeners.append((unixListener, .unix))
            log("listening on \(socket) (unix socket, no TLS) as \(description)")

            if let tls = configuration.tls, initialTLSContext != nil {
                let addresses = try NetworkAddressResolver.resolve(tls.address)
                let tlsPeerMode = NetworkAddressResolver.peerAccessMode(for: tls.address)
                for address in addresses {
                    let tcpListener = try await Server.bindTCP(
                        group: group, address: address, port: tls.port, tlsProvider: tlsProvider,
                        peerMode: tlsPeerMode, onPeerRefused: { self.recordRefusedPeer() })
                    listeners.append((tcpListener, .https))
                    log("listening on https://\(NetworkAddressResolver.formattedHost(address)):\(tls.port) (TLS)")
                }
            }
            if let http = configuration.http {
                let addresses = try NetworkAddressResolver.resolve(http.address)
                let httpPeerMode = NetworkAddressResolver.peerAccessMode(for: http.address)
                for address in addresses {
                    let tcpListener = try await Server.bindTCP(
                        group: group, address: address, port: http.port, tlsProvider: nil,
                        peerMode: httpPeerMode, onPeerRefused: { self.recordRefusedPeer() })
                    listeners.append((tcpListener, .plainHTTP(loopbackOnly: http.isLoopbackOnly)))
                    log(
                        "listening on http://\(NetworkAddressResolver.formattedHost(address)):\(http.port) (plain HTTP, no TLS)"
                    )
                }
            }
        }

        if let endpointFile {
            try? EndpointDiscovery.write(for: configuration, to: endpointFile)
        }
        for warning in catalog.warnings + catalog.memoryCacheWarnings() { log(warning, category: .config) }
        // The stream keeps every event. Keeping only the newest could let a warning replace a
        // critical event that the watcher has not read yet.
        let (pressureEvents, pressureContinuation) = AsyncStream<MemoryPressureLevel>.makeStream()
        let monitor = MemoryPressureMonitor { pressureContinuation.yield($0) }
        let state = self.state
        await host.observeExpertMemory { experts in state.update { $0.expertMemory = experts } }
        await host.observeDiskIO { stats in state.recordCounters { $0.recordDiskIO(stats) } }
        if let preloaded = catalog.models.first(where: \.preload) {
            let loadStarted: ContinuousClock.Instant = .now
            state.update {
                $0.modelState = .loading
                $0.lastLoadError = nil
            }
            do {
                _ = try await host.loadHosted(for: preloaded)
                let elapsed = loadStarted.duration(to: .now).secondsDouble
                state.recordCounters { counters in
                    counters.modelLoads += 1
                    counters.modelLoadSeconds += elapsed
                }
                state.update {
                    $0.model = preloaded.resolvedModelID
                    $0.modelState = .loaded
                    $0.lastLoadError = nil
                }
            } catch {
                let loadError = ModelHost.safeLoadErrorMessage(error)
                state.update {
                    $0.model = nil
                    $0.modelState = .configured
                    $0.lastLoadError = loadError
                }
                throw error
            }
        }
        idleMonitor.restart()
        priorityController.enable()
        let activeListeners = listeners
        let listenerChannels = activeListeners.map(\.listener.channel)
        let exitChoice = NIOLockedValueBox<ExitReason?>(nil)
        try await withThrowingDiscardingTaskGroup { tasks in
            for (listener, kind) in activeListeners {
                tasks.addTask { try await self.accept(listener, kind: kind) }
            }
            // Only launchd can start the daemon again, so a daemon started by hand never exits on its own.
            let exitAfter = sockets != nil ? configuration.exitAfter : nil
            tasks.addTask {
                guard let reason = await self.watch(pressureEvents, exitAfter: exitAfter) else { return }
                exitChoice.withLockedValue { $0 = reason }
                await self.beginStop(reason, exitAfter: exitAfter, listeners: listenerChannels)
            }
        }
        withExtendedLifetime(monitor) {}
        // Every connection has its answer now. launchd holds new connections until
        // this process ends, so the write delays them but loses none.
        await finishStop(exitChoice.withLockedValue { $0 })
    }

    /// Why a daemon stops accepting connections and how it should drain and write caches.
    enum ExitReason: Equatable {
        case idle
        case memoryPressure
        case stopRequested(stopRunning: Bool, deadline: ContinuousClock.Instant?)
    }

    /// Closes admission, stops the running request when asked, stops cold background writes,
    /// and closes every listener so no new connections are accepted.
    private func beginStop(_ reason: ExitReason, exitAfter: TimeSpan?, listeners: [any Channel]) async {
        switch reason {
        case .idle:
            log("no generation for \(exitAfter ?? .zero), exiting")
            stoppingOnRequest.withLockedValue { $0 = true }
            state.update { $0.stopping = true }
            await host.stopPendingDiskWrites()
        case .memoryPressure:
            log("critical memory pressure, stopping the running request and exiting")
            await stopForPressure()
        case .stopRequested(let stopRunning, _):
            if stopRunning {
                log("asked to stop now, stopping the running request and exiting")
            } else {
                log("asked to stop, finishing the running request and exiting")
            }
            stoppingOnRequest.withLockedValue { $0 = true }
            state.update { $0.stopping = true }
            await host.stopPendingDiskWrites()
            if stopRunning {
                await host.requestStop(reason: .shuttingDown)
            }
        }
        // Closing a listener only closes this process's copy of the socket.
        // launchd keeps its own copy, so a client that connects from now on
        // waits in the socket's queue and launchd starts the daemon again.
        // Connections accepted before the close still get their answers,
        // because the accept loops run until their streams end.
        for channel in listeners {
            channel.close(promise: nil)
        }
    }

    /// Writes prompt caches newest first within the stop path's deadline once all connections have drained.
    private func finishStop(_ reason: ExitReason?) async {
        // Background priority slows the disk, and the deadline would then cut off more of the writes.
        priorityController.disableAndRestore()
        let deadline: ContinuousClock.Instant
        switch reason {
        case .memoryPressure:
            deadline = ContinuousClock.now.advanced(by: pressureWriteBudget)
        case .stopRequested(_, let explicitDeadline?):
            deadline = explicitDeadline
        case .idle, .stopRequested, nil:
            deadline = ContinuousClock.now.advanced(by: stopWriteBudget)
        }
        await host.persist(until: deadline)
    }

    /// Handles memory warnings, idle model unloading, and daemon exit signals, returning why the
    /// daemon should exit. A daemon started by hand passes no process idle time, so it never exits
    /// on its own, while still unloading idle model weights after `unload_after`.
    func watch(_ events: AsyncStream<MemoryPressureLevel>, exitAfter: TimeSpan?) async -> ExitReason? {
        let modelIdleTask = Task { await self.runModelIdleLoop() }
        defer { modelIdleTask.cancel() }
        return await withTaskGroup(of: ExitReason?.self) { group in
            if let exitAfter {
                group.addTask {
                    await self.idleMonitor.waitUntilIdle(for: Double(exitAfter.seconds))
                    return Task.isCancelled ? nil : .idle
                }
            }
            group.addTask {
                for await request in self.stops {
                    return Task.isCancelled
                        ? nil : .stopRequested(stopRunning: request.stopRunning, deadline: request.deadline)
                }
                return nil
            }
            group.addTask {
                // A running request frees memory itself, between two of its steps. The rest of a shed waits for the model lock, which that request holds.
                // So the shed runs beside this loop, and a critical event that comes meanwhile is handled at once.
                // The request stream keeps one pending shed, so warnings that come while a shed
                // waits merge into one more shed.
                let (shedRequests, requestShed) = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
                let shedding = Task {
                    for await _ in shedRequests { await self.host.relievePressure() }
                }
                defer {
                    requestShed.finish()
                    shedding.cancel()
                }
                for await level in events {
                    self.state.recordCounters { counters in
                        switch level {
                        case .warning: counters.pressureWarnings += 1
                        case .critical: counters.pressureCriticals += 1
                        }
                    }
                    switch EngineMemoryGovernor.pressureReaction(
                        memoryGuard: self.configuration.memoryGuard, level: level, underLaunchd: exitAfter != nil)
                    {
                    case .exit:
                        await self.stopForPressure()
                        return .memoryPressure
                    case .shed:
                        log("memory pressure \(level.rawValue), moving cold prompt caches out of memory")
                        await self.host.requestRelief()
                        requestShed.yield()
                    case .ignore:
                        log(
                            "memory pressure \(level.rawValue), ignored with memory_guard \(self.configuration.memoryGuard.rawValue)"
                        )
                    }
                }
                return nil
            }
            let first = await group.next() ?? nil
            group.cancelAll()
            return first
        }
    }

    /// Unloads model weights after `unload_after` without generation in both launchd and
    /// hand-started `oiu serve` modes, acquiring the scheduler slot only when completely idle so
    /// unloading never races an incoming generation request.
    private func runModelIdleLoop() async {
        let pollInterval: Duration = modelIdleDurationOverride != nil ? .milliseconds(25) : .milliseconds(500)
        while !Task.isCancelled, stoppingError == nil {
            guard let timeout = await host.loadedModelIdleDuration(override: modelIdleDurationOverride) else {
                try? await Task.sleep(for: pollInterval)
                continue
            }
            await idleMonitor.waitUntilIdle(for: timeout.secondsDouble)
            guard !Task.isCancelled, stoppingError == nil else { return }
            guard let reservation = await scheduler.tryAcquireIfIdle() else {
                try? await Task.sleep(for: pollInterval)
                continue
            }
            if idleMonitor.isIdle(for: timeout.secondsDouble), await host.loadedModel != nil {
                state.update { $0.modelState = .unloading }
                if let unloaded = await host.unload() {
                    log(
                        String(
                            format: "unloaded %@ after %.0f s without generation", unloaded, timeout.secondsDouble))
                }
                let remaining = await host.loadedModel
                state.update {
                    $0.model = remaining
                    $0.modelState = remaining == nil ? .configured : .loaded
                }
            }
            await scheduler.release(reservation)
        }
    }

    /// Stops the running request and any model load at their next safe point, and refuses the
    /// requests that have not started. None of this waits for the model lock, so it takes effect
    /// while the running request still holds the model.
    private func stopForPressure() async {
        stoppingForPressure.withLockedValue { $0 = true }
        state.update { $0.stopping = true }
        await host.requestStop(reason: .memoryPressure)
    }

    /// Removes the Unix socket this daemon created, only if the path still points to the same
    /// socket (device and inode) that this daemon bound.
    public func removeOwnedSocket() {
        guard
            let identity = ownedSocketIdentity.withLockedValue({ value -> SocketFile.Identity? in
                let current = value
                value = nil
                return current
            })
        else { return }
        SocketFile.removeOwnedSocket(at: configuration.socket, expected: identity)
    }

    /// Whether a process accepts connections on the Unix socket at `path`.
    ///
    /// A daemon started by hand replaces a stale socket file. A socket that still
    /// answers may belong to launchd, and replacing it would leave launchd with a
    /// socket no client can reach, so the daemon refuses to start instead.
    /// Probes whether a process is currently listening on the Unix domain socket at `path`.
    public static func socketAnswers(_ path: String) -> Bool {
        SocketFile.socketAnswers(path)
    }

    /// A bootstrap whose listeners survive a connection that fails while it is accepted.
    static func makeBootstrap(group: EventLoopGroup) -> ServerBootstrap {
        ServerBootstrap(group: group).serverChannelInitializer { channel in
            channel.eventLoop.makeCompletedFuture {
                try channel.pipeline.syncOperations.addHandler(AcceptErrorFilter())
            }
        }
    }

    /// Re-reads the settings file, API keys, TLS certificate/key, and model list on `SIGHUP`
    /// (`oiu reload`). Invalid settings keep the current configuration and log one error line.
    /// Model-level changes finish any running request and then exit cleanly for launchd restart.
    @discardableResult
    public func reload() async -> Bool {
        do {
            let newConfiguration = try Configuration.load(arguments: reloadArguments, directory: reloadDirectory)
            let newCatalog = try ModelCatalog(newConfiguration)
            let newTLSKeys = try newConfiguration.tls.map { try Server.readAPIKeys(at: $0.apiKeyFile) }
            let newHTTPKeys = try newConfiguration.http.map { try Server.readAPIKeys(at: $0.apiKeyFile) }
            let newTLSContext = try newConfiguration.tls.map { try Server.makeTLSContext($0) }
            await applyReload(
                configuration: newConfiguration, catalog: newCatalog,
                tlsAPIKeys: newTLSKeys, httpAPIKeys: newHTTPKeys, tlsContext: newTLSContext)
            return true
        } catch {
            log("reload failed, keeping current settings: \(error)", category: .config)
            return false
        }
    }

    /// Applies validated reloaded settings atomically, logs changed setting names (never values),
    /// gives the loaded model the new cache sizes, and drains to exit when model-level settings changed.
    func applyReload(
        configuration newConfiguration: Configuration,
        catalog newCatalog: ModelCatalog,
        tlsAPIKeys newTLSKeys: [APIKeyEntry]?,
        httpAPIKeys newHTTPKeys: [APIKeyEntry]?,
        tlsContext newTLSContext: NIOSSLContext?
    ) async {
        let previous = liveSettings.withLockedValue { $0 }
        var (applied, restartDaemon, reinstallLaunchAgent) = Configuration.classifyChanges(
            from: previous.configuration, to: newConfiguration)

        if previous.tlsAPIKeys != newTLSKeys, !applied.contains("tls.api_key_file") {
            applied.append("tls.api_key_file")
        }
        if previous.httpAPIKeys != newHTTPKeys, !applied.contains("http.api_key_file") {
            applied.append("http.api_key_file")
        }
        if newTLSContext != nil, previous.tlsContext != nil,
            !applied.contains("tls.certificate"), !applied.contains("tls.key")
        {
            applied.append("tls.certificate")
        }
        let oldModelIDs = previous.catalog.models.map(\.resolvedModelID)
        let newModelIDs = newCatalog.models.map(\.resolvedModelID)
        if oldModelIDs != newModelIDs {
            applied.append("models")
        }

        // Apply all live-reloadable state immediately while preserving active connections/streams.
        liveSettings.withLockedValue { current in
            current.configuration = newConfiguration
            current.catalog = newCatalog
            current.unusableDirectoryState = nil
            current.reloads += 1
            current.tlsAPIKeys = newTLSKeys
            current.httpAPIKeys = newHTTPKeys
            if let newTLSContext {
                current.tlsContext = newTLSContext
            }
        }
        if let endpointFile {
            try? EndpointDiscovery.write(for: newConfiguration, to: endpointFile)
        }
        for warning in newCatalog.warnings + newCatalog.memoryCacheWarnings() { log(warning, category: .config) }
        // A daemon that is about to restart reads the new sizes then.
        if restartDaemon.isEmpty {
            await host.applyCacheSizes(
                of: newCatalog,
                onStart: { self.idleMonitor.generationStarted() },
                onFinish: { writtenStats in
                    self.state.recordCounters { $0.recordDiskIO(writtenStats) }
                    self.idleMonitor.generationFinished()
                })
        }

        var parts: [String] = []
        if !applied.isEmpty {
            parts.append("applied=[\(applied.joined(separator: ", "))]")
        }
        if !restartDaemon.isEmpty {
            parts.append("restart=[\(restartDaemon.joined(separator: ", "))]")
        }
        if !reinstallLaunchAgent.isEmpty {
            parts.append("reinstall=[\(reinstallLaunchAgent.joined(separator: ", "))]")
        }
        if parts.isEmpty {
            log("reloaded settings: no changes", category: .config)
        } else {
            log("reloaded settings: \(parts.joined(separator: " "))", category: .config)
        }
        if !restartDaemon.isEmpty {
            // Drain any active request cleanly and exit so launchd starts a fresh daemon with the new model settings.
            stop(stopRunning: false)
        }
    }

    /// Binds one IPv4 or IPv6 TCP listener, enabling IPV6_V6ONLY for IPv6 sockets so dual-stack
    /// pairs (`0.0.0.0` + `::` and `127.0.0.1` + `::1`) can share a port cleanly.
    static func bindTCP(
        group: EventLoopGroup, address: String, port: Int, tls: NIOSSLContext?
    ) async throws -> NIOAsyncChannel<HTTPChannel, Never> {
        let provider: (@Sendable () -> NIOSSLContext?)? = tls.map { context in { @Sendable in context } }
        return try await bindTCP(group: group, address: address, port: port, tlsProvider: provider)
    }

    /// Increments the refused-peer counter and logs counts (never peer addresses on every line).
    private func recordRefusedPeer() {
        let total = refusedPeers.withLockedValue { count -> Int in
            count += 1
            return count
        }
        // Log on the first refusal and at power-of-ten milestones so scans do not flood the log.
        if total == 1 || total == 10 || total == 100 || total % 1_000 == 0 {
            log("refused peer outside listener address mode (refused_peers=\(total))", category: .server)
        }
    }

    /// Binds one IPv4 or IPv6 TCP listener reading its TLS context dynamically on each new connection
    /// and enforcing `peerMode` before the TLS handshake.
    static func bindTCP(
        group: EventLoopGroup, address: String, port: Int, tlsProvider: (@Sendable () -> NIOSSLContext?)?,
        peerMode: NetworkAddressResolver.PeerAccessMode = .any,
        onPeerRefused: (@Sendable () -> Void)? = nil
    ) async throws -> NIOAsyncChannel<HTTPChannel, Never> {
        var bootstrap = Server.makeBootstrap(group: group)
            .serverChannelOption(.backlog, value: 256)
            .serverChannelOption(.socketOption(.so_reuseaddr), value: 1)
        if address.contains(":") {
            bootstrap = bootstrap.serverChannelOption(
                .socket(SocketOptionLevel(IPPROTO_IPV6), SocketOptionName(IPV6_V6ONLY)), value: 1)
        }
        return try await bootstrap.bind(host: address, port: port) { channel in
            Server.makeHTTPChannel(
                channel, tlsProvider: tlsProvider, peerMode: peerMode, onPeerRefused: onPeerRefused)
        }
    }

    /// Loads the TLS certificate chain and private key, refusing expired certificates and warning when expiry is within 14 days.
    public static func makeTLSContext(_ tls: Configuration.TLS, now: Date = Date(), logWarnings: Bool = true) throws
        -> NIOSSLContext
    {
        try TLSContextBuilder.makeTLSContext(tls, now: now, logWarnings: logWarnings)
    }

    static func makeHTTPChannel(_ channel: Channel, tls: NIOSSLContext?) -> EventLoopFuture<HTTPChannel> {
        let provider: (@Sendable () -> NIOSSLContext?)? = tls.map { context in { @Sendable in context } }
        return makeHTTPChannel(channel, tlsProvider: provider)
    }

    static func makeHTTPChannel(
        _ channel: Channel, tlsProvider: (@Sendable () -> NIOSSLContext?)?,
        peerMode: NetworkAddressResolver.PeerAccessMode = .any,
        onPeerRefused: (@Sendable () -> Void)? = nil
    ) -> EventLoopFuture<HTTPChannel> {
        channel.eventLoop.makeCompletedFuture {
            if peerMode != .any {
                try channel.pipeline.syncOperations.addHandler(
                    PeerFilterHandler(mode: peerMode, onRefused: onPeerRefused))
            }
            if let tls = tlsProvider?() {
                try channel.pipeline.syncOperations.addHandler(NIOSSLServerHandler(context: tls))
            }
            // Pipelining assistance stops reading while a response is open, which
            // would hide a client that closes the connection during a long prompt.
            // Every connection carries one request, so it is not needed.
            try channel.pipeline.syncOperations.configureHTTPServerPipeline(
                withPipeliningAssistance: false, withErrorHandling: true)
            return try HTTPChannel(wrappingChannelSynchronously: channel)
        }
    }
}
