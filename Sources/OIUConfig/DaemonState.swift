import Foundation
import os

/// disk prompt cache I/O bytes split by kind (block/segment files, point files, and index metadata).
public struct DiskIOStats: Equatable, Sendable {
    public var segmentBytesRead = 0
    public var pointBytesRead = 0
    public var indexBytesRead = 0
    public var segmentBytesWritten = 0
    public var pointBytesWritten = 0
    public var indexBytesWritten = 0

    /// Creates zeroed or explicit disk I/O statistics.
    public init(
        segmentBytesRead: Int = 0, pointBytesRead: Int = 0, indexBytesRead: Int = 0,
        segmentBytesWritten: Int = 0, pointBytesWritten: Int = 0, indexBytesWritten: Int = 0
    ) {
        self.segmentBytesRead = segmentBytesRead
        self.pointBytesRead = pointBytesRead
        self.indexBytesRead = indexBytesRead
        self.segmentBytesWritten = segmentBytesWritten
        self.pointBytesWritten = pointBytesWritten
        self.indexBytesWritten = indexBytesWritten
    }

    /// Total disk bytes read across all kinds.
    public var totalBytesRead: Int { segmentBytesRead + pointBytesRead + indexBytesRead }

    /// Total disk bytes written across all kinds.
    public var totalBytesWritten: Int { segmentBytesWritten + pointBytesWritten + indexBytesWritten }

    /// Adds the bytes of `other`.
    public mutating func add(_ other: DiskIOStats) {
        segmentBytesRead += other.segmentBytesRead
        pointBytesRead += other.pointBytesRead
        indexBytesRead += other.indexBytesRead
        segmentBytesWritten += other.segmentBytesWritten
        pointBytesWritten += other.pointBytesWritten
        indexBytesWritten += other.indexBytesWritten
    }
}

/// What the daemon is doing, kept in a small file so `oiu status` can show it.
///
/// `status` must not connect to the socket, because a connection makes launchd start a
/// stopped daemon. So the daemon writes this file whenever its state changes, and removes it
/// when it exits. The file holds counts and times only, never prompt or answer text.
public final class DaemonState: Sendable {
    /// Lifecycle state of the model weights held by the daemon.
    public enum ModelState: String, Sendable {
        case configured
        case loading
        case loaded
        case unloading
    }

    /// The request that has the model.
    public struct Running: Sendable {
        public var model: String
        public var promptTokens: Int
        /// False while the daemon reads the prompt, true from the first piece of the answer.
        public var generating = false
        public var since = Date()

        /// Creates a running-request record for `daemon.json`.
        public init(model: String, promptTokens: Int, generating: Bool = false, since: Date = Date()) {
            self.model = model
            self.promptTokens = promptTokens
            self.generating = generating
            self.since = since
        }
    }

    /// Operational counters accumulated in memory since the daemon started.
    /// Holds only numeric counts and durations, never prompt or answer text.
    public struct Counters: Equatable, Sendable {
        /// Request counts grouped by endpoint path and HTTP status code string.
        public var requests: [String: [String: Int]] = [:]
        public var promptTokens = 0
        public var answerTokens = 0
        public var cacheMisses = 0
        public var cacheHits = 0
        public var cacheBranches = 0
        public var cacheDiskHits = 0
        public var diskBytesRead = 0
        public var diskBytesWritten = 0
        public var diskSegmentBytesRead = 0
        public var diskPointBytesRead = 0
        public var diskIndexBytesRead = 0
        public var diskSegmentBytesWritten = 0
        public var diskPointBytesWritten = 0
        public var diskIndexBytesWritten = 0
        public var draftsProposed = 0

        /// Adds one drained `DiskIOStats` batch into both the total and per-kind disk counters.
        public mutating func recordDiskIO(_ stats: DiskIOStats) {
            diskSegmentBytesRead += stats.segmentBytesRead
            diskPointBytesRead += stats.pointBytesRead
            diskIndexBytesRead += stats.indexBytesRead
            diskSegmentBytesWritten += stats.segmentBytesWritten
            diskPointBytesWritten += stats.pointBytesWritten
            diskIndexBytesWritten += stats.indexBytesWritten
            diskBytesRead += stats.totalBytesRead
            diskBytesWritten += stats.totalBytesWritten
        }
        public var draftsAccepted = 0
        public var copiesProposed = 0
        public var copiesAccepted = 0
        public var loopStops = 0
        public var modelLoads = 0
        public var modelSwitches = 0
        public var modelLoadSeconds: Double = 0
        public var peakMemoryMB = 0
        public var pressureWarnings = 0
        public var pressureCriticals = 0

        /// Creates zeroed daemon counters.
        public init() {}

        /// Increments the request counter for `endpoint` and HTTP `status`.
        public mutating func recordRequest(endpoint: String, status: Int) {
            var statuses = requests[endpoint] ?? [:]
            statuses[String(status), default: 0] += 1
            requests[endpoint] = statuses
        }

        /// Total HTTP requests recorded across all endpoints and statuses.
        public var totalRequests: Int {
            requests.values.reduce(0) { sum, byStatus in
                sum + byStatus.values.reduce(0, +)
            }
        }
    }

    /// The values the file holds.
    public struct Values: Sendable {
        public var model: String?
        public var modelState: ModelState = .configured
        public var lastLoadError: String?
        /// The memory of the loaded model, when its experts can leave memory.
        public var expertMemory: ExpertMemoryStatus?
        public var running: Running?
        /// Requests that hold a place in the queue but do not have the model yet.
        public var waiting = 0
        public var stopping = false
        /// How many prompts fell back from segmented encoding to one-pass tokenizing.
        public var segmentationFallbacks = 0
        /// Operational counters accumulated since daemon start.
        public var counters = Counters()

        /// Creates empty daemon state values.
        public init() {}
    }

    private struct Storage {
        var values = Values()
        var lastWrite: ContinuousClock.Instant?
        var countersDirty = false
    }

    public let file: URL
    private let started = Date()
    private let counterWriteInterval: Duration
    private let storage = OSAllocatedUnfairLock(initialState: Storage())

    /// Creates a daemon state publisher writing `daemon.json` inside `cacheDirectory`.
    public init(cacheDirectory: String, counterWriteInterval: Duration = .seconds(1)) {
        file = DaemonState.file(cacheDirectory: cacheDirectory)
        self.counterWriteInterval = counterWriteInterval
    }

    /// Where the daemon that uses `cacheDirectory` keeps its state.
    public static func file(cacheDirectory: String) -> URL {
        URL(fileURLWithPath: (cacheDirectory as NSString).expandingTildeInPath).appendingPathComponent("daemon.json")
    }

    /// Changes lifecycle values and writes the file immediately when anything changed.
    public func update(_ change: (inout Values) -> Void) {
        storage.withLockUnchecked { current in
            let before = Self.encode(current.values, started: started)
            change(&current.values)
            let after = Self.encode(current.values, started: started)
            // A change that leaves the values as they were costs no write unless counters were queued.
            guard current.countersDirty || NSDictionary(dictionary: before) != NSDictionary(dictionary: after) else {
                return
            }
            current.countersDirty = false
            current.lastWrite = .now
            write(after)
        }
    }

    /// Updates operational counters in memory and persists them at most once per `counterWriteInterval`.
    public func recordCounters(_ change: (inout Counters) -> Void) {
        storage.withLockUnchecked { current in
            let before = current.values.counters
            change(&current.values.counters)
            guard current.values.counters != before else { return }
            let now: ContinuousClock.Instant = .now
            let shouldWrite =
                current.lastWrite.map { $0.duration(to: now) >= counterWriteInterval } ?? true
            if shouldWrite {
                current.countersDirty = false
                current.lastWrite = now
                write(Self.encode(current.values, started: started))
            } else {
                current.countersDirty = true
            }
        }
    }

    /// Returns a snapshot of the current in-memory counters.
    public var countersSnapshot: Counters {
        storage.withLock { $0.values.counters }
    }

    /// Returns a UTF-8 JSON snapshot of the current daemon state and counters without touching disk.
    public func jsonSnapshot() -> String {
        storage.withLockUnchecked { current in
            let object = Self.encode(current.values, started: started)
            guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else {
                return "{}"
            }
            return String(decoding: data, as: UTF8.self)
        }
    }

    /// Formats the current daemon state and counters as Prometheus / OpenMetrics text exposition (version 0.0.4).
    public func prometheusMetrics() -> String {
        let values = storage.withLock { $0.values }
        let counters = values.counters
        var lines: [String] = [
            "# HELP oiu_up Whether the oiu daemon process is up.",
            "# TYPE oiu_up gauge",
            "oiu_up 1",
            "# HELP oiu_model_loaded Whether model weights are currently loaded in memory.",
            "# TYPE oiu_model_loaded gauge",
            "oiu_model_loaded \(values.modelState == .loaded ? 1 : 0)",
            "# HELP oiu_queue_waiting Number of requests waiting in the generation queue.",
            "# TYPE oiu_queue_waiting gauge",
            "oiu_queue_waiting \(values.waiting)",
            "# HELP oiu_running_request Whether a request is currently running on the GPU.",
            "# TYPE oiu_running_request gauge",
            "oiu_running_request \(values.running != nil ? 1 : 0)",
            "# HELP oiu_stopping Whether the daemon is shutting down.",
            "# TYPE oiu_stopping gauge",
            "oiu_stopping \(values.stopping ? 1 : 0)",
            "# HELP oiu_peak_memory_megabytes Peak recorded physical memory footprint in MiB.",
            "# TYPE oiu_peak_memory_megabytes gauge",
            "oiu_peak_memory_megabytes \(counters.peakMemoryMB)",
            "# HELP oiu_requests_total Total HTTP requests handled by endpoint and status.",
            "# TYPE oiu_requests_total counter",
        ]
        for endpoint in counters.requests.keys.sorted() {
            let escapedEndpoint = Self.escapePrometheusLabel(endpoint)
            let statuses = counters.requests[endpoint] ?? [:]
            for status in statuses.keys.sorted() {
                let escapedStatus = Self.escapePrometheusLabel(status)
                let count = statuses[status] ?? 0
                lines.append("oiu_requests_total{endpoint=\"\(escapedEndpoint)\",status=\"\(escapedStatus)\"} \(count)")
            }
        }
        lines.append(contentsOf: [
            "# HELP oiu_prompt_tokens_total Total prompt tokens processed.",
            "# TYPE oiu_prompt_tokens_total counter",
            "oiu_prompt_tokens_total \(counters.promptTokens)",
            "# HELP oiu_answer_tokens_total Total answer tokens generated.",
            "# TYPE oiu_answer_tokens_total counter",
            "oiu_answer_tokens_total \(counters.answerTokens)",
            "# HELP oiu_cache_decisions_total Prompt cache outcomes by kind.",
            "# TYPE oiu_cache_decisions_total counter",
            "oiu_cache_decisions_total{outcome=\"miss\"} \(counters.cacheMisses)",
            "oiu_cache_decisions_total{outcome=\"hit\"} \(counters.cacheHits)",
            "oiu_cache_decisions_total{outcome=\"branch\"} \(counters.cacheBranches)",
            "oiu_cache_decisions_total{outcome=\"disk\"} \(counters.cacheDiskHits)",
            "# HELP oiu_disk_bytes_read_total disk prompt cache bytes read by kind.",
            "# TYPE oiu_disk_bytes_read_total counter",
            "oiu_disk_bytes_read_total{kind=\"segment\"} \(counters.diskSegmentBytesRead)",
            "oiu_disk_bytes_read_total{kind=\"point\"} \(counters.diskPointBytesRead)",
            "oiu_disk_bytes_read_total{kind=\"index\"} \(counters.diskIndexBytesRead)",
            "# HELP oiu_disk_bytes_written_total disk prompt cache bytes written by kind.",
            "# TYPE oiu_disk_bytes_written_total counter",
            "oiu_disk_bytes_written_total{kind=\"segment\"} \(counters.diskSegmentBytesWritten)",
            "oiu_disk_bytes_written_total{kind=\"point\"} \(counters.diskPointBytesWritten)",
            "oiu_disk_bytes_written_total{kind=\"index\"} \(counters.diskIndexBytesWritten)",
            "# HELP oiu_mtp_drafts_total Multi-token prediction draft tokens proposed and accepted.",
            "# TYPE oiu_mtp_drafts_total counter",
            "oiu_mtp_drafts_total{state=\"proposed\"} \(counters.draftsProposed)",
            "oiu_mtp_drafts_total{state=\"accepted\"} \(counters.draftsAccepted)",
            "# HELP oiu_copy_drafts_total Copy-draft tokens proposed and accepted.",
            "# TYPE oiu_copy_drafts_total counter",
            "oiu_copy_drafts_total{state=\"proposed\"} \(counters.copiesProposed)",
            "oiu_copy_drafts_total{state=\"accepted\"} \(counters.copiesAccepted)",
            "# HELP oiu_segmentation_fallbacks_total Prompts that fell back from segmented encoding.",
            "# TYPE oiu_segmentation_fallbacks_total counter",
            "oiu_segmentation_fallbacks_total \(values.segmentationFallbacks)",
            "# HELP oiu_loop_stops_total Generations stopped by the loop detector.",
            "# TYPE oiu_loop_stops_total counter",
            "oiu_loop_stops_total \(counters.loopStops)",
            "# HELP oiu_model_loads_total Model weight loads completed.",
            "# TYPE oiu_model_loads_total counter",
            "oiu_model_loads_total \(counters.modelLoads)",
            "# HELP oiu_model_switches_total Model switches completed.",
            "# TYPE oiu_model_switches_total counter",
            "oiu_model_switches_total \(counters.modelSwitches)",
            "# HELP oiu_model_load_seconds_total Cumulative seconds spent loading model weights.",
            "# TYPE oiu_model_load_seconds_total counter",
            String(format: "oiu_model_load_seconds_total %.3f", counters.modelLoadSeconds),
            "# HELP oiu_memory_pressure_events_total System memory pressure events observed by level.",
            "# TYPE oiu_memory_pressure_events_total counter",
            "oiu_memory_pressure_events_total{level=\"warning\"} \(counters.pressureWarnings)",
            "oiu_memory_pressure_events_total{level=\"critical\"} \(counters.pressureCriticals)",
        ])
        return lines.joined(separator: "\n") + "\n"
    }

    /// Escapes backslashes, double quotes, and newlines inside Prometheus label values.
    private static func escapePrometheusLabel(_ value: String) -> String {
        value
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
            .replacingOccurrences(of: "\n", with: "\\n")
    }

    /// Writes any pending throttled counter updates to disk immediately.
    public func flush() {
        storage.withLock { current in
            guard current.countersDirty else { return }
            current.countersDirty = false
            current.lastWrite = .now
            write(Self.encode(current.values, started: started))
        }
    }

    /// Writes the current values, for the first time after the start.
    public func publish() {
        storage.withLock { current in
            current.countersDirty = false
            current.lastWrite = .now
            write(Self.encode(current.values, started: started))
        }
    }

    /// Removes the file at exit, so no stale state outlives the process.
    public func remove() {
        storage.withLock { _ in try? FileManager.default.removeItem(at: file) }
    }

    /// Writes the encoded values to the file, replacing it in one step with mode 0600 so a reader never sees half a file.
    private func write(_ object: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else { return }
        // The state is not worth failing a request for, so a write that fails is skipped.
        try? PrivateFile.write(data, to: file.path)
    }

    /// Encodes `counters` and `segmentationFallbacks` into a JSON-compatible dictionary.
    private static func encodeCounters(_ counters: Counters, segmentationFallbacks: Int) -> [String: Any] {
        [
            "requests": counters.requests,
            "prompt_tokens": counters.promptTokens,
            "answer_tokens": counters.answerTokens,
            "cache": [
                "miss": counters.cacheMisses,
                "hit": counters.cacheHits,
                "branch": counters.cacheBranches,
                "disk": counters.cacheDiskHits,
            ],
            "disk_bytes_read": counters.diskBytesRead,
            "disk_bytes_written": counters.diskBytesWritten,
            "disk_io_by_kind": [
                "segment_read": counters.diskSegmentBytesRead,
                "point_read": counters.diskPointBytesRead,
                "index_read": counters.diskIndexBytesRead,
                "segment_written": counters.diskSegmentBytesWritten,
                "point_written": counters.diskPointBytesWritten,
                "index_written": counters.diskIndexBytesWritten,
            ],
            "drafts": [
                "proposed": counters.draftsProposed,
                "accepted": counters.draftsAccepted,
            ],
            "copies": [
                "proposed": counters.copiesProposed,
                "accepted": counters.copiesAccepted,
            ],
            "segmentation_fallbacks": segmentationFallbacks,
            "loop_stops": counters.loopStops,
            "model_loads": counters.modelLoads,
            "model_switches": counters.modelSwitches,
            "model_load_seconds": (counters.modelLoadSeconds * 100).rounded() / 100,
            "peak_memory_mb": counters.peakMemoryMB,
            "memory_pressure": [
                "warning": counters.pressureWarnings,
                "critical": counters.pressureCriticals,
            ],
        ]
    }

    /// The JSON object the file holds for `values`.
    private static func encode(_ values: Values, started: Date) -> [String: Any] {
        var object: [String: Any] = [
            "pid": Int(getpid()), "started": started.timeIntervalSince1970, "waiting": values.waiting,
            "stopping": values.stopping, "segmentation_fallbacks": values.segmentationFallbacks,
            "model_state": values.modelState.rawValue,
            "counters": encodeCounters(values.counters, segmentationFallbacks: values.segmentationFallbacks),
        ]
        if let model = values.model { object["model"] = model }
        if values.modelState == .loaded, let expertMemory = values.expertMemory {
            object["expert_memory"] = expertMemory.fields
        }
        if let lastLoadError = values.lastLoadError { object["last_load_error"] = lastLoadError }
        if let running = values.running {
            object["running"] =
                [
                    "model": running.model, "prompt_tokens": running.promptTokens,
                    "phase": running.generating ? "generating" : "reading prompt",
                    "since": running.since.timeIntervalSince1970,
                ] as [String: Any]
        }
        return object
    }

    /// The state of the daemon with process `pid`, as flat report fields, or nil when the file
    /// is missing or belongs to another process.
    public static func report(cacheDirectory: String, pid: Int32, now: Date = Date()) -> [String: Any]? {
        guard let data = try? Data(contentsOf: file(cacheDirectory: cacheDirectory)),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            (object["pid"] as? Int).map(Int32.init) == pid
        else { return nil }
        return formatReport(object, now: now)
    }

    /// Reads the state file in `cacheDirectory` for a foreground daemon (started with `oiu serve`),
    /// returning its live PID and state fields when that process is still alive, or nil otherwise.
    public static func liveReport(
        cacheDirectory: String,
        isProcessAlive: (Int32) -> Bool = { kill($0, 0) == 0 },
        now: Date = Date()
    ) -> (pid: Int32, fields: [String: Any])? {
        guard let data = try? Data(contentsOf: file(cacheDirectory: cacheDirectory)),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let pid = (object["pid"] as? Int).map(Int32.init),
            pid > 0, isProcessAlive(pid)
        else { return nil }
        return (pid: pid, fields: formatReport(object, now: now))
    }

    /// Converts a decoded `daemon.json` object into the flat status fields reported by `oiu status`.
    private static func formatReport(_ object: [String: Any], now: Date) -> [String: Any] {
        let model = object["model"] as? String
        let modelState =
            object["model_state"] as? String
            ?? (model != nil ? ModelState.loaded.rawValue : ModelState.configured.rawValue)
        var report: [String: Any] = [
            "queued": object["waiting"] as? Int ?? 0, "stopping": object["stopping"] as? Bool ?? false,
            "segmentation_fallbacks": object["segmentation_fallbacks"] as? Int ?? 0,
            "model_state": modelState,
        ]
        if let model { report["model"] = model }
        if let expertMemory = object["expert_memory"] as? [String: Any] { report.merge(expertMemory) { $1 } }
        if let lastLoadError = object["last_load_error"] as? String { report["last_load_error"] = lastLoadError }
        if let running = object["running"] as? [String: Any] {
            report["request"] = running["phase"] as? String ?? "running"
            report["request_prompt_tokens"] = running["prompt_tokens"] as? Int ?? 0
            if let since = running["since"] as? Double {
                report["request_seconds"] = (max(0, now.timeIntervalSince1970 - since) * 10).rounded() / 10
            }
        } else {
            report["request"] = "none"
        }
        if let counters = object["counters"] as? [String: Any] {
            report["counters"] = counters
            report["counters_summary"] = summarizeCounters(counters)
        }
        return report
    }

    /// Produces a compact single-line summary of daemon counters for plain-text `oiu status`.
    public static func summarizeCounters(_ counters: [String: Any]) -> String {
        let requestsMap = counters["requests"] as? [String: [String: Int]] ?? [:]
        let totalRequests = requestsMap.values.reduce(0) { sum, byStatus in
            sum + byStatus.values.reduce(0, +)
        }
        let promptTokens = counters["prompt_tokens"] as? Int ?? 0
        let answerTokens = counters["answer_tokens"] as? Int ?? 0
        let cache = counters["cache"] as? [String: Int] ?? [:]
        let hits = cache["hit"] ?? 0
        let misses = cache["miss"] ?? 0
        let branches = cache["branch"] ?? 0
        let diskHits = cache["disk"] ?? 0
        let loads = counters["model_loads"] as? Int ?? 0
        let switches = counters["model_switches"] as? Int ?? 0
        let loops = counters["loop_stops"] as? Int ?? 0
        let pressure = counters["memory_pressure"] as? [String: Int] ?? [:]
        let warnings = pressure["warning"] ?? 0
        let criticals = pressure["critical"] ?? 0
        return
            "requests=\(totalRequests) tokens=\(promptTokens)/\(answerTokens) cache=hit:\(hits),miss:\(misses),branch:\(branches),disk:\(diskHits) loads=\(loads) switches=\(switches) loops=\(loops) pressure=\(warnings)/\(criticals)"
    }
}
