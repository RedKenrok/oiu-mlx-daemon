import Darwin
import Foundation
import OIUConfig
import OIUNetwork

/// Benchmark (`oiu bench`), model load/unload control, and LaunchAgent process helpers for `Commands`.
extension Commands {
    /// Parsed options for `oiu unload`.
    struct UnloadOptions: Equatable {
        let timeoutSeconds: Int
        let weightsOnly: Bool
        let ifIdle: Bool
    }

    /// Parses optional `--timeout SECONDS` or `--weights-only [--if-idle]` arguments for `oiu unload`.
    static func parseUnloadOptions(_ words: [String]) throws -> UnloadOptions {
        guard !words.isEmpty else {
            return UnloadOptions(timeoutSeconds: defaultUnloadTimeout, weightsOnly: false, ifIdle: false)
        }
        if words.contains("--weights-only") || words.contains("--if-idle") {
            var weightsOnly = false
            var ifIdle = false
            for word in words {
                switch word {
                case "--weights-only":
                    weightsOnly = true
                case "--if-idle":
                    ifIdle = true
                default:
                    throw ConfigurationError(
                        message: "usage: oiu unload [--timeout SECONDS | --weights-only [--if-idle]]")
                }
            }
            guard weightsOnly else {
                throw ConfigurationError(message: "--if-idle requires --weights-only")
            }
            return UnloadOptions(timeoutSeconds: defaultUnloadTimeout, weightsOnly: true, ifIdle: ifIdle)
        }
        let timeout = try parseUnloadTimeout(words)
        return UnloadOptions(timeoutSeconds: timeout, weightsOnly: false, ifIdle: false)
    }

    /// Parses optional `--timeout SECONDS` arguments for `oiu unload`.
    static func parseUnloadTimeout(_ words: [String]) throws -> Int {
        guard !words.isEmpty else { return defaultUnloadTimeout }
        guard words.count == 2, words[0] == "--timeout", let timeout = Int(words[1]), timeout >= 0 else {
            throw ConfigurationError(
                message: "usage: oiu unload [--timeout SECONDS | --weights-only [--if-idle]]")
        }
        return timeout
    }

    /// Parsed options for `oiu bench`.
    struct BenchOptions: Equatable {
        let model: String?
        let promptTokens: Int
        let outputTokens: Int
        let runs: Int
    }

    /// Parses optional positional `MODEL` and `--prompt-tokens`, `--output-tokens`, and `--runs` flags for `oiu bench`.
    static func parseBenchOptions(_ words: [String]) throws -> BenchOptions {
        let usage = "usage: oiu bench [MODEL] [--prompt-tokens N] [--output-tokens N] [--runs N]"
        var model: String?
        var promptTokens = 512
        var outputTokens = 64
        var runs = 1
        var index = 0
        while index < words.count {
            let word = words[index]
            if word == "--prompt-tokens" {
                guard index + 1 < words.count, let value = Int(words[index + 1]), value >= 16 else {
                    throw ConfigurationError(message: "\(usage) (--prompt-tokens must be >= 16)")
                }
                promptTokens = value
                index += 2
            } else if word.hasPrefix("--prompt-tokens=") {
                let raw = String(word.dropFirst("--prompt-tokens=".count))
                guard let value = Int(raw), value >= 16 else {
                    throw ConfigurationError(message: "\(usage) (--prompt-tokens must be >= 16)")
                }
                promptTokens = value
                index += 1
            } else if word == "--output-tokens" {
                guard index + 1 < words.count, let value = Int(words[index + 1]), value >= 1 else {
                    throw ConfigurationError(message: "\(usage) (--output-tokens must be >= 1)")
                }
                outputTokens = value
                index += 2
            } else if word.hasPrefix("--output-tokens=") {
                let raw = String(word.dropFirst("--output-tokens=".count))
                guard let value = Int(raw), value >= 1 else {
                    throw ConfigurationError(message: "\(usage) (--output-tokens must be >= 1)")
                }
                outputTokens = value
                index += 1
            } else if word == "--runs" {
                guard index + 1 < words.count, let value = Int(words[index + 1]), value >= 1 else {
                    throw ConfigurationError(message: "\(usage) (--runs must be >= 1)")
                }
                runs = value
                index += 2
            } else if word.hasPrefix("--runs=") {
                let raw = String(word.dropFirst("--runs=".count))
                guard let value = Int(raw), value >= 1 else {
                    throw ConfigurationError(message: "\(usage) (--runs must be >= 1)")
                }
                runs = value
                index += 1
            } else if word.hasPrefix("-") {
                throw ConfigurationError(message: usage)
            } else if model == nil {
                model = word
                index += 1
            } else {
                throw ConfigurationError(message: usage)
            }
        }
        return BenchOptions(model: model, promptTokens: promptTokens, outputTokens: outputTokens, runs: runs)
    }

    /// Generates a deterministic synthetic benchmark prompt sized to roughly `targetTokens` tokens
    /// with a unique per-run nonce so cold runs never reuse an older KV cache entry.
    static func benchPrompt(targetTokens: Int, runIndex: Int, nonce: String) -> String {
        let paragraph =
            "A local model server keeps prompt key-value caches in unified memory and spills older prefixes to solid-state storage so repeated coding turns start immediately without recomputing earlier tokens. "
        let targetCharacters = max(64, targetTokens * 4)
        var text =
            "Benchmark session \(nonce) run \(runIndex). Summarize the engineering notes below in plain prose.\n\n"
        var block = 1
        while text.count < targetCharacters {
            text.append("Section \(block): \(paragraph)")
            block += 1
        }
        return text
    }

    /// Benchmarks cold prefill, cached prefill, and decode throughput against the daemon over its
    /// Unix socket without linking MLX into the CLI binary.
    static func bench(
        configuration: Configuration,
        options: BenchOptions,
        postUnixSocket: (String, String, Data, Int64) throws -> (status: Int, body: Data) = {
            try LiveListenerProbe.postUnixSocket(at: $0, endpoint: $1, body: $2, timeoutSeconds: $3)
        },
        streamChat: (String, Data, Int64) throws -> LiveListenerProbe.ChatStreamMeasurement = {
            try LiveListenerProbe.streamUnixSocketChat(at: $0, body: $1, timeoutSeconds: $2)
        },
        nonce: String = UUID().uuidString.prefix(8).lowercased()
    ) throws -> [String: Any] {
        let catalog = try ModelCatalog(configuration)
        let targetModel: Configuration
        if let requested = options.model {
            guard let found = catalog.model(named: requested) else {
                throw ConfigurationError(message: "unknown model: \(requested)")
            }
            guard !catalog.capabilities(for: found).embeddings else {
                throw ConfigurationError(message: "cannot benchmark embedding model: \(found.resolvedModelID)")
            }
            targetModel = found
        } else {
            guard let first = catalog.models.first(where: { !catalog.capabilities(for: $0).embeddings }) else {
                throw ConfigurationError(message: "no chat model configured for oiu bench")
            }
            targetModel = first
        }

        // Preload weights through /v1/oiu/load so cold TTFT measures prefill rather than model loading.
        _ = try loadModel(
            configuration: configuration, model: targetModel.resolvedModelID, postUnixSocket: postUnixSocket)

        var coldPromptTotal = 0
        var coldOutputTotal = 0
        var coldTTTFTotal = 0.0
        var coldPrefillTPSTotal = 0.0
        var decodeTPSTotal = 0.0
        var cachedPromptTotal = 0
        var cachedTokensTotal = 0
        var cachedTTFTTotal = 0.0

        for run in 1...options.runs {
            let prompt = benchPrompt(targetTokens: options.promptTokens, runIndex: run, nonce: nonce)
            let coldPayload: [String: Any] = [
                "model": targetModel.resolvedModelID,
                "messages": [["role": "user", "content": prompt]],
                "max_tokens": options.outputTokens,
                "temperature": 0,
                "reasoning_effort": "none",
                "stream": true,
                "stream_options": ["include_usage": true],
            ]
            let coldBody = try JSONSerialization.data(withJSONObject: coldPayload)
            let cold = try streamChat(configuration.socket, coldBody, 600)
            guard cold.status == 200 else {
                throw ConfigurationError(
                    message: "bench cold turn failed: \(cold.errorMessage ?? "HTTP \(cold.status)")")
            }

            let uncachedPromptTokens = max(cold.promptTokens - cold.cachedTokens, 0)
            let coldPrefillTPS = cold.ttftSeconds > 0 ? Double(uncachedPromptTokens) / cold.ttftSeconds : 0
            let decodeSeconds = max(cold.totalSeconds - cold.ttftSeconds, 0)
            let decodeTPS: Double
            if decodeSeconds > 0, cold.completionTokens > 1 {
                decodeTPS = Double(cold.completionTokens - 1) / decodeSeconds
            } else if cold.totalSeconds > 0, cold.completionTokens > 0 {
                decodeTPS = Double(cold.completionTokens) / cold.totalSeconds
            } else {
                decodeTPS = 0
            }

            let cachedPayload: [String: Any] = [
                "model": targetModel.resolvedModelID,
                "messages": [
                    ["role": "user", "content": prompt],
                    ["role": "assistant", "content": "Acknowledged."],
                    ["role": "user", "content": "Give a one-sentence summary."],
                ],
                "max_tokens": min(options.outputTokens, 32),
                "temperature": 0,
                "reasoning_effort": "none",
                "stream": true,
                "stream_options": ["include_usage": true],
            ]
            let cachedBody = try JSONSerialization.data(withJSONObject: cachedPayload)
            let cached = try streamChat(configuration.socket, cachedBody, 600)
            guard cached.status == 200 else {
                throw ConfigurationError(
                    message: "bench cached turn failed: \(cached.errorMessage ?? "HTTP \(cached.status)")")
            }

            coldPromptTotal += cold.promptTokens
            coldOutputTotal += cold.completionTokens
            coldTTTFTotal += cold.ttftSeconds
            coldPrefillTPSTotal += coldPrefillTPS
            decodeTPSTotal += decodeTPS
            cachedPromptTotal += cached.promptTokens
            cachedTokensTotal += cached.cachedTokens
            cachedTTFTTotal += cached.ttftSeconds
        }

        let runCount = Double(options.runs)
        let round1: (Double) -> Double = { ($0 * 10).rounded() / 10 }
        let round3: (Double) -> Double = { ($0 * 1000).rounded() / 1000 }
        return [
            "model": targetModel.resolvedModelID,
            "runs": options.runs,
            "prompt_tokens": Int((Double(coldPromptTotal) / runCount).rounded()),
            "output_tokens": Int((Double(coldOutputTotal) / runCount).rounded()),
            "cold_ttft_seconds": round3(coldTTTFTotal / runCount),
            "cold_prefill_tok_s": round1(coldPrefillTPSTotal / runCount),
            "decode_tok_s": round1(decodeTPSTotal / runCount),
            "cached_prompt_tokens": Int((Double(cachedPromptTotal) / runCount).rounded()),
            "cached_tokens": Int((Double(cachedTokensTotal) / runCount).rounded()),
            "cached_ttft_seconds": round3(cachedTTFTTotal / runCount),
        ]
    }

    /// Calls `POST /v1/oiu/load` over the configured Unix socket to warm a model into memory.
    static func loadModel(
        configuration: Configuration,
        model: String?,
        postUnixSocket: (String, String, Data, Int64) throws -> (status: Int, body: Data) = {
            try LiveListenerProbe.postUnixSocket(at: $0, endpoint: $1, body: $2, timeoutSeconds: $3)
        }
    ) throws -> [String: Any] {
        let payloadObject: [String: Any] = model.map { ["model": $0] } ?? [:]
        let payload = try JSONSerialization.data(withJSONObject: payloadObject)
        let response = try postUnixSocket(configuration.socket, "/v1/oiu/load", payload, 600)
        return try parseManagementResponse(response, endpoint: "/v1/oiu/load")
    }

    /// Calls `POST /v1/oiu/unload` over the configured Unix socket to release model weights without
    /// stopping the daemon. Avoids waking an asleep LaunchAgent when no daemon is currently running.
    static func unloadWeights(
        configuration: Configuration,
        ifIdle: Bool,
        hasExplicitConfig: Bool,
        propertyListExists: () -> Bool = { FileManager.default.fileExists(atPath: LaunchAgent.propertyListFile.path) },
        servicePID: () -> Int32? = { Commands.servicePID() },
        isProcessAlive: (Int32) -> Bool = { kill($0, 0) == 0 },
        postUnixSocket: (String, String, Data, Int64) throws -> (status: Int, body: Data) = {
            try LiveListenerProbe.postUnixSocket(at: $0, endpoint: $1, body: $2, timeoutSeconds: $3)
        }
    ) throws -> [String: Any] {
        if !hasExplicitConfig, propertyListExists(), servicePID() == nil,
            DaemonState.liveReport(cacheDirectory: configuration.cacheDirectory, isProcessAlive: isProcessAlive) == nil
        {
            return ["status": "not loaded", "model": NSNull()]
        }
        let payloadObject: [String: Any] = ifIdle ? ["if_idle": true] : [:]
        let payload = try JSONSerialization.data(withJSONObject: payloadObject)
        let response = try postUnixSocket(configuration.socket, "/v1/oiu/unload", payload, 120)
        return try parseManagementResponse(response, endpoint: "/v1/oiu/unload")
    }

    /// Decodes a JSON response from a Unix-socket `/v1/oiu/*` endpoint, turning non-200 errors into `ConfigurationError`.
    private static func parseManagementResponse(
        _ response: (status: Int, body: Data), endpoint: String
    ) throws -> [String: Any] {
        let object = (try? JSONSerialization.jsonObject(with: response.body)) as? [String: Any]
        guard response.status == 200, let object else {
            let errorMessage = (object?["error"] as? [String: Any])?["message"] as? String
            let detail = errorMessage ?? "HTTP \(response.status)"
            throw ConfigurationError(message: "\(endpoint) failed: \(detail)")
        }
        return object
    }

    /// Stops a running daemon the way an idle exit does, and waits up to `timeoutSeconds` for
    /// its running request to finish before asking it to stop after its current token and write
    /// its caches. It never connects to the socket, so it never starts a waiting daemon.
    static func unload(
        timeoutSeconds: Int = defaultUnloadTimeout,
        cutShortGraceSeconds: Int = defaultCutShortGraceSeconds,
        propertyListExists: () -> Bool = { FileManager.default.fileExists(atPath: LaunchAgent.propertyListFile.path) },
        servicePID: () -> Int32? = { Commands.servicePID() },
        runLaunchctl: ([String]) throws -> String = { try LaunchAgent.runSystemLaunchctl($0) },
        isProcessAlive: (Int32) -> Bool = { kill($0, 0) == 0 },
        sleepMilliseconds: (Int) -> Void = { usleep(UInt32($0) * 1000) }
    ) throws -> [String: Any] {
        guard propertyListExists() else {
            return ["state": "not installed", "unloaded": false]
        }
        guard let pid = servicePID() else { return ["state": "not loaded", "unloaded": false] }
        let started: ContinuousClock.Instant = .now
        let timedOut = try stopRunningService(
            pid: pid, domain: LaunchAgent.domain, label: LaunchAgent.label,
            timeoutSeconds: timeoutSeconds, cutShortGraceSeconds: cutShortGraceSeconds,
            runLaunchctl: runLaunchctl, isProcessAlive: isProcessAlive, sleepMilliseconds: sleepMilliseconds)
        let seconds = (started.duration(to: .now).secondsDouble * 10).rounded() / 10
        var result: [String: Any] = ["state": "unloaded", "unloaded": true, "pid": Int(pid), "seconds": seconds]
        if timedOut { result["timed_out"] = true }
        return result
    }

    /// Stops a running LaunchAgent daemon cleanly: sends SIGTERM and waits up to `timeoutSeconds`
    /// for it to finish its running request, then sends SIGUSR1 so it stops after its current
    /// token or prefill chunk and writes its caches. Returns true if SIGUSR1 had to be sent.
    @discardableResult
    static func stopRunningService(
        pid: Int32,
        domain: String,
        label: String,
        timeoutSeconds: Int,
        cutShortGraceSeconds: Int,
        runLaunchctl: ([String]) throws -> String,
        isProcessAlive: (Int32) -> Bool,
        sleepMilliseconds: (Int) -> Void
    ) throws -> Bool {
        let target = "\(domain)/\(label)"
        var timedOut = false
        if timeoutSeconds > 0 {
            _ = try runLaunchctl(["kill", "SIGTERM", target])
            let deadline = ContinuousClock.now.advanced(by: .seconds(timeoutSeconds))
            while isProcessAlive(pid), ContinuousClock.now < deadline {
                sleepMilliseconds(200)
            }
        }
        if isProcessAlive(pid) {
            timedOut = true
            _ = try runLaunchctl(["kill", "SIGUSR1", target])
            let graceDeadline = ContinuousClock.now.advanced(by: .seconds(max(1, cutShortGraceSeconds)))
            while isProcessAlive(pid), ContinuousClock.now < graceDeadline {
                sleepMilliseconds(200)
            }
            if isProcessAlive(pid) {
                throw ConfigurationError(
                    message:
                        "daemon (pid \(pid)) did not exit within \(timeoutSeconds + max(1, cutShortGraceSeconds)) s")
            }
        }
        return timedOut
    }

    /// The process of the running daemon, from launchd, or nil when none runs.
    public static func servicePID() -> Int32? {
        guard let details = try? LaunchAgent.launchctl("print", LaunchAgent.domain + "/" + LaunchAgent.label),
            details.contains("state = running")
        else { return nil }
        return processIdentifier(details)
    }

    /// The `pid = N` line of `launchctl print`.
    static func processIdentifier(_ details: String) -> Int32? {
        for line in details.split(separator: "\n") {
            let parts = line.split(separator: "=", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
            if parts.count == 2, parts[0] == "pid", let pid = Int32(parts[1]) { return pid }
        }
        return nil
    }

    /// The memory a process uses as macOS counts it (the physical footprint, as `footprint` shows it).
    static func footprintBytes(_ pid: Int32) -> UInt64? {
        var info = rusage_info_v4()
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(pid, RUSAGE_INFO_V4, $0) }
        }
        return result == 0 ? info.ri_phys_footprint : nil
    }
}
