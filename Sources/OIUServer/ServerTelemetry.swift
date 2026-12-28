import Darwin
import Foundation
import OIUConfig
import OIUPrompt
import OIUProtocol

/// Request recording, operational metrics counters, footprint sampling, and log formatting for `Server`.
extension Server {
    /// Writes a request body to `requests` in the cache directory, named so the files sort in arrival order
    /// without colliding when multiple requests arrive in the same microsecond or the clock steps back.
    ///
    /// The cache directory is the only place where the daemon may write
    /// conversation content, and it belongs to the user only.
    func record(_ body: Data) {
        let directory = (configuration.cacheDirectory as NSString).appendingPathComponent("requests")
        try? FileManager.default.createDirectory(
            atPath: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let sequence = recordSequence.withLockedValue { value -> UInt64 in
            value &+= 1
            return value
        }
        let name = String(format: "%.6f-%06llu-%@.json", Date().timeIntervalSince1970, sequence, randomHex(4))
        FileManager.default.createFile(
            atPath: (directory as NSString).appendingPathComponent(name), contents: body,
            attributes: [.posixPermissions: 0o600])
        RecordedRequestsStore.prune(
            in: configuration.cacheDirectory,
            maxBytes: recordedRequestsMaxBytes,
            maxAgeSeconds: recordedRequestsMaxAgeSeconds)
    }

    /// Maps arbitrary URL paths to bounded endpoint names so unknown paths never inflate counter cardinality.
    static func normalizedMetricEndpoint(_ path: String) -> String {
        switch path {
        case "/health", "/v1/models", "/v1/chat/completions", "/v1/completions", "/v1/responses",
            "/v1/messages", "/v1/messages/count_tokens", "/v1/embeddings", "/v1/oiu/load", "/v1/oiu/unload",
            "/v1/oiu/metrics":
            return path
        default:
            return path.hasPrefix("/v1/models/") ? "/v1/models/{id}" : "other"
        }
    }

    /// Reads the current process physical memory footprint in MiB for peak memory tracking.
    static func currentFootprintMB() -> Int {
        var info = rusage_info_v4()
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0)
            }
        }
        return result == 0 ? Int(info.ri_phys_footprint >> 20) : 0
    }

    /// Records token, cache, speculative drafting, loop-stop, and peak-memory counters for one generation.
    func recordGenerationCounters(_ summary: GenerationSummary) {
        let footprintMB = Self.currentFootprintMB()
        state.recordCounters { counters in
            counters.promptTokens += summary.promptTokens
            counters.answerTokens += summary.generatedTokens
            switch summary.cacheDecision {
            case .miss: counters.cacheMisses += 1
            case .hit: counters.cacheHits += 1
            case .branch: counters.cacheBranches += 1
            case .disk: counters.cacheDiskHits += 1
            }
            counters.draftsProposed += summary.draftedTokens
            counters.draftsAccepted += summary.acceptedDraftTokens
            counters.copiesProposed += summary.copiedTokens
            counters.copiesAccepted += summary.acceptedCopiedTokens
            if summary.finish == .loop {
                counters.loopStops += 1
            }
            if footprintMB > counters.peakMemoryMB {
                counters.peakMemoryMB = footprintMB
            }
        }
    }

    /// Separate preparation from time spent waiting for the model so the log shows contention.
    func logRequest(
        preparationSeconds: Double, prompt: RenderedPrompt, queueSeconds: Double, summary: GenerationSummary,
        finishReason: String? = nil, note: String? = nil
    ) {
        let decodeRate = summary.generateSeconds > 0 ? Double(summary.generatedTokens) / summary.generateSeconds : 0
        var line = String(
            format:
                "request queue=%.2fs prompt=%d reused=%d prefill=%.2fs generated=%d reasoning=%d decode=%.1f/s finish=%@ cache=%@ prepare=%.2fs",
            queueSeconds, prompt.tokens.count, summary.reusedTokens, summary.promptSeconds, summary.generatedTokens,
            summary.reasoningTokens, decodeRate, finishReason ?? summary.finish.rawValue, summary.cache,
            preparationSeconds)
        // Only a generation with the MTP head drafts, so the field is left out otherwise.
        if summary.draftedTokens > 0 { line += " drafts=\(summary.acceptedDraftTokens)/\(summary.draftedTokens)" }
        if summary.copiedTokens > 0 { line += " copies=\(summary.acceptedCopiedTokens)/\(summary.copiedTokens)" }
        if summary.usedExperts > 0 {
            line += String(
                format: " expert_reads=%d/%d expert_read_gb=%.2f", summary.readExperts, summary.usedExperts,
                Double(summary.expertBytesRead) / 1e9)
        }
        if let note { line += " (\(note))" }
        log(line)
    }
}
