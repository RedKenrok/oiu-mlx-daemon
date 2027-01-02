import Darwin
import Foundation
import MLX
import OIUConfig
import OIUPrompt
import OIUProtocol

/// `oiu calibrate`: finds the longest prompt that fits in the GPU's memory on this Mac, and saves
/// a share of it as the model's `context_window`.
///
/// The limit depends on the Mac, the wired memory limit and the model, so no default fits every
/// case. Above it, the GPU runs out of memory part way through a prompt. The daemon answers such
/// a request with an error, but the client then waited minutes for nothing. A context window
/// below the limit makes the daemon refuse the prompt at once, before it reads it.
public enum Calibration {
    /// Room for the answer that every try generates after its prompt.
    static let answerTokens = 512
    /// The search stops when the last passing and the first failing length are this close.
    static let resolution = 4096
    /// The share of the measured limit that is saved. The limit moves with the memory that other
    /// programs hold and with the tokens of the prompt, so the saved window leaves room for that.
    static let share = 0.95
    /// Growth of swap that ends the search, so a try never pushes the Mac into heavy swapping.
    static let swapLimit = 2 << 30
    /// Short probe token length for the fast two-point calibration method.
    static let fastShortProbeTokens = 2_048
    /// Long probe token length for the fast two-point calibration method.
    static let fastLongProbeTokens = 8_192

    public static let usage = CalibrationMetadata.usage

    /// Checks that no LaunchAgent or hand-started daemon is running, takes `CacheLock` first, and
    /// only probes the Unix socket when no LaunchAgent plist is installed so an asleep LaunchAgent
    /// is never woken by `connect()`.
    public static func acquireExclusiveDaemonLock(
        model: Configuration,
        isLaunchAgentInstalled: () -> Bool = { false },
        servicePID: () -> Int32? = { nil },
        otherModelPrograms: () -> [String] = { Calibration.otherModelPrograms() },
        socketAnswers: (String) -> Bool = { SocketFile.socketAnswers($0) }
    ) throws -> CacheLock {
        if let pid = servicePID() {
            throw ConfigurationError(
                message:
                    "the LaunchAgent daemon (pid \(pid)) is running. Run oiu unload first, then run oiu calibrate again"
            )
        }
        let others = otherModelPrograms()
        guard others.isEmpty else {
            throw ConfigurationError(
                message:
                    "other programs that load models are running: \(others.joined(separator: ", ")). Quit them first"
            )
        }
        // Take CacheLock before probing anything so a daemon on this cache directory cannot overlap.
        let lock = try CacheLock(directory: model.cacheDirectory)
        // Only probe the socket when no LaunchAgent is installed, because connecting to a launchd
        // socket wakes an asleep LaunchAgent.
        if !isLaunchAgentInstalled(), socketAnswers(model.socket) {
            throw ConfigurationError(
                message:
                    "the daemon is running on \(model.socket). Wait until it exits by itself (exit_after), or stop it, and run oiu calibrate again"
            )
        }
        return lock
    }

    /// Runs the command: checks that no other model program runs, loads the model, searches
    /// the limit, and saves it unless `--dry-run` is given.
    public static func run(
        arguments: [String],
        installedPropertyList: [String: Any]? = nil,
        isLaunchAgentInstalled: () -> Bool = { false },
        servicePID: () -> Int32? = { nil }
    ) async throws {
        var words = arguments
        let dryRun = words.contains("--dry-run")
        words.removeAll { $0 == "--dry-run" }
        let thorough = words.contains("--thorough")
        words.removeAll { $0 == "--thorough" }
        var explicit: String?
        if let index = words.firstIndex(of: "--config") {
            guard index + 1 < words.count else { throw ConfigurationError(message: "missing --config path") }
            explicit = Configuration.expand(words[index + 1])
            words.removeSubrange(index...index + 1)
        } else if let index = words.firstIndex(where: { $0.hasPrefix("--config=") }) {
            let value = String(words[index].dropFirst("--config=".count))
            guard !value.isEmpty else { throw ConfigurationError(message: "missing --config path") }
            explicit = Configuration.expand(value)
            words.remove(at: index)
        }
        guard words.count <= 1, !(words.first?.hasPrefix("-") ?? false) else {
            throw ConfigurationError(message: usage)
        }
        let settings = try Settings(explicit: explicit, installed: installedPropertyList)
        let catalog = try ModelCatalog(settings.configuration)
        let model = try choose(words.first, from: catalog)

        // While the lock is held, a daemon that launchd starts for a client exits at once, so it
        // cannot load a second copy of the model next to this one.
        let lock = try acquireExclusiveDaemonLock(
            model: model, isLaunchAgentInstalled: isLaunchAgentInstalled, servicePID: servicePID)
        defer { withExtendedLifetime(lock) {} }

        var trial = model
        // Random prompts must not reach the disk cache, and only the try itself may hold memory.
        trial.diskCache = .zero
        trial.memoryCache = .zero
        // A fixed step: with streamed experts, a longer step for the longer probe would count as growth per token. The longest prompts have no room for a longer step anyway.
        trial.sources["prefill_step_size"] = "calibration"
        let modelDirectory = URL(fileURLWithPath: model.model)
        let checkpointLimit = ModelCatalog.declaredContextLimit(modelDirectory) ?? 1 << 20
        let effectiveAnswer = effectiveAnswerTokens(forCheckpointLimit: checkpointLimit)
        print("Loading \(model.resolvedModelID)")
        fflush(stdout)
        // The daemon shrinks the experts for a long prompt, so the longest prompt meets as few of them as that allows.
        let engine = try await Engine.load(trial, keepsFewestExperts: true)
        let tokenSampler = randomTokenSampler(for: modelDirectory)
        let swapAtStart = swapUsed()
        let workingSet = GPU.maxRecommendedWorkingSetBytes() ?? 0
        print(
            String(
                format: "GPU working set %.1f GB. Each try reads a prompt of random tokens and writes %d tokens.",
                Double(workingSet) / 1e9, effectiveAnswer))
        fflush(stdout)

        /// One try: whether a prompt of `tokens` tokens and its full `effectiveAnswer`-token answer fit.
        func fits(_ tokens: Int) async throws -> Bool {
            let started: ContinuousClock.Instant = .now
            let prompt = RenderedPrompt(
                tokens: (0..<tokens).map { _ in tokenSampler() }, primedReasoning: false)
            let request = try ChatRequest.parse(
                Data(#"{"model": "calibrate", "messages": [{"role": "user", "content": "x"}], "temperature": 0}"#.utf8))
            var passed = true
            do {
                let summary = try await engine.generate(prompt: prompt, request: request, maxTokens: effectiveAnswer) {
                    _ in
                }
                // Random-token prompts frequently stop early on EOS or the loop detector;
                // only an MLX memory error, cancellation, or zero generated tokens means the trial did not fit.
                if summary.generatedTokens == 0 || summary.finish == .cancelled {
                    passed = false
                }
            } catch let error as APIError where error.code == "insufficient_memory" {
                passed = false
            }
            await engine.releaseCaches()
            let swapGrowth = swapUsed() - swapAtStart
            print(
                String(
                    format: "  %7d tokens: %@ in %.0f s, swap %+.1f GB", tokens, passed ? "fits" : "does not fit",
                    started.duration(to: .now).secondsDouble, Double(swapGrowth) / 1e9))
            fflush(stdout)
            if swapGrowth > swapLimit {
                throw ConfigurationError(message: "swap grew by more than 2 GB, so the search stopped")
            }
            return passed
        }

        /// Runs one probe prompt of `tokens` tokens and returns its measured peak memory and cache bytes.
        func measureProbe(_ tokens: Int) async throws -> ProbeMeasurement? {
            let started: ContinuousClock.Instant = .now
            Memory.peakMemory = 0
            let prompt = RenderedPrompt(
                tokens: (0..<tokens).map { _ in tokenSampler() }, primedReasoning: false)
            let request = try ChatRequest.parse(
                Data(#"{"model": "calibrate", "messages": [{"role": "user", "content": "x"}], "temperature": 0}"#.utf8))
            var passed = true
            do {
                _ = try await engine.generate(prompt: prompt, request: request, maxTokens: 1) { _ in }
            } catch let error as APIError where error.code == "insufficient_memory" {
                passed = false
            }
            // MLX counts a table that stays in the checkpoint file as active memory, but the table
            // takes no space in the GPU working set.
            let activeBytes = max(0, Memory.activeMemory - engine.backedTableBytes)
            let peakBytes = max(0, Memory.peakMemory - engine.backedTableBytes)
            let cacheBytes = engine.currentMemoryFacts.cachedBytes
            await engine.releaseCaches()
            let swapGrowth = swapUsed() - swapAtStart
            print(
                String(
                    format: "  probe %7d tokens: %@ in %.1f s (active %.2f GB, peak %.2f GB, cache %.2f GB)",
                    tokens, passed ? "ok" : "failed", started.duration(to: .now).secondsDouble,
                    Double(activeBytes) / 1e9, Double(peakBytes) / 1e9, Double(cacheBytes) / 1e9))
            fflush(stdout)
            if swapGrowth > swapLimit {
                throw ConfigurationError(message: "swap grew by more than 2 GB, so calibration stopped")
            }
            guard passed else { return nil }
            return ProbeMeasurement(
                tokens: tokens, activeBytes: activeBytes, peakBytes: peakBytes, cacheBytes: cacheBytes)
        }

        let result: (largestPrompt: Int, contextWindow: Int)
        if thorough {
            result = try await searchWindow(
                checkpointLimit: checkpointLimit, answerTokens: effectiveAnswer,
                resolution: resolution, share: share, fits: fits)
        } else {
            let maxPrompt = max(1, checkpointLimit - effectiveAnswer)
            let longTokens = min(fastLongProbeTokens, maxPrompt)
            let shortTokens = min(fastShortProbeTokens, max(1, longTokens / 4))
            if longTokens > shortTokens,
                let shortProbe = try await measureProbe(shortTokens),
                let longProbe = try await measureProbe(longTokens),
                workingSet > 0
            {
                result = try await estimateWindow(
                    shortProbe: shortProbe, longProbe: longProbe, workingSetBytes: workingSet,
                    checkpointLimit: checkpointLimit, answerTokens: effectiveAnswer,
                    share: share, confirm: fits)
            } else {
                print("Fast probes could not bracket this checkpoint; falling back to thorough search.")
                result = try await searchWindow(
                    checkpointLimit: checkpointLimit, answerTokens: effectiveAnswer,
                    resolution: resolution, share: share, fits: fits)
            }
        }
        let passing = result.largestPrompt
        let window = result.contextWindow
        print("Largest prompt that fit: \(passing) tokens. Context window: \(window) tokens.")

        let key = "models.\(model.folderName).context_window"
        if dryRun {
            print("Dry run: \(key) stays at \(model.contextWindow).")
            return
        }
        try Settings.edit(file: settings.file, arguments: [key, String(window)], unset: false)
        let checkpointFingerprint = try? checkpointFingerprintForCalibration(for: model)
        try Calibration.Record(
            contextWindow: window, largestPrompt: passing, workingSetBytes: workingSet,
            fingerprint: checkpointFingerprint, mtp: model.mtp, mtpDrafts: model.mtpDrafts,
            prefillStepSize: model.prefillStepSize, wireMemory: model.wireMemory, kvBits: model.kvBits,
            expertMemory: model.expertMemory, mtpExpertStreaming: model.mtpExpertStreaming
        )
        .save(folder: model.folderName, cacheDirectory: model.cacheDirectory)
        print("Saved \(key) = \(window) in \(settings.file.path) (was \(model.contextWindow)).")
        if model.sources["context_window"] == "flag" {
            print("The LaunchAgent sets --context-window, which wins over the file. Run oiu install again without it.")
        }
    }

    /// Memory measurement recorded after running one fast-calibration probe prompt.
    public struct ProbeMeasurement: Equatable, Sendable {
        public let tokens: Int
        public let activeBytes: Int
        public let peakBytes: Int
        public let cacheBytes: Int

        /// Creates a probe measurement snapshot.
        public init(tokens: Int, activeBytes: Int, peakBytes: Int, cacheBytes: Int) {
            self.tokens = tokens
            self.activeBytes = activeBytes
            self.peakBytes = peakBytes
            self.cacheBytes = cacheBytes
        }
    }

    /// Estimates the maximum fitting context window from two probe prompts (`shortProbe` and
    /// `longProbe`), then confirms with one full-answer try and lowers by 10% on failure.
    static func estimateWindow(
        shortProbe: ProbeMeasurement,
        longProbe: ProbeMeasurement,
        workingSetBytes: Int,
        checkpointLimit: Int,
        answerTokens: Int = Calibration.answerTokens,
        share: Double = Calibration.share,
        confirm: (Int) async throws -> Bool
    ) async throws -> (largestPrompt: Int, contextWindow: Int) {
        let effectiveAnswer = effectiveAnswerTokens(forCheckpointLimit: checkpointLimit)
        let maxPrompt = checkpointLimit - effectiveAnswer
        guard maxPrompt > 0, longProbe.tokens > shortProbe.tokens else {
            throw ConfigurationError(message: "checkpoint context limit (\(checkpointLimit)) is too small to calibrate")
        }
        let step = checkpointLimit >= 4096 ? 1024 : 1
        let tokenDelta = longProbe.tokens - shortProbe.tokens
        let peakSlope = max(0, longProbe.peakBytes - shortProbe.peakBytes)
        let cacheSlope = max(0, longProbe.cacheBytes - shortProbe.cacheBytes)
        let bytesPerToken = max(1, max(peakSlope, cacheSlope) / tokenDelta)
        let fixedBytes = max(0, shortProbe.peakBytes - bytesPerToken * shortProbe.tokens)
        let availableForTokens = max(0, workingSetBytes - fixedBytes)
        let rawTotalTokens = availableForTokens / bytesPerToken
        // The long probe fitted, so a lower estimate would contradict the measurement.
        let estimatedLargestPrompt = min(maxPrompt, max(longProbe.tokens, rawTotalTokens - effectiveAnswer))
        let scaledWindow = Int(Double(estimatedLargestPrompt + effectiveAnswer) * share) / step * step
        var window = min(max(effectiveAnswer + 1, scaledWindow), checkpointLimit)

        // Try the linear estimate first, then one 10% step-down for near-misses.
        if try await confirm(window - effectiveAnswer) {
            return (largestPrompt: max(1, window - effectiveAnswer), contextWindow: window)
        }
        let loweredWindow = Int(Double(window) * 0.90) / step * step
        if loweredWindow > effectiveAnswer, loweredWindow < window,
            try await confirm(loweredWindow - effectiveAnswer)
        {
            return (largestPrompt: max(1, loweredWindow - effectiveAnswer), contextWindow: loweredWindow)
        }
        // When non-linear memory growth (such as quantized prefill attention scores) causes a large
        // overestimate, binary-search step-aligned windows below the failed step-down instead of
        // stepping down 10% at a time.
        let effectiveResolution = min(resolution, max(1, maxPrompt / 4))
        var passingWindow = 0
        var failingWindow = min(window, loweredWindow)
        var tried: Set<Int> = [window, loweredWindow]
        while failingWindow - passingWindow > effectiveResolution {
            let rawMiddle = (passingWindow + failingWindow) / 2
            let middleWindow = step > 1 ? (rawMiddle / step * step) : rawMiddle
            guard middleWindow > max(effectiveAnswer, passingWindow), middleWindow < failingWindow,
                !tried.contains(middleWindow)
            else { break }
            tried.insert(middleWindow)
            if try await confirm(middleWindow - effectiveAnswer) {
                passingWindow = middleWindow
            } else {
                failingWindow = middleWindow
            }
        }
        guard passingWindow > effectiveAnswer else {
            throw ConfigurationError(
                message: "calibration could not confirm a stable context window above \(effectiveAnswer) tokens")
        }
        return (largestPrompt: max(1, passingWindow - effectiveAnswer), contextWindow: passingWindow)
    }

    /// Answer token budget for a checkpoint with `checkpointLimit`, shrinking cleanly for tiny windows.
    static func effectiveAnswerTokens(forCheckpointLimit checkpointLimit: Int) -> Int {
        checkpointLimit > answerTokens ? answerTokens : max(1, checkpointLimit / 4)
    }

    /// Searches for the largest prompt that fits within `checkpointLimit` and confirms a safe
    /// `share` of `(largestPrompt + answerTokens)` as the saved context window.
    static func searchWindow(
        checkpointLimit: Int,
        answerTokens: Int = Calibration.answerTokens,
        resolution: Int = Calibration.resolution,
        share: Double = Calibration.share,
        fits: (Int) async throws -> Bool
    ) async throws -> (largestPrompt: Int, contextWindow: Int) {
        let effectiveAnswer = checkpointLimit > answerTokens ? answerTokens : max(1, checkpointLimit / 4)
        let maxPrompt = checkpointLimit - effectiveAnswer
        guard maxPrompt > 0 else {
            throw ConfigurationError(message: "checkpoint context limit (\(checkpointLimit)) is too small to calibrate")
        }
        let step = checkpointLimit >= 4096 ? 1024 : 1
        let effectiveResolution = min(resolution, max(1, maxPrompt / 4))

        // Always run at least one valid trial, even when `checkpointLimit` is 4,096 or smaller.
        var passing = 0
        var failing = maxPrompt + 1
        var length = min(32_768, maxPrompt)
        var tried: Set<Int> = []
        func tryLength(_ candidate: Int) async throws -> Bool {
            tried.insert(candidate)
            return try await fits(candidate)
        }

        while length < failing {
            if try await tryLength(length) {
                passing = length
                if length == maxPrompt { break }
                length = min(length * 2, maxPrompt)
            } else {
                failing = length
            }
        }
        while failing - passing > effectiveResolution {
            let rawMiddle = (passing + failing) / 2
            let middle = step > 1 ? (rawMiddle / step * step) : rawMiddle
            guard middle > passing, middle < failing, !tried.contains(middle) else { break }
            if try await tryLength(middle) { passing = middle } else { failing = middle }
        }
        if passing == 0 {
            let floorCandidate = min(maxPrompt, max(1, effectiveResolution))
            if !tried.contains(floorCandidate), try await tryLength(floorCandidate) {
                passing = floorCandidate
            }
        }
        guard passing > 0 else {
            throw ConfigurationError(message: "not even \(min(maxPrompt, effectiveResolution)) tokens fit")
        }

        // A window at the edge of the limit may still fail now and then, so the saved window
        // is tried once and lowered with a strict lower bound until it passes.
        let initialWindow = Int(Double(passing + effectiveAnswer) * share) / step * step
        var window = min(max(effectiveAnswer + 1, initialWindow), checkpointLimit)
        while !(try await fits(window - effectiveAnswer)) {
            let lowered = Int(Double(window) * share) / step * step
            guard lowered > effectiveAnswer, lowered < window else {
                throw ConfigurationError(
                    message: "calibration could not confirm a stable context window above \(effectiveAnswer) tokens")
            }
            window = lowered
        }
        return (largestPrompt: passing, contextWindow: window)
    }

    /// The model to calibrate: the one named, or the only one.
    static func choose(_ name: String?, from catalog: ModelCatalog) throws -> Configuration {
        if let name {
            guard let model = catalog.model(named: name) else {
                throw ConfigurationError(message: "unknown model: \(name)")
            }
            return model
        }
        guard catalog.models.count == 1, let only = catalog.models.first else {
            let names = catalog.models.map(\.resolvedModelID).joined(separator: ", ")
            throw ConfigurationError(message: "name the model to calibrate, one of: \(names)")
        }
        return only
    }

    /// Other running programs that load models: another oiu, oMLX or mlx-lm. Two copies of a
    /// large model do not fit, and an overlap has crashed a 32 GB Mac.
    public static func otherModelPrograms() -> [String] {
        let checks: [(arguments: [String], name: String)] = [
            (["-x", "oiud"], "oiud"), (["-x", "oiu"], "oiu"),
            (["-x", "omlx-server"], "oMLX"), (["-f", "omlx serve"], "oMLX"),
            (["-f", "mlx_lm"], "mlx-lm"),
        ]
        var found: [String] = []
        for check in checks {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
            process.arguments = check.arguments
            let output = Pipe()
            process.standardOutput = output
            guard (try? process.run()) != nil else { continue }
            process.waitUntilExit()
            let pids = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                .split(separator: "\n").compactMap { Int32($0) }
                .filter { $0 != getpid() }
            if !pids.isEmpty, !found.contains(check.name) { found.append(check.name) }
        }
        return found
    }

    /// The number of ordinary tokens: the ids below the first added (special) token when positive,
    /// or the total non-special vocabulary size when a special token sits at ID 0. Always >= 1.
    static func regularTokenCount(_ folder: URL) -> Int {
        let fallback = 32_000
        if let data = try? Data(contentsOf: folder.appendingPathComponent("tokenizer.json")),
            let values = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        {
            let added = (values["added_tokens"] as? [[String: Any]]) ?? []
            let addedIDs = Set(added.compactMap { ($0["id"] as? NSNumber)?.intValue })
            if let minimum = addedIDs.min(), minimum > 0 {
                return minimum
            }
            if let model = values["model"] as? [String: Any], let vocab = model["vocab"] as? [String: Any] {
                let nonSpecial = vocab.values.compactMap { ($0 as? NSNumber)?.intValue }.filter {
                    !addedIDs.contains($0)
                }
                if !nonSpecial.isEmpty { return nonSpecial.count }
            }
            return fallback
        }
        if let count = TiktokenTokenizer.regularTokenCount(in: folder), count > 0 {
            return count
        }
        return fallback
    }

    /// Returns a sampler that draws random ordinary (non-special) token IDs for `folder`,
    /// safely handling tokenizers that place special tokens at ID 0 or scattered IDs.
    static func randomTokenSampler(for folder: URL) -> () -> Int {
        let fallback = 32_000
        if let data = try? Data(contentsOf: folder.appendingPathComponent("tokenizer.json")),
            let values = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        {
            let added = (values["added_tokens"] as? [[String: Any]]) ?? []
            let specialIDs = Set(added.compactMap { ($0["id"] as? NSNumber)?.intValue })
            if let minimum = specialIDs.min(), minimum > 0 {
                return { Int.random(in: 0..<minimum) }
            }
            if let model = values["model"] as? [String: Any], let vocab = model["vocab"] as? [String: Any] {
                let regularIDs = vocab.values.compactMap { ($0 as? NSNumber)?.intValue }.filter {
                    !specialIDs.contains($0)
                }
                if !regularIDs.isEmpty {
                    return { regularIDs.randomElement()! }
                }
            }
            let nonSpecialFallback = (0..<fallback).filter { !specialIDs.contains($0) }
            if !nonSpecialFallback.isEmpty {
                return { nonSpecialFallback.randomElement()! }
            }
        }
        let count = max(1, regularTokenCount(folder))
        return { Int.random(in: 0..<count) }
    }

    /// Bytes of swap in use.
    static func swapUsed() -> Int {
        var usage = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &usage, &size, nil, 0) == 0 else { return 0 }
        return Int(usage.xsu_used)
    }

    /// Calibration record stored in `calibration.json` (shared with `OIUConfig` so CLI tools do not import MLX).
    public typealias Record = CalibrationMetadata.Record

    /// Computes the checkpoint fingerprint for calibration matching (including any active drafter or template).
    public static func checkpointFingerprintForCalibration(for model: Configuration) throws -> String {
        try CalibrationMetadata.checkpointFingerprint(for: model)
    }

    /// Returns human-readable warnings for any calibrated model in `models` whose record no longer matches.
    public static func warnings(
        for models: [Configuration],
        workingSetBytes: Int? = GPU.maxRecommendedWorkingSetBytes()
    ) -> [String] {
        CalibrationMetadata.warnings(for: models, workingSetBytes: workingSetBytes)
    }

    /// The most tokens that fit in GPU memory at once, from this model's calibration: the
    /// longest prompt that fit plus its answer. Nil without a calibration, or when the GPU
    /// working set, checkpoint, or settings changed since calibration.
    static func residentTokenLimit(for model: Configuration) -> Int? {
        guard let record = Record.load(cacheDirectory: model.cacheDirectory)[model.folderName] else { return nil }
        let fingerprint = try? checkpointFingerprintForCalibration(for: model)
        guard
            record.mismatches(
                for: model, workingSetBytes: GPU.maxRecommendedWorkingSetBytes(), currentFingerprint: fingerprint
            ).isEmpty
        else { return nil }
        return record.largestPrompt + answerTokens
    }

    /// Logs a warning at load when the calibration record no longer matches the GPU working set,
    /// checkpoint fingerprint, or memory-affecting settings.
    static func checkRecord(for model: Configuration) {
        for message in warnings(for: [model]) {
            log(message)
        }
    }
}
