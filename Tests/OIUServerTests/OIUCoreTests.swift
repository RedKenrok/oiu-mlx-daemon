import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// The order-preserving JSON type, which keeps prompts identical to Python's.
struct OrderedJSONTests {
    @Test func keepsKeyOrder() throws {
        let text = #"{"type":"object","properties":{"z":1,"a":[true,null,2.5]},"name":"bash"}"#
        #expect(try OrderedJSON.parse(text).serialized == text)
    }

    @Test func decodesAndEncodesEscapes() throws {
        let value = try OrderedJSON.parse(#""tab\t quote\" emoji 😀 é""#)
        #expect(value == .string("tab\t quote\" emoji 😀 é"))
        #expect(value.serialized == #""tab\t quote\" emoji 😀 é""#)
    }

    @Test func refusesBrokenJSON() {
        for text in [#"{"a":}"#, "[1,2", "tru", #"{"a":1} x"#, String(repeating: "[", count: 200)] {
            #expect(throws: JSONParseError.self) { try OrderedJSON.parse(text) }
        }
    }
}

/// Turning OpenAI requests into chat template input.
struct ChatRequestTests {
    func parse(_ text: String) throws -> ChatRequest {
        try ChatRequest.parse(Data(text.utf8))
    }

    @Test func parsesToolCallArgumentsIntoObjectsForQwenOnly() throws {
        let parsed = try parse(
            #"""
            {"model":"m","messages":[{"role":"user","content":"hi"},
             {"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function",
              "function":{"name":"bash","arguments":"{\"commands\":[\"ls\"],\"verbatim\":null}"}},
              {"id":"d","type":"function","function":{"name":"bash","arguments":"not json"}}]}]}
            """#)
        // Generic models keep tool-call arguments as sent.
        let genericCalls = try #require(GenericFamily().adapt(parsed).messages[1]["tool_calls"]?.array)
        #expect(genericCalls[0]["function"]?["arguments"]?.string == #"{"commands":["ls"],"verbatim":null}"#)
        // Qwen models parse tool-call arguments into objects.
        let qwenCalls = try #require(Qwen35Family().adapt(parsed).messages[1]["tool_calls"]?.array)
        #expect(qwenCalls[0]["function"]?["arguments"]?.serialized == #"{"commands":["ls"],"verbatim":null}"#)
        #expect(qwenCalls[1]["function"]?["arguments"]?.serialized == #"{"arguments":"not json"}"#)
    }

    @Test func turnsLaterSystemMessagesIntoUserMessagesForQwenOnly() throws {
        let parsed = try parse(
            #"""
            {"model":"m","messages":[{"role":"system","content":"a"},{"role":"user","content":"b"},
             {"role":"system","content":"c"}]}
            """#)
        #expect(GenericFamily().adapt(parsed).messages.map { $0["role"]?.string } == ["system", "user", "system"])
        #expect(Qwen35Family().adapt(parsed).messages.map { $0["role"]?.string } == ["system", "user", "user"])
    }

    @Test func mapsEffortToThinking() throws {
        let template = "{% if enable_thinking %}<think>{% endif %}"
        let plain = try parse(#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#)
        #expect(Qwen35Family().templateArguments(for: plain, templateSource: template).arguments.isEmpty)
        let high = try parse(#"{"model":"m","reasoning_effort":"high","messages":[{"role":"user","content":"x"}]}"#)
        #expect(
            Qwen35Family().templateArguments(for: high, templateSource: template).arguments["enable_thinking"]
                == .bool(true))
        let none = try parse(#"{"model":"m","reasoning_effort":"none","messages":[{"role":"user","content":"x"}]}"#)
        #expect(
            Qwen35Family().templateArguments(for: none, templateSource: template).arguments["enable_thinking"]
                == .bool(false))
    }

    @Test func defaultsFollowTheMacsMemory() {
        let gigabyte: UInt64 = 1 << 30
        #expect(Configuration.memoryDefaults(totalRAM: 8 * gigabyte) == (32_768, .megabytes(512), 512))
        #expect(Configuration.memoryDefaults(totalRAM: 24 * gigabyte) == (32_768, .megabytes(512), 512))
        #expect(Configuration.memoryDefaults(totalRAM: 32 * gigabyte) == (65_536, .gigabytes(2), 2048))
        #expect(Configuration.memoryDefaults(totalRAM: 64 * gigabyte) == (65_536, .gigabytes(4), 2048))
        #expect(Configuration.memoryDefaults(totalRAM: 128 * gigabyte) == (65_536, .gigabytes(8), 2048))
    }

    @Test func mapsEffortToQwen4Levels() {
        let levels = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "unknown"].map {
            PromptRenderer.templateEffort($0)
        }
        #expect(levels == ["off", "off", "low", "high", "high", "xhigh", "xhigh", nil])
    }

    @Test func readsBothMaxTokenFields() throws {
        #expect(try parse(#"{"model":"m","max_tokens":7,"messages":[{"role":"user","content":"x"}]}"#).maxTokens == 7)
        #expect(
            try parse(#"{"model":"m","max_completion_tokens":9,"messages":[{"role":"user","content":"x"}]}"#).maxTokens
                == 9)
    }

    @Test func refusesImagesAndBadRequests() {
        #expect(throws: APIError.self) {
            try parse(#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#)
        }
        #expect(throws: APIError.self) { try parse(#"{"model":"m","messages":[]}"#) }
        #expect(throws: APIError.self) { try parse(#"{"messages":[{"role":"user","content":"x"}]}"#) }
    }
}

/// The queue in front of the model.
struct SchedulerTests {
    /// Header writes can delay every request before it starts waiting.
    @Test func refusesWhenTheQueueIsFull() async throws {
        let scheduler = Scheduler(capacity: 1)
        let first = try await scheduler.admit()
        let second = try await scheduler.admit()
        await #expect(throws: APIError.self) { _ = try await scheduler.admit() }
        await scheduler.release(first)
        await scheduler.release(second)
    }

    /// A later request can finish its headers first. Only the time it spends blocked counts.
    @Test func runsWaitingRequestsInOrder() async throws {
        let scheduler = Scheduler(capacity: 1)
        let first = try await scheduler.admit()
        let second = try await scheduler.admit()
        async let blocked = second.wait()
        try await Task.sleep(for: .milliseconds(50))
        #expect(try await first.wait() == 0)
        await scheduler.release(first)
        let elapsed = try await blocked
        #expect(elapsed > 0)
        await scheduler.release(second)
    }

    /// A cancelled waiter must free exactly one reservation.
    @Test func leavesTheQueueWhenCancelled() async throws {
        let scheduler = Scheduler(capacity: 1)
        let first = try await scheduler.admit()
        let second = try await scheduler.admit()
        let waiting = Task { try await second.wait() }
        waiting.cancel()
        await #expect(throws: CancellationError.self) { _ = try await waiting.value }
        await scheduler.release(second)
        let replacement = try await scheduler.admit()
        await #expect(throws: APIError.self) { _ = try await scheduler.admit() }
        await scheduler.release(first)
        #expect(try await replacement.wait() == 0)
        await scheduler.release(replacement)
    }
}

@Test func comparesKeysInConstantTime() {
    #expect(constantTimeEqual(Array("secret".utf8), Array("secret".utf8)))
    #expect(!constantTimeEqual(Array("secret".utf8), Array("secreT".utf8)))
    #expect(!constantTimeEqual(Array("secret".utf8), Array("secret2".utf8)))
}

/// The settings that control the idle exit and the cache directory.
struct ConfigurationTests {
    /// Both file formats must preserve the privacy setting and allow an explicit override.
    @Test(arguments: [true, false])
    func readsRecordingBooleans(enabled: Bool) throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let legacy = directory.appendingPathComponent("config.json")
        try Data(#"{"model":"/legacy","record_requests":\#(enabled)}"#.utf8).write(to: legacy)
        let fallback = try Configuration.load(arguments: [], directory: directory)
        #expect(fallback.recordRequests == enabled)
        let file = directory.appendingPathComponent("config.toml")
        let settings = """
            model = '/current'
            context_window = 32_768 # tokens
            record_requests = \(enabled)
            [tls]
            port = 8443
            certificate = 'cert.pem'
            key = 'key.pem'
            api_key_file = '~/secret'
            """
        try Data(settings.utf8).write(to: file)
        let current = try Configuration.load(arguments: [], directory: directory)
        #expect(current.model == "/current")
        #expect(current.contextWindow == 32768)
        #expect(current.recordRequests == enabled)
        #expect(current.tls?.port == 8443)
        #expect(current.tls?.apiKeyFile == Configuration.expand("~/secret"))
        let overridden = try Configuration.load(
            arguments: ["--config", file.path, "--record-requests", String(!enabled), "--tls-port", "9443"])
        #expect(overridden.recordRequests == !enabled)
        #expect(overridden.tls?.port == 9443)
        #expect(overridden.tls?.certificate == "cert.pem")
        let explicit = try Configuration.load(arguments: ["--config", legacy.path], directory: directory)
        #expect(explicit.model == "/legacy")
        #expect(explicit.tls == nil)
    }

    /// A broken TOML file must never silently select an old model or recording policy.
    @Test func reportsInvalidTOML() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model":"/legacy"}"#.utf8).write(to: directory.appendingPathComponent("config.json"))
        try Data("model = ".utf8).write(to: directory.appendingPathComponent("config.toml"))
        #expect(throws: ConfigurationError.self) {
            try Configuration.load(arguments: [], directory: directory)
        }
    }

    @Test func readsCacheSettings() throws {
        let configuration = try Configuration.load(arguments: [
            "--config", "/nonexistent", "--model", "/m", "--memory-cache", "64MB", "--snapshot-interval", "0",
            "--disk-cache", "0",
        ])
        #expect(configuration.memoryCache == .megabytes(64))
        #expect(configuration.snapshotInterval == 0)
        #expect(configuration.diskCache == .gigabytes(0))
    }

    @Test func readsTheDraftSettings() throws {
        let base = ["--config", "/nonexistent", "--model", "/m"]
        let defaults = try Configuration.load(arguments: base)
        #expect(defaults.mtpDrafts == 1)
        #expect(defaults.mtp && defaults.copyDrafts)
        #expect(try Configuration.load(arguments: base + ["--mtp-drafts", "3"]).mtpDrafts == 3)
        for (list, methods) in [("mtp", ["mtp"]), ("copy", ["copy"]), ("copy,mtp", ["mtp", "copy"]), ("none", [])] {
            #expect(try Configuration.load(arguments: base + ["--drafting", list]).drafting == methods, "\(list)")
        }
        #expect(throws: ConfigurationError.self) { try Configuration.load(arguments: base + ["--mtp-drafts", "16"]) }
        #expect(throws: ConfigurationError.self) { try Configuration.load(arguments: base + ["--drafting", "yes"]) }
    }

    @Test func readsExitAfterAndCacheDirectory() throws {
        let configuration = try Configuration.load(arguments: [
            "--config", "/nonexistent", "--model", "/m", "--exit-after", "30", "--cache-directory", "/tmp/c",
        ])
        #expect(configuration.exitAfter.seconds == 30)
        #expect(configuration.cacheDirectory == "/tmp/c")
    }

    @Test func refusesAnIdleTimeBelowLaunchdsThrottle() {
        #expect(throws: ConfigurationError.self) {
            try Configuration.load(arguments: ["--config", "/nonexistent", "--model", "/m", "--exit-after", "5"])
        }
    }
}

/// The lock that keeps two daemons from sharing a cache directory.
struct CacheLockTests {
    @Test func refusesASecondHolder() throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: "oiu-lock-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: directory) }
        // flock locks belong to an open file, so a second open in the same process conflicts like a second daemon.
        do {
            let first = try CacheLock(directory: directory)
            _ = withExtendedLifetime(first) {
                #expect(throws: ConfigurationError.self) { try CacheLock(directory: directory) }
            }
        }
        // The first lock ends with its object, so the directory is free again.
        _ = try CacheLock(directory: directory)
    }

    /// A folder that another program made with open permissions becomes private.
    @Test func makesAnExistingFolderPrivate() throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: "oiu-mode-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: directory) }
        try FileManager.default.createDirectory(
            atPath: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o755])
        _ = try CacheLock(directory: directory)
        let mode = try FileManager.default.attributesOfItem(atPath: directory)[.posixPermissions] as? NSNumber
        #expect(mode?.intValue == 0o700)
    }
}

/// The count of active generations behind the idle unload and exit timers.
struct IdleMonitorTests {
    @Test func waitsWhileAGenerationIsActive() async throws {
        let monitor = IdleMonitor()
        monitor.generationStarted()
        let waiter = Task { await monitor.waitUntilIdle(for: 0.1) }
        try await Task.sleep(for: .milliseconds(300))
        // The waiter cannot have returned, because a generation is still active.
        let finishedAt: ContinuousClock.Instant = .now
        monitor.generationFinished()
        await waiter.value
        #expect(finishedAt.duration(to: .now).secondsDouble >= 0.09)
    }

    @Test func aRestartDoesNotCountTheTimeBefore() async throws {
        let monitor = IdleMonitor()
        // Stands for a model load that takes longer than the idle time.
        try await Task.sleep(for: .milliseconds(200))
        monitor.restart()
        let restartedAt: ContinuousClock.Instant = .now
        await monitor.waitUntilIdle(for: 0.1)
        #expect(restartedAt.duration(to: .now).secondsDouble >= 0.09)
    }
}

/// The LaunchAgent that starts the daemon on demand.
struct LaunchAgentTests {
    @Test func declaresBothSocketsWithAbsolutePaths() throws {
        let configuration = try Configuration.load(arguments: [
            "--config", "/nonexistent", "--model", "/m", "--socket", "/tmp/o.sock", "--tls-port", "8443",
            "--tls-certificate", "/c", "--tls-key", "/k", "--tls-api-key-file", "/a",
        ])
        let list = try LaunchAgent.propertyList(
            configuration: configuration, program: "/bin/oiu", arguments: ["--model", "/m"])
        #expect(list["ProgramArguments"] as? [String] == ["/bin/oiu", "serve", "--model", "/m"])
        #expect(list["KeepAlive"] as? Bool == false)
        let sockets = try #require(list["Sockets"] as? [String: Any])
        let unix = try #require(sockets[LaunchdSockets.unixName] as? [String: Any])
        #expect(unix["SockPathName"] as? String == "/tmp/o.sock")
        let httpsEntries = try #require(sockets[LaunchdSockets.httpsName] as? [[String: Any]])
        #expect(httpsEntries.map { $0["SockNodeName"] as? String } == ["127.0.0.1", "::1"])
        #expect(httpsEntries.allSatisfy { $0["SockServiceName"] as? String == "8443" })
        // launchd refuses a property list it cannot read, so the contents must serialise.
        _ = try PropertyListSerialization.data(fromPropertyList: list, format: .xml, options: 0)
    }
}

/// The choice of how much of a prompt an entry can supply.
struct PromptCacheLookupTests {
    @Test func reusesTheLongestSnapshotWithinTheSharedStart() {
        let entry = [1, 2, 3, 4, 5, 6]
        #expect(
            PromptCache.reusableLength(entryTokens: entry, restorableLengths: [2, 4], prompt: [1, 2, 3, 4, 9, 9]) == 4)
        #expect(
            PromptCache.reusableLength(entryTokens: entry, restorableLengths: [2, 5], prompt: [1, 2, 3, 4, 9, 9]) == 2)
        #expect(PromptCache.reusableLength(entryTokens: entry, restorableLengths: [5], prompt: [7, 2, 3]) == 0)
    }

    @Test func reusesAnyLengthWhenEveryLayerCanBeCutBack() {
        #expect(
            PromptCache.reusableLength(entryTokens: [1, 2, 3, 4], restorableLengths: nil, prompt: [1, 2, 3, 8]) == 3)
    }

    @Test func leavesOneTokenToRead() {
        // The model must read at least one token to predict the next one.
        #expect(PromptCache.reusableLength(entryTokens: [1, 2, 3], restorableLengths: nil, prompt: [1, 2, 3]) == 2)
        #expect(PromptCache.reusableLength(entryTokens: [1, 2, 3], restorableLengths: [3], prompt: [1, 2, 3]) == 0)
    }

    /// An attention cache that has read `count` tokens, which can go back to any length without snapshots.
    static func attentionLayer(count: Int) -> KVCacheSimple {
        let layer = KVCacheSimple()
        _ = layer.update(keys: MLXArray.zeros([1, 1, count, 4]), values: MLXArray.zeros([1, 1, count, 4]))
        return layer
    }

    @Test func continuesAnEntryWhoseRequestWasCancelled() throws {
        let cache = PromptCache(budget: 0)
        let first = cache.lease(tokens: Array(1...10), key: nil) { [Self.attentionLayer(count: 0)] }
        // The request stopped after 6 of its 10 tokens, before the point where
        // its conversation would resume.
        first.entry.resumeLength = 9
        first.entry.layers = [Self.attentionLayer(count: 6)]
        first.entry.tokens = Array(1...6)
        cache.store(first.entry)

        let retry = cache.lease(tokens: Array(1...10), key: nil) { [Self.attentionLayer(count: 0)] }
        #expect(retry.decision == .hit)
        #expect(retry.reused == 6)
        #expect(retry.entry === first.entry)
    }

    /// An entry whose layers can all be cut back still needs the model state at the length it
    /// resumes from. With an image before position 100 and states at 100 and 200, a prompt that
    /// shares 150 tokens resumes at 100, where the state is.
    @Test func resumesOnlyWhereTheModelStateWasKept() throws {
        let cache = PromptCache(budget: Int.max)
        let first = cache.lease(tokens: Array(1...250), key: nil) { [Self.attentionLayer(count: 0)] }
        first.entry.layers = [Self.attentionLayer(count: 250)]
        first.entry.tokens = Array(1...250)
        for length in [100, 200] {
            var state = LMOutput.State()
            state[LMOutput.Key<MLXArray>("test.positionDeltas")] = MLXArray(Int32(length))
            first.entry.states[length] = state
        }
        cache.store(first.entry)

        let next = cache.lease(tokens: Array(1...150) + [999, 998], key: nil) { [Self.attentionLayer(count: 0)] }
        #expect(next.reused == 100)
        #expect(next.entry.states[100] != nil)
    }

    @Test func keepsOnlyTheSnapshotsALaterRequestCanResumeFrom() throws {
        let entry = PromptCache.Entry(layers: [Self.attentionLayer(count: 0)])
        for length in [2, 4, 6] {
            entry.tokens = Array(1...length)
            entry.takeSnapshot()
        }
        entry.keepSnapshots(at: [2, 6])
        #expect(entry.snapshots.map(\.length) == [2, 6])
    }

    /// With no room for optional snapshots, the request still continues from the live layers,
    /// so the position state and the head's boundary at the live length must stay.
    @Test func keepsTheStateAtTheLiveLengthWithoutItsSnapshot() throws {
        let entry = PromptCache.Entry(layers: [Self.attentionLayer(count: 10)])
        entry.tokens = Array(1...10)
        let drafter = PromptCache.Drafter(layers: [CacheList(Self.attentionLayer(count: 9))])
        drafter.boundaries = [4: MLXArray.zeros([1, 1, 8]), 10: MLXArray.ones([1, 1, 8])]
        entry.drafter = drafter
        for length in [4, 8, 10] {
            var state = LMOutput.State()
            state[LMOutput.Key<MLXArray>("test.anchor")] = MLXArray(Int32(length))
            entry.states[length] = state
        }
        entry.keepSnapshots(at: [4])
        #expect(entry.states.keys.sorted() == [4, 10])
        #expect(drafter.boundaries.keys.sorted() == [4, 10])
    }

    @Test func cutsBackACacheListToTheReusedLength() throws {
        // A CacheList reports an offset of 0; its children must still go back to the reused length.
        let list = CacheList(Self.attentionLayer(count: 10), Self.attentionLayer(count: 10))
        let entry = PromptCache.Entry(layers: [list])
        entry.tokens = Array(1...10)
        let branch = entry.branch(at: 6)
        #expect((branch.layers[0] as? CacheList)?[0].offset == 6)
        #expect(list[0].offset == 10)
        entry.restore(to: 4)
        #expect(list[0].offset == 4)
        #expect(list[1].offset == 4)
    }

    @Test func keepsTheMTPHeadCacheOneTokenBehind() throws {
        // After 10 tokens the head holds 9, and it can only continue where the streams were kept.
        let entry = PromptCache.Entry(layers: [Self.attentionLayer(count: 10)])
        entry.tokens = Array(1...10)
        let drafter = PromptCache.Drafter(layers: [CacheList(Self.attentionLayer(count: 9))])
        drafter.boundaries = [
            4: MLXArray.zeros([1, 1, 8]), 6: MLXArray.zeros([1, 1, 8]), 10: MLXArray.ones([1, 1, 8]),
        ]
        entry.drafter = drafter

        let branch = entry.branch(at: 6)
        #expect(branch.drafter?.heldTokens == 5)
        #expect(branch.drafter?.boundaries.keys.sorted() == [4, 6])
        #expect(drafter.heldTokens == 9)
        #expect(entry.branch(at: 5).drafter == nil)

        entry.keepSnapshots(at: [4, 10])
        #expect(drafter.boundaries.keys.sorted() == [4, 10])
        entry.restore(to: 6)
        #expect(entry.drafter == nil)
    }

    @Test func dropsAnEntryThatHoldsNoTokens() throws {
        let cache = PromptCache(budget: 1 << 30)
        let lease = cache.lease(tokens: [1, 2, 3], key: nil) { [Self.attentionLayer(count: 0)] }
        cache.store(lease.entry)
        #expect(cache.entries.isEmpty)
    }
}
