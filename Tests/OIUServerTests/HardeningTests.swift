import Foundation
import MLX
import MLXLMCommon
import NIOConcurrencyHelpers
import Testing
import Tokenizers

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// Minimal tokenizer stub for testing SegmentedEncoder retry and refusal behavior.
private final class StubMLXMTokenizer: PromptTokenizer, @unchecked Sendable {
    /// Encodes "<|im_end|>" to special token id 100 and everything else to plain token id 1.
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.contains("<|im_end|>") ? [1, 100, 2] : [1, 2]
    }

    /// Decodes token ids as empty text.
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }

    /// Returns special token id 100 for "<|endoftext|>".
    func convertTokenToId(_ token: String) -> Int? { token == "<|endoftext|>" ? 100 : nil }

    /// Returns nil for all reverse lookups.
    func convertIdToToken(_ id: Int) -> String? { nil }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    /// Unused in unit tests.
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Minimal plain tokenizer stub returning only non-special token ids.
private final class StubPlainTokenizer: PromptTokenizer, @unchecked Sendable {
    /// Encodes any text without special tokens.
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [10, 11, 12] }

    /// Decodes token ids as empty text.
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }

    /// Converts token to id.
    func convertTokenToId(_ token: String) -> Int? { nil }

    /// Converts id to token.
    func convertIdToToken(_ id: Int) -> String? { nil }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    /// Unused in unit tests.
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Tests covering hardening fixes across ModelHost, DiskCache, PromptCache, Configuration, ChatRequest,
/// LaunchAgent, SocketFile, and server helpers.
struct HardeningTests {
    /// An MLX error leaves the arrays it did not finish without memory. Reading one must give
    /// zeros instead of following a null pointer, so the token loop goes on until it sees the
    /// recorded failure and the request ends with an error instead of a crash. A buffer larger
    /// than Metal allows stands in for the out-of-memory error of a real decode step.
    ///
    /// That allocation fails while MLX encodes the step, which leaves the GPU stream's command
    /// buffer unusable, so the failing work runs on a stream of its own. In the daemon, Metal
    /// reports the out-of-memory error when it runs a command buffer, and the stream stays usable.
    @Test func readingAnArrayThatFailedGivesZerosAndMLXGoesOn() {
        let failure = MLXFailure()
        let (sum, firstValues) = Stream.withNewDefaultStream(device: .gpu) {
            withErrorHandler({ failure.record($0) }) {
                let failed = (MLXArray.ones([1 << 19, 1 << 19], type: Float.self) * 2).sum()
                let sum = failed.item(Float.self)
                let firstValues = (MLXArray.ones([1 << 19, 1 << 19], type: Float.self) + 1)[0, 0..<4]
                    .asArray(Float.self)
                return (sum, firstValues)
            }
        }
        #expect(failure.message != nil)
        #expect(sum == 0)
        #expect(firstValues == [0, 0, 0, 0])
        // MLX keeps working after the error.
        #expect((MLXArray([1, 2, 3] as [Float]) * 2).asArray(Float.self) == [2, 4, 6])
    }

    /// The zeros behind failed arrays are shared by every reader, so a reader must be able to read
    /// a large failed array in full, keep its pointer while it reads a second failed array, and read
    /// a view that walks backwards. The patch `mlx/zeros-for-arrays-without-a-buffer` hands out one
    /// read-only mapping for this, from its middle, so none of these reads leaves it or sees a
    /// pointer move.
    @Test func failedArraysShareZerosThatEveryReaderCanUse() {
        let failure = MLXFailure()
        let (small, smallAfterLarge, large, reversed) = Stream.withNewDefaultStream(device: .gpu) {
            withErrorHandler({ failure.record($0) }) {
                // A 1 TB input fails; its row sums would be 4 MB.
                let failedLarge = (MLXArray.ones([1 << 20, 1 << 18], type: Float.self) * 2).sum(axis: 1)
                let failedSmall = (MLXArray.ones([1 << 19, 1 << 19], type: Float.self) + 1)[0, 0..<4]
                let smallData = failedSmall.asData(access: .noCopy)
                let small = smallData.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let large = failedLarge.asArray(Float.self)
                let smallAfterLarge = smallData.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let reversed = failedLarge[.stride(by: -1)][0..<8].asArray(Float.self)
                return (small, smallAfterLarge, large, reversed)
            }
        }
        #expect(failure.message != nil)
        #expect(small == [0, 0, 0, 0])
        #expect(smallAfterLarge == [0, 0, 0, 0])
        #expect(large.count == 1 << 20)
        #expect(large.allSatisfy { $0 == 0 })
        #expect(reversed == Array(repeating: 0, count: 8))
        #expect((MLXArray([1, 2, 3] as [Float]) * 2).asArray(Float.self) == [2, 4, 6])
    }

    /// The patch `mlx/reuse-buffers-beside-file-backed-tables` counts the buffers that wrap memory
    /// the caller owns, such as a file-backed table, apart from MLX's own buffers. The tests build without `NDEBUG`, so MLX's asserts run:
    /// freeing a wrapped buffer checks that the count does not drop below zero, and the next MLX
    /// allocation checks that the count is not larger than all active memory. A count that does not
    /// go back down when a wrapped buffer is freed ends this test process.
    @Test func wrappedMemoryIsCountedOutWhenItIsFreed() throws {
        let page = Int(getpagesize())
        let length = 4 * page
        for _ in 0..<3 {
            // Page-aligned memory is wrapped without a copy, as a file-backed table is.
            guard
                let pointer = mmap(nil, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0),
                pointer != MAP_FAILED
            else { throw POSIXError(.ENOMEM) }
            var wrapped: MLXArray? = MLXArray(rawPointer: pointer, [length], dtype: .uint8) {
                munmap(pointer, length)
            }
            #expect(wrapped?.sum().asType(.int32).item(Int32.self) == 0)
            wrapped = nil
            // Memory that Metal cannot wrap, because it does not start on a page, is copied into a
            // buffer of MLX's own, which must stay out of the count.
            let block = UnsafeMutableRawPointer.allocate(byteCount: page + 8, alignment: page)
            block.initializeMemory(as: UInt8.self, repeating: 1, count: page + 8)
            var copied: MLXArray? = MLXArray(rawPointer: block + 8, [page], dtype: .uint8) {
                block.deallocate()
            }
            #expect(copied?.sum().asType(.int32).item(Int32.self) == Int32(page))
            copied = nil
            // An allocation of MLX's own runs the check of the count against active memory.
            #expect((MLXArray([1, 2, 3] as [Float]) * 2).asArray(Float.self) == [2, 4, 6])
        }
    }

    /// Creates a temporary directory cleaned up by the caller.
    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: "oiu-hardening-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    @Test func modelHostRestoresMemoryLimitAcrossSwitchesAndFailedLoads() async throws {
        let currentLimit = NIOLockedValueBox(16_000_000_000)
        let shouldFail = NIOLockedValueBox(false)
        // The buffer-pool cap of the loaded model, or nil while MLX's own limit applies.
        let bufferCap = NIOLockedValueBox<Int?>(nil)
        let host = ModelHost(
            readMemoryLimit: { currentLimit.withLockedValue { $0 } },
            writeMemoryLimit: { value in currentLimit.withLockedValue { $0 = value } },
            clearMLXCache: {},
            resetBufferCacheLimit: { bufferCap.withLockedValue { $0 = nil } },
            engineLoader: { configuration, _, baseline in
                if shouldFail.withLockedValue({ $0 }) {
                    // Simulate a loader that raised the limit before failing.
                    currentLimit.withLockedValue { $0 = baseline + 12_800_000_000 }
                    throw APIError.server("load failed")
                }
                let backed = configuration.resolvedModelID == "qwen4" ? 12_800_000_000 : 0
                // A real load caps the pool after its warm-up, under MLX's own limit.
                #expect(bufferCap.withLockedValue { $0 } == nil)
                bufferCap.withLockedValue { $0 = 1_000_000_000 }
                return FakeHostedEngine(backedTableBytes: backed)
            })

        var modelA = Configuration()
        modelA.model = "/tmp/qwen4"
        var modelB = Configuration()
        modelB.model = "/tmp/small"

        _ = try await host.loadHosted(for: modelA)
        #expect(currentLimit.withLockedValue { $0 } == 28_800_000_000)

        // Switching to a model with no backed tables restores the baseline.
        _ = try await host.loadHosted(for: modelB)
        #expect(currentLimit.withLockedValue { $0 } == 16_000_000_000)

        // Switching back to Qwen4 does not accumulate another +12.8 GB.
        _ = try await host.loadHosted(for: modelA)
        #expect(currentLimit.withLockedValue { $0 } == 28_800_000_000)

        // A failed load restores the baseline limit.
        shouldFail.withLockedValue { $0 = true }
        var modelC = Configuration()
        modelC.model = "/tmp/broken"
        await #expect(throws: APIError.self) {
            _ = try await host.loadHosted(for: modelC)
        }
        #expect(currentLimit.withLockedValue { $0 } == 16_000_000_000)
        #expect(bufferCap.withLockedValue { $0 } == nil)
        #expect(await host.loadedModel == nil)
    }

    @Test func modelHostStopInterruptsSuspendingLoad() async throws {
        let loadStarted = AsyncStream<Void>.makeStream()
        let releaseLoad = AsyncStream<Void>.makeStream()
        let fakeEngine = FakeHostedEngine(backedTableBytes: 4_000_000_000)
        let currentLimit = NIOLockedValueBox(16_000_000_000)

        let host = ModelHost(
            readMemoryLimit: { currentLimit.withLockedValue { $0 } },
            writeMemoryLimit: { value in currentLimit.withLockedValue { $0 = value } },
            clearMLXCache: {},
            engineLoader: { _, _, _ in
                loadStarted.continuation.yield()
                for await _ in releaseLoad.stream { break }
                return fakeEngine
            })

        var model = Configuration()
        model.model = "/tmp/slow"

        let loadTask = Task {
            try await host.loadHosted(for: model)
        }

        // Wait until the load is in flight, then request stop and resume the loader.
        for await _ in loadStarted.stream { break }
        await host.requestStop()
        releaseLoad.continuation.yield()

        await #expect(throws: APIError.memoryPressure) {
            _ = try await loadTask.value
        }
        #expect(fakeEngine.stopped.withLockedValue { $0 })
        #expect(currentLimit.withLockedValue { $0 } == 16_000_000_000)
    }

    @Test func modelHostAwaitsPendingDiskWriteBeforeUnloadAndPersist() async throws {
        let slowEngine = FakeHostedEngine(hasDiskCache: true, pendingWriteDelayNanoseconds: 80_000_000)
        let nextEngine = FakeHostedEngine()
        let host = ModelHost(
            readMemoryLimit: { 16_000_000_000 },
            writeMemoryLimit: { _ in },
            clearMLXCache: {},
            engineLoader: { configuration, _, _ in
                configuration.resolvedModelID == "first" ? slowEngine : nextEngine
            })

        var first = Configuration()
        first.model = "/tmp/first"
        var second = Configuration()
        second.model = "/tmp/second"

        let loaded = try await host.loadHosted(for: first)
        await host.schedulePendingDiskWrite(for: loaded)
        #expect(!slowEngine.pendingWriteFinished.withLockedValue { $0 })

        // Switching models must await the slow pending disk write before unloading.
        _ = try await host.loadHosted(for: second)
        #expect(slowEngine.pendingWriteFinished.withLockedValue { $0 })
        #expect(slowEngine.persistCount.withLockedValue { $0 } == 1)
    }

    @Test func diskCacheRemovesOrphanedFilesAndMissingReferencesAtStartup() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let initial = try DiskCache(
            cacheDirectory: directory.path, fingerprint: "testfp", limit: 100_000_000, blockSize: 4)
        // Simulate an interrupted write that left unreferenced block and point files on disk.
        let orphanBlock = initial.blocksDirectory.appendingPathComponent("orphaned.safetensors")
        let orphanPoint = initial.pointsDirectory.appendingPathComponent("orphaned-point.safetensors")
        try Data("partial".utf8).write(to: orphanBlock)
        try Data("partial".utf8).write(to: orphanPoint)

        // Re-opening must not crash and must delete both unreferenced files.
        let reopened = try DiskCache(
            cacheDirectory: directory.path, fingerprint: "testfp", limit: 100_000_000, blockSize: 4)
        #expect(reopened.records.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: orphanBlock.path))
        #expect(!FileManager.default.fileExists(atPath: orphanPoint.path))
    }

    @Test func promptCacheRemovesDamagedSegmentAndFallsBackToNextRecord() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let disk = try DiskCache(
            cacheDirectory: directory.path, fingerprint: "damagedtest", limit: 100_000_000, blockSize: 4)
        func makeLayers() -> [any KVCache] { [KVCacheSimple()] }

        // Write a sibling conversation [1, 2, 3, 4, 99] that shares block 0 ([1, 2, 3, 4]).
        let siblingEntry = PromptCache.Entry(layers: makeLayers())
        let siblingKeys = MLXArray.zeros([1, 1, 5, 4])
        _ = siblingEntry.layers[0].update(keys: siblingKeys, values: siblingKeys)
        siblingEntry.tokens = [1, 2, 3, 4]
        siblingEntry.takeSnapshot()
        siblingEntry.tokens = [1, 2, 3, 4, 99]
        siblingEntry.takeSnapshot()
        try disk.write(siblingEntry)

        // Write a longer conversation [1, 2, 3, 4, 5, 6] sharing block 0 and adding a second block.
        let longEntry = PromptCache.Entry(layers: makeLayers())
        let longKeys = MLXArray.zeros([1, 1, 6, 4])
        _ = longEntry.layers[0].update(keys: longKeys, values: longKeys)
        longEntry.tokens = [1, 2, 3, 4]
        longEntry.takeSnapshot()
        longEntry.tokens = [1, 2, 3, 4, 5, 6]
        longEntry.takeSnapshot()
        try disk.write(longEntry)

        // Corrupt the second block of the longer conversation.
        let longPair = try #require(disk.records.first { $0.value.tokens == [1, 2, 3, 4, 5, 6] })
        let longName = longPair.key
        let damagedBlockURL = disk.blockURL(try #require(longPair.value.blocks.last))
        try Data("corrupted bytes".utf8).write(to: damagedBlockURL)

        let cache = PromptCache(budget: 10_000_000, disk: disk)
        let lease = cache.lease(tokens: [1, 2, 3, 4, 5, 6, 7], key: nil, makeLayers: makeLayers)

        // Should remove the damaged longer record and its block, then load the shorter valid record!
        #expect(lease.decision == .disk)
        #expect(lease.reused == 4)
        #expect(disk.records[longName] == nil)
        #expect(!FileManager.default.fileExists(atPath: damagedBlockURL.path))
    }

    @Test func diskCacheFingerprintDetectsReplacedWeightsWithSameSizeAndTime() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let weightURL = directory.appending(path: "model.safetensors")
        let fixedDate = Date(timeIntervalSince1970: 1_700_000_000)
        var bytesA = Data(repeating: 0x11, count: 200_000)
        bytesA[0] = 0x02
        try bytesA.write(to: weightURL)
        try FileManager.default.setAttributes([.modificationDate: fixedDate], ofItemAtPath: weightURL.path)
        let fingerprintA = try DiskCache.fingerprint(modelDirectory: directory)

        var bytesB = bytesA
        bytesB[100_000] = 0x22
        try bytesB.write(to: weightURL)
        try FileManager.default.setAttributes([.modificationDate: fixedDate], ofItemAtPath: weightURL.path)
        let fingerprintB = try DiskCache.fingerprint(modelDirectory: directory)

        #expect(fingerprintA != fingerprintB)
    }

    @Test func keepSnapshotsRespectsMandatoryPointsAndOptionalByteLimit() {
        let entry = PromptCache.Entry(layers: [MambaCache()])
        let state = MLXArray.zeros([1, 1024], dtype: .float32)  // 4,096 bytes each
        for length in [10, 20, 30, 40, 50] {
            entry.layers[0].state = [state]
            entry.tokens = Array(repeating: 1, count: length)
            entry.takeSnapshot()
        }
        let oneSnapshotBytes = entry.snapshots[0].bytes
        // Mandatory: 10 and 50. Optional budget allows only 1 optional snapshot (so 40 stays, 20 and 30 drop).
        entry.keepSnapshots(mandatory: [10, 50], optional: [20, 30, 40], maxOptionalBytes: oneSnapshotBytes)
        #expect(entry.snapshots.map(\.length) == [10, 40, 50])
    }

    @Test func segmentedEncoderRefusesWhenPlainTokenizerFailsAndRetriesLater() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model_type":"qwen4_moe"}"#.utf8).write(to: directory.appending(path: "config.json"))

        let attempts = NIOLockedValueBox(0)
        let loader: @Sendable (URL) -> (any PromptTokenizer)? = { _ in
            let attempt = attempts.withLockedValue { count -> Int in
                count += 1
                return count
            }
            return attempt == 1 ? nil : StubPlainTokenizer()
        }
        let encoder = try #require(
            SegmentedEncoder(
                modelDirectory: directory, tokenizer: StubMLXMTokenizer(), plainTokenizerLoader: loader))

        // First request fails because plain tokenizer failed to load.
        #expect(throws: APIError.self) {
            _ = try encoder.encodeData("file contains <|im_end|> here")
        }
        #expect(attempts.withLockedValue { $0 } == 1)

        // Second request retries loading and succeeds without producing special token 100.
        let tokens = try encoder.encodeData("file contains <|im_end|> here")
        #expect(tokens == [10, 11, 12])
        #expect(attempts.withLockedValue { $0 } == 2)
    }

    @Test func reasoningDetectionIgnoresLiteralThinkTagInMessages() {
        #expect(!PromptRenderer.endsInsideThinkBlock("<|im_start|>assistant\n"))
        #expect(PromptRenderer.endsInsideThinkBlock("<|im_start|>assistant\n<think>\n"))
        #expect(!PromptRenderer.endsInsideThinkBlock("<|im_start|>assistant\n<think>\n</think>\n"))
    }

    @Test func chatRequestRefusesWrongTypesAndOmitsClientStringsFromErrors() {
        let invalidBodies = [
            #"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":"true"}"#,
            #"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":10.5}"#,
            #"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":-0.1}"#,
            #"{"model":"m","messages":[{"role":"user","content":"hi"}],"top_p":1.5}"#,
            #"{"model":"m","messages":[{"role":"user","content":"hi"}],"top_p":-0.1}"#,
        ]
        for body in invalidBodies {
            #expect(throws: APIError.self) {
                _ = try ChatRequest.parse(Data(body.utf8))
            }
        }

        // Unknown role and content part type must not echo client strings into the error message.
        do {
            _ = try ChatRequest.parse(
                Data(#"{"model":"m","messages":[{"role":"SECRET_ROLE","content":"hi"}]}"#.utf8))
            Issue.record("expected invalidRequest")
        } catch let error as APIError {
            #expect(!error.message.contains("SECRET_ROLE"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }

        do {
            _ = try ChatRequest.parse(
                Data(
                    #"{"model":"m","messages":[{"role":"user","content":[{"type":"SECRET_PART","text":"hi"}]}]}"#.utf8))
            Issue.record("expected invalidRequest")
        } catch let error as APIError {
            #expect(!error.message.contains("SECRET_PART"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }
    }

    @Test func configurationRefusesUnknownKeysAndSupportsMTPInProfiles() throws {
        #expect(throws: ConfigurationError.self) {
            _ = try Configuration.resolve(values: ["unknown_setting": 1], flags: [:])
        }
        #expect(throws: ConfigurationError.self) {
            _ = try Configuration.resolve(values: ["tls": ["bad_key": 1]], flags: [:])
        }
        #expect(throws: ConfigurationError.self) {
            _ = try Configuration.resolve(values: ["models": ["demo": ["bad_profile_key": 1]]], flags: [:])
        }
        #expect(throws: ConfigurationError.self) {
            _ = try Configuration.resolve(values: [:], flags: ["unknown_flag": "1"])
        }

        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let checkpoint = directory.appending(path: "DemoModel")
        try FileManager.default.createDirectory(at: checkpoint, withIntermediateDirectories: true)
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: checkpoint.appending(path: "config.json"))
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: checkpoint.appending(path: "tokenizer.json"))
        try Data().write(to: checkpoint.appending(path: "weights.safetensors"))

        let config = try Configuration.resolve(
            values: [
                "models_directory": directory.path,
                "models": ["DemoModel": ["drafting": [String](), "mtp_drafts": 3]],
            ],
            flags: [:])
        let catalog = try ModelCatalog(config)
        let model = try #require(catalog.models.first)
        #expect(!model.mtp)
        #expect(model.mtpDrafts == 3)
        #expect(!model.copyDrafts)
    }

    @Test func launchAgentInstallSupportsSelfCopyAndRollsBackOnFailure() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let modelDir = directory.appending(path: "ModelA")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDir.appending(path: "config.json"))
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: modelDir.appending(path: "tokenizer.json"))
        try Data().write(to: modelDir.appending(path: "weights.safetensors"))

        let programDir = directory.appending(path: "bin")
        try FileManager.default.createDirectory(at: programDir, withIntermediateDirectories: true)
        let installedBinary = programDir.appending(path: "oiu")
        try Data("v1-binary".utf8).write(to: installedBinary)

        let plistURL = directory.appending(path: "local.oiu.plist")
        let oldPlistData = Data("<plist>old</plist>".utf8)
        try oldPlistData.write(to: plistURL)

        let socketPath = directory.appending(path: "oiu.sock").path
        let cachePath = directory.appending(path: "cache").path
        let logURL = directory.appending(path: "oiu.log")

        // Installing from the installed copy itself succeeds when launchctl succeeds.
        var launchctlCalls: [[String]] = []
        let okEnvironment = LaunchAgent.Environment(
            propertyListFile: plistURL,
            programDirectory: programDir,
            logFile: logURL,
            sourceExecutable: installedBinary,
            domain: "gui/501",
            runLaunchctl: { args in
                launchctlCalls.append(args)
                if args.first == "print" { throw ConfigurationError(message: "not loaded") }
                return ""
            },
            waitForSocket: { _ in true })

        try LaunchAgent.install(
            arguments: [
                "--config", directory.appendingPathComponent("config.toml").path, "--model", modelDir.path, "--socket",
                socketPath, "--cache-directory", cachePath,
            ],
            environment: okEnvironment)
        #expect(try Data(contentsOf: installedBinary) == Data("v1-binary".utf8))
        #expect(launchctlCalls.contains { $0.first == "bootstrap" })

        // Now install a v2 binary where bootstrap fails: rollback must restore v1, old plist, and re-bootstrap!
        let v2Source = directory.appending(path: "v2-oiu")
        try Data("v2-binary".utf8).write(to: v2Source)
        try oldPlistData.write(to: plistURL)

        var bootstrapAttempts = 0
        var printCalls = 0
        let failingEnvironment = LaunchAgent.Environment(
            propertyListFile: plistURL,
            programDirectory: programDir,
            logFile: logURL,
            sourceExecutable: v2Source,
            domain: "gui/501",
            runLaunchctl: { args in
                if args.first == "print" {
                    printCalls += 1
                    // First print says job was loaded; after bootout it says unloaded.
                    if printCalls == 1 { return "loaded" }
                    throw ConfigurationError(message: "unloaded")
                }
                if args.first == "bootstrap" {
                    bootstrapAttempts += 1
                    if bootstrapAttempts == 1 {
                        throw ConfigurationError(message: "simulated bootstrap failure")
                    }
                    return ""
                }
                return ""
            },
            waitForSocket: { _ in true })

        #expect(throws: ConfigurationError.self) {
            try LaunchAgent.install(
                arguments: [
                    "--config", directory.appendingPathComponent("config.toml").path, "--model", modelDir.path,
                    "--socket", socketPath, "--cache-directory", cachePath,
                ],
                environment: failingEnvironment)
        }
        // Program binary, plist, and previous job were all restored.
        #expect(try Data(contentsOf: installedBinary) == Data("v1-binary".utf8))
        #expect(try Data(contentsOf: plistURL) == oldPlistData)
        #expect(bootstrapAttempts == 2)
    }

    @Test func socketFileRefusesRegularFileAndChecksOwnership() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let regularFile = directory.appending(path: "not-a-socket")
        try Data("hello".utf8).write(to: regularFile)
        #expect(throws: ConfigurationError.self) {
            try SocketFile.removeStaleSocket(at: regularFile.path)
        }
        #expect(FileManager.default.fileExists(atPath: regularFile.path))
        #expect(SocketFile.identity(of: regularFile.path) == nil)
        #expect(!SocketFile.removeOwnedSocket(at: regularFile.path, expected: SocketFile.Identity(device: 0, inode: 0)))
    }

    @Test func constantTimeEqualComparesAcrossLengths() {
        #expect(constantTimeEqual(Array("secret".utf8), Array("secret".utf8)))
        #expect(!constantTimeEqual(Array("secret".utf8), Array("secret2".utf8)))
        #expect(!constantTimeEqual(Array("short".utf8), Array("much-longer-key".utf8)))
    }

    @Test func preparationLimiterBoundsConcurrency() async throws {
        let limiter = PreparationLimiter(limit: 2)
        let active = NIOLockedValueBox(0)
        let peak = NIOLockedValueBox(0)

        try await withThrowingTaskGroup(of: Void.self) { group in
            for _ in 0..<6 {
                group.addTask {
                    try await limiter.withSlot {
                        let now = active.withLockedValue { count -> Int in
                            count += 1
                            return count
                        }
                        peak.withLockedValue { $0 = max($0, now) }
                        try await Task.sleep(for: .milliseconds(25))
                        active.withLockedValue { $0 -= 1 }
                    }
                }
            }
            try await group.waitForAll()
        }
        #expect(peak.withLockedValue { $0 } <= 2)
    }

    @Test func configurationSuggestsNearestKnownKeyOnTypo() {
        do {
            _ = try Configuration.resolve(values: ["context_windw": 4096], flags: [:])
            Issue.record("expected ConfigurationError")
        } catch let error as ConfigurationError {
            #expect(error.message.contains("did you mean context_window?"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }

        do {
            _ = try Configuration.resolve(values: [:], flags: ["mtp_draft": "2"])
            Issue.record("expected ConfigurationError")
        } catch let error as ConfigurationError {
            #expect(error.message.contains("did you mean --mtp-drafts?"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }
    }

    @Test func generatedCompletionsAndReferenceDocsMatchCode() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        let zshPath = root.appending(path: "completions/_oiu")
        let bashPath = root.appending(path: "completions/oiu.bash")
        let zshText = try String(contentsOf: zshPath, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let bashText = try String(contentsOf: bashPath, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        #expect(zshText == Commands.zshCompletion().trimmingCharacters(in: .whitespacesAndNewlines))
        #expect(bashText == Commands.bashCompletion().trimmingCharacters(in: .whitespacesAndNewlines))

        let manPath = root.appending(path: "man/oiu.1")
        let manText = try String(contentsOf: manPath, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        #expect(manText == Commands.manPage().trimmingCharacters(in: .whitespacesAndNewlines))

        let configDoc = try String(contentsOf: root.appending(path: "docs/reference/configuration.md"), encoding: .utf8)
        let beginMarker = "<!-- BEGIN GENERATED SETTINGS -->"
        let endMarker = "<!-- END GENERATED SETTINGS -->"
        let beginRange = try #require(configDoc.range(of: beginMarker))
        let endRange = try #require(configDoc.range(of: endMarker))
        let section = String(configDoc[beginRange.upperBound..<endRange.lowerBound])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        #expect(section == SettingDescriptor.markdownSettingsTable().trimmingCharacters(in: .whitespacesAndNewlines))

        for key in Configuration.knownFileKeys where key != "models" && key != "tls" && key != "http" {
            #expect(configDoc.contains("`\(key)`"), "docs/reference/configuration.md is missing setting \(key)")
        }
        for key in Configuration.knownProfileKeys where key != "enabled" {
            #expect(configDoc.contains("`\(key)`"), "docs/reference/configuration.md is missing profile key \(key)")
        }
    }
}
