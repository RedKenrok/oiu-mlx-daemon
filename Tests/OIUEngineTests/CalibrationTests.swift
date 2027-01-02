import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// Turning MLX errors into error answers, so a request that runs out of GPU memory does not end the daemon.
struct MLXFailureTests {
    @Test func turnsAGPUMemoryErrorIntoInsufficientMemory() {
        let message =
            "[METAL] Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)."
        let error = MLXFailure.apiError(message, promptTokens: 104_848)
        #expect(error.status == 503)
        #expect(error.code == "insufficient_memory")
        #expect(error.message.contains("104848 tokens"))
        #expect(error.retryAfter == nil)
    }

    @Test func turnsALoadGPUMemoryErrorIntoModelLoadOutOfMemory() {
        let message =
            "[METAL] Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)."
        let error = MLXFailure.apiError(message, promptTokens: nil)
        #expect(error.status == 503)
        #expect(error.code == "insufficient_memory")
        #expect(error.message.contains("while loading the model"))
        #expect(error.retryAfter == nil)
    }

    @Test func turnsOtherErrorsIntoServerErrors() {
        let error = MLXFailure.apiError(
            "[broadcast_shapes] Shapes (2,5) and (3,5) cannot be broadcast.", promptTokens: 9)
        #expect(error.status == 500)
        #expect(error.code == "server_error")
    }

    @Test func keepsTheFirstError() throws {
        let failure = MLXFailure()
        #expect(throws: Never.self) { try failure.check(promptTokens: 1) }
        failure.record("Insufficient Memory")
        failure.record("a later error")
        #expect(failure.message == "Insufficient Memory")
        #expect(throws: APIError.self) { try failure.check(promptTokens: 1) }
    }

    /// An embedding request that runs out of memory must not read like a failed model load.
    @Test func errorMappingNamesTheSizeOfARequest() async {
        await #expect {
            _ = try await Engine.withMLXErrorMapping(promptTokens: 321) { failure in
                failure.record("[METAL] Command buffer execution failed: Insufficient Memory")
                try failure.check(promptTokens: 321)
            }
        } throws: { error in
            (error as? APIError)?.status == 503 && (error as? APIError)?.message.contains("321 tokens") == true
        }
    }

    @Test func loadErrorMappingPrefersRecordedMLXMemoryErrorOverSecondaryErrors() async {
        do {
            _ = try await Engine.withMLXErrorMapping { failure in
                failure.record("[METAL] Command buffer execution failed: Insufficient Memory")
                throw ModelFactoryError.invalidConfiguration("secondary mismatch after OOM")
            }
            Issue.record("expected APIError.modelLoadOutOfMemory()")
        } catch let error as APIError {
            #expect(error.status == 503)
            #expect(error.code == "insufficient_memory")
            #expect(error.message.contains("while loading the model"))
        } catch {
            Issue.record("unexpected error type: \(error)")
        }

        do {
            _ = try await Engine.withMLXErrorMapping { _ in
                throw MLXError.caught("[METAL] Command buffer execution failed: OutOfMemory")
            }
            Issue.record("expected APIError.modelLoadOutOfMemory()")
        } catch let error as APIError {
            #expect(error.status == 503)
            #expect(error.code == "insufficient_memory")
        } catch {
            Issue.record("unexpected error type: \(error)")
        }
    }
}

/// The parts of `oiu calibrate` that do not need a model.
struct CalibrationTests {
    @Test func drawsRandomTokensBelowTheSpecialTokens() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let tokenizer =
            #"{"added_tokens": [{"id": 248046, "content": "<|im_end|>"}, {"id": 248044, "content": "<|endoftext|>"}]}"#
        try Data(tokenizer.utf8).write(to: folder.appendingPathComponent("tokenizer.json"))
        #expect(Calibration.regularTokenCount(folder) == 248_044)
    }

    @Test func keepsOneRecordPerModel() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString).path
        try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: directory) }
        try Calibration.Record(contextWindow: 90_112, largestPrompt: 98_304, workingSetBytes: 26_800_000_000)
            .save(folder: "Qwen4", cacheDirectory: directory)
        try Calibration.Record(contextWindow: 65_536, largestPrompt: 73_728, workingSetBytes: 26_800_000_000)
            .save(folder: "Other", cacheDirectory: directory)
        try Calibration.Record(contextWindow: 81_920, largestPrompt: 90_112, workingSetBytes: 26_800_000_000)
            .save(folder: "Qwen4", cacheDirectory: directory)
        let records = Calibration.Record.load(cacheDirectory: directory)
        #expect(records.count == 2)
        #expect(records["Qwen4"]?.contextWindow == 81_920)
        #expect(records["Other"]?.largestPrompt == 73_728)
    }

    /// Verifies fast two-probe estimation, 10% step-down on confirmation failure, and stronger
    /// `Calibration.Record` mismatch detection across working set, fingerprint, and settings.
    @Test func fastCalibrationEstimatesStepsDownAndDetectsRecordMismatches() async throws {
        // Synthetic model: 2 GB fixed + 100 KB per token inside a 10 GB working set -> ~80,000 tokens.
        let shortProbe = Calibration.ProbeMeasurement(
            tokens: 2_048, activeBytes: 2_204_800_000, peakBytes: 2_204_800_000, cacheBytes: 204_800_000)
        let longProbe = Calibration.ProbeMeasurement(
            tokens: 8_192, activeBytes: 2_819_200_000, peakBytes: 2_819_200_000, cacheBytes: 819_200_000)

        var confirmTries: [Int] = []
        let firstPass = try await Calibration.estimateWindow(
            shortProbe: shortProbe, longProbe: longProbe, workingSetBytes: 10_000_000_000,
            checkpointLimit: 131_072, answerTokens: 512, share: 0.95
        ) { promptLength in
            confirmTries.append(promptLength)
            return true
        }
        #expect(confirmTries.count == 1)
        #expect(firstPass.contextWindow == 75_776)

        // Probe peaks above the working set cannot push the estimate below the probe that fitted.
        let floored = try await Calibration.estimateWindow(
            shortProbe: shortProbe, longProbe: longProbe, workingSetBytes: 1_000_000_000,
            checkpointLimit: 131_072, answerTokens: 512, share: 0.95
        ) { _ in true }
        #expect(floored.contextWindow == 8_192)

        // When confirmation fails once, window lowers by 10% and retries cleanly.
        var attempts = 0
        let steppedDown = try await Calibration.estimateWindow(
            shortProbe: shortProbe, longProbe: longProbe, workingSetBytes: 10_000_000_000,
            checkpointLimit: 131_072, answerTokens: 512, share: 0.95
        ) { _ in
            attempts += 1
            return attempts >= 2
        }
        #expect(attempts == 2)
        #expect(steppedDown.contextWindow < firstPass.contextWindow)
        // Stepped-down largestPrompt must reflect the confirmed passing prompt, never the failed estimate.
        #expect(steppedDown.largestPrompt == steppedDown.contextWindow - 512)

        // When non-linear memory growth causes a large overestimate (both linear estimate and -10% fail),
        // binary search converges in logarithmic tries instead of 10% linear steps.
        var binaryTries = 0
        let binaryResult = try await Calibration.estimateWindow(
            shortProbe: shortProbe, longProbe: longProbe, workingSetBytes: 10_000_000_000,
            checkpointLimit: 131_072, answerTokens: 512, share: 0.95
        ) { promptLength in
            binaryTries += 1
            return promptLength <= 32_256
        }
        #expect(binaryTries <= 7)
        #expect(binaryResult.largestPrompt == binaryResult.contextWindow - 512)
        #expect(binaryResult.contextWindow >= 29_184 && binaryResult.contextWindow <= 32_768)

        // Record mismatches detect working set, fingerprint, drafting, mtp_drafts, prefill_step_size, and wire_memory.
        var model = Configuration()
        model.mtpDrafts = 2
        model.prefillStepSize = 1024
        model.wireMemory = true
        let record = Calibration.Record(
            contextWindow: 65_536, largestPrompt: 70_000, workingSetBytes: 24_000_000_000,
            fingerprint: "abcd1234", mtp: true, mtpDrafts: 2, prefillStepSize: 1024, wireMemory: true)
        #expect(record.mismatches(for: model, workingSetBytes: 24_000_000_000, currentFingerprint: "abcd1234").isEmpty)
        model.mtpDrafts = 4
        model.wireMemory = false
        let reasons = record.mismatches(for: model, workingSetBytes: 20_000_000_000, currentFingerprint: "deadbeef")
        #expect(reasons.count == 4)
    }

    /// `expert_memory` makes a calibration out of date only for a model that can stream its experts.
    @Test func expertMemoryOnlyMattersForModelsThatStream() throws {
        let record = Calibration.Record(
            contextWindow: 65_536, largestPrompt: 70_000, workingSetBytes: 24_000_000_000)
        for (type, count) in [("qwen4_moe", 1), ("qwen3_5", 0)] {
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            try Data(#"{"model_type":"\#(type)"}"#.utf8).write(to: directory.appendingPathComponent("config.json"))
            var model = Configuration()
            model.model = directory.path
            model.expertMemory = .atMost(.gigabytes(6))
            model.mtpExpertStreaming = false
            #expect(
                record.mismatches(for: model, workingSetBytes: nil, currentFingerprint: nil).count == count,
                "\(type)")
        }
    }

    /// `mtp_expert_streaming` makes a calibration out of date only for a model that streams its experts and drafts with a head. An older record has the head in memory.
    @Test func headStreamingOnlyMattersWithAHeadAndStreamedExperts() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = directory.appendingPathComponent("model.safetensors")
        // The weights in this test take 0 bytes, so they are larger than a working set of -1.
        let (fits, tooLarge) = (24_000_000_000, -1)
        for (type, memory, drafting, head, workingSet, recorded, count) in [
            ("qwen4_moe", ExpertMemory.automatic, "mtp", "mtp.a", fits, true, 0),
            ("qwen4_moe", .automatic, "mtp", "mtp.a", fits, false, 1),
            ("qwen4_moe", .automatic, "mtp", "mtp.a", fits, nil, 1),
            ("qwen4_moe", .automatic, "mtp", "a", fits, false, 0),
            ("qwen4_moe", .automatic, "copy", "mtp.a", fits, false, 0),
            ("qwen4_moe", .all, "mtp", "mtp.a", fits, nil, 0), ("qwen4_moe", .all, "mtp", "mtp.a", fits, false, 0),
            ("qwen4_moe", .all, "mtp", "mtp.a", tooLarge, false, 1),
            ("qwen3_5", .all, "mtp", "mtp.a", fits, false, 0),
        ] as [(String, ExpertMemory, String, String, Int, Bool?, Int)] {
            try FeatureSettingsTests.writeMinimalSafetensors(names: [head], to: weights)
            try Data(#"{"model_type":"\#(type)"}"#.utf8).write(to: directory.appendingPathComponent("config.json"))
            var model = Configuration()
            model.model = directory.path
            model.expertMemory = memory
            model.drafting = [drafting]
            let record = Calibration.Record(
                contextWindow: 65_536, largestPrompt: 70_000, workingSetBytes: workingSet, expertMemory: memory,
                mtpExpertStreaming: recorded)
            #expect(
                record.mismatches(for: model, workingSetBytes: nil, currentFingerprint: nil).count == count,
                "\(type), \(memory), \(drafting), \(head), \(workingSet), \(String(describing: recorded))")
        }
    }

    /// The setting of a calibration survives the file, also as `auto` and `all`.
    @Test func recordKeepsTheExpertMemory() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        for memory in [ExpertMemory.automatic, .atMost(.megabytes(4500)), .all] {
            let record = Calibration.Record(
                contextWindow: 65_536, largestPrompt: 70_000, workingSetBytes: 24_000_000_000, expertMemory: memory)
            try record.save(folder: "Model", cacheDirectory: directory.path)
            #expect(Calibration.Record.load(cacheDirectory: directory.path)["Model"]?.expertMemory == memory)
        }
    }

    /// An older record holds its expert memory as a number of GB. One that cannot be read loses only itself.
    @Test func readsOlderRecordsAndLeavesOutDamagedOnes() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        /// A record as the file holds it.
        func record(_ expertMemory: String) -> String {
            #"{"contextWindow":4096,"largestPrompt":4300,"workingSetBytes":24000000000,"date":"2026-11-02T10:00:00Z","expertMemory":\#(expertMemory)}"#
        }
        let text =
            #"{"Older":\#(record("4.5")),"Words":\#(record(#""auto""#)),"Huge":\#(record("1e300")),"Negative":\#(record("-1")),"Damaged":[1]}"#
        try Data(text.utf8).write(to: Calibration.Record.file(cacheDirectory: directory.path))
        let records = Calibration.Record.load(cacheDirectory: directory.path)
        #expect(records.keys.sorted() == ["Older", "Words"])
        #expect(records["Older"]?.expertMemory == .atMost(.megabytes(4500)))
        #expect(records["Words"]?.expertMemory == .automatic)
    }
}
