import Foundation
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUProtocol

/// Engine-level unit tests for `api-fields.md`: exact 200-token loop detection and per-request
/// sampling parameter overrides.
struct APIFieldsEngineTests {
    /// Detects an exact 200-token repeat while ignoring 199-token near-repeats.
    @Test func tokenLoopDetectorTriggersOnExact200TokenRepeat() {
        var detector = TokenLoopDetector(windowSize: 200)
        // First 200 distinct tokens followed by a separator token.
        for token in 1...200 {
            let repeated = detector.observe(token)
            #expect(!repeated)
        }
        let separatorRepeated = detector.observe(999)
        #expect(!separatorRepeated)
        // Repeating 199 tokens must not trigger.
        for token in 1...199 {
            let repeated = detector.observe(token)
            #expect(!repeated)
        }
        // The 200th repeated token completes the exact 200-token window repeat.
        let finalRepeated = detector.observe(200)
        #expect(finalRepeated)
    }

    /// Detects a short repeating cycle once it reaches 200 identical consecutive window tokens.
    @Test func tokenLoopDetectorCatchesShortRepeatingCycle() {
        var detector = TokenLoopDetector(windowSize: 200)
        var triggeredAt: Int?
        for step in 0..<250 {
            if detector.observe(step % 5) {
                triggeredAt = step + 1
                break
            }
        }
        // A 5-token cycle repeats the first 200-token window at token 205.
        #expect(triggeredAt == 205)
    }

    /// Per-request sampling overrides beat checkpoint `generation_config.json`, including explicit
    /// zero/one values that disable checkpoint defaults.
    @Test func samplingDefaultsHonorPerRequestOverrides() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-sampling-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let generationConfig = #"""
            {
              "temperature": 0.6,
              "top_p": 0.9,
              "top_k": 20,
              "min_p": 0.05,
              "presence_penalty": 1.5,
              "frequency_penalty": 0.25,
              "repetition_penalty": 1.15
            }
            """#
        try Data(generationConfig.utf8).write(to: directory.appendingPathComponent("generation_config.json"))
        let defaults = SamplingDefaults(modelDirectory: directory)

        let baselineRequest = try ChatRequest.parse(
            Data(#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#.utf8))
        let baseline = defaults.parameters(for: baselineRequest, maxTokens: 64, prefillStepSize: 512)
        #expect(baseline.temperature == 0.6)
        #expect(baseline.topP == 0.9)
        #expect(baseline.topK == 20)
        #expect(baseline.minP == 0.05)
        #expect(baseline.presencePenalty == 1.5)
        #expect(baseline.frequencyPenalty == 0.25)
        #expect(baseline.repetitionPenalty == 1.15)
        #expect(baseline.seed == nil)

        // Explicit 0 / 1.0 disables checkpoint penalties; seed and other overrides pass through.
        let overrideRequest = try ChatRequest.parse(
            Data(
                #"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0.2,"top_p":0.8,"top_k":5,"min_p":0.01,"presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1.0,"seed":12345}"#
                    .utf8))
        let overridden = defaults.parameters(for: overrideRequest, maxTokens: 64, prefillStepSize: 512)
        #expect(overridden.temperature == 0.2)
        #expect(overridden.topP == 0.8)
        #expect(overridden.topK == 5)
        #expect(overridden.minP == 0.01)
        #expect(overridden.presencePenalty == nil)
        #expect(overridden.frequencyPenalty == nil)
        #expect(overridden.repetitionPenalty == nil)
        #expect(overridden.seed == 12345)
    }
}
