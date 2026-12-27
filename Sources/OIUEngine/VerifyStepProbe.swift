import Foundation
import MLX
import MLXLLM
import MLXLMCommon

/// Temporary tool for the open question in `docs/plans/speed-investigation.md`: finds which part of
/// the model gives other numbers after a verify step on an empty cache. It runs inside the warm-up
/// when `OIU_VERIFY_PROBE` names an action, and writes hashes and token positions to standard error.
enum VerifyStepProbe {
    /// The action to run, or nil when the probe is off.
    static var action: String? { ProcessInfo.processInfo.environment["OIU_VERIFY_PROBE"] }

    /// A hash of an array's values, so two processes can be compared without storing the values.
    private static func hash(_ array: MLXArray) -> String {
        var result: UInt64 = 0xcbf2_9ce4_8422_2325
        for value in array.asType(.float32).asArray(Float.self) {
            result = (result ^ UInt64(value.bitPattern)) &* 0x100_0000_01b3
            result ^= result >> 29
        }
        return String(format: "%016llx", result)
    }

    /// Writes one result line.
    private static func report(_ line: String) {
        FileHandle.standardError.write(Data("PROBE \(line)\n".utf8))
    }

    /// Runs a prompt in chunks of at most 1,024 tokens, as one step of 4,000 tokens needs more memory than the GPU has. Returns the output of the last chunk.
    private static func prime(_ length: Int, cache: [any KVCache], context: ModelContext) -> LMOutput {
        let tokens = (0..<length).map { Int32(900 + ($0 * 37) % 5000) }
        var state: LMOutput.State?
        var start = 0
        while true {
            let end = min(start + 1024, length)
            let chunk = MLXArray(Array(tokens[start..<end])).reshaped(1, -1)
            let output = context.model(LMInput.Text(tokens: chunk), cache: cache, state: state)
            eval(output.logits)
            if end == length { return output }
            state = persistentTargetState(from: output.state)
            start = end
        }
    }

    /// Runs one step of `width` tokens on `cache`, with the requested parts of a verify step.
    private static func step(
        _ width: Int, cache: [any KVCache], context: ModelContext, state previous: LMOutput.State?,
        drafter: any ResumableMTPDrafterModel, streams: Bool, checkpoint: Bool
    ) -> LMOutput {
        var state = persistentTargetState(from: previous) ?? LMOutput.State()
        if streams {
            state[mtpEmitFlagKey] = true
            state[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        }
        if checkpoint { state[mtpCacheCheckpointIndexKey] = 1 }
        let tokens = MLXArray((0..<width).map { Int32(1000 + $0) }).reshaped(1, -1)
        let output = context.model(LMInput.Text(tokens: tokens), cache: cache, state: state)
        eval(output.logits)
        return output
    }

    /// Hashes fixed steps after fixed prompts, and the tokens of a drafted and a plain answer.
    private static func measure(
        _ label: String, context: ModelContext, drafter: any ResumableMTPDrafterModel, kvBits: Int?
    ) throws {
        let parameters = GenerateParameters(maxTokens: 200, temperature: 0)
        for length in [1, 16, 700, 4000] {
            for width in [1, 2, 3, 8, 16] {
                let cache = try Engine.newTargetCache(for: context.model, parameters: parameters, kvBits: kvBits)
                let primed = prime(length, cache: cache, context: context)
                let output = step(
                    width, cache: cache, context: context, state: primed.state, drafter: drafter,
                    streams: width > 1, checkpoint: width > 1)
                let layers = cache.map { layer in
                    String(hash(concatenated(layer.state.map { $0.asType(.float32).flattened() })).prefix(4))
                }
                report(
                    "\(label) step prompt=\(length) width=\(width) prompt-logits=\(hash(primed.logits)) logits=\(hash(output.logits)) layers=\(layers.joined(separator: ","))"
                )
            }
        }
        let paragraph =
            "The harbour was quiet in the early morning, and the boats moved slowly against the wooden pier. A keeper walked along the wall and counted the lamps that still burned. "
        let text = String(repeating: paragraph, count: 40) + "Repeat the text above exactly."
        let tokens = context.tokenizer.encode(text: text, addSpecialTokens: false)
        for kind in ["plain", "head", "head+copies"] {
            let cache = try Engine.newTargetCache(for: context.model, parameters: parameters, kvBits: kvBits)
            let input = LMInput(tokens: MLXArray(tokens))
            var answer: [Int] = []
            var drafts = ""
            if kind == "plain" {
                var iterator = try TokenIterator(
                    input: input, model: context.model, cache: cache, parameters: parameters)
                while let token = iterator.next() { answer.append(token) }
            } else {
                var iterator = try MTPSpeculativeTokenIterator(
                    input: input, mainModel: context.model, drafter: drafter, mainCache: cache,
                    parameters: parameters, blockSize: 2)
                if kind == "head+copies" {
                    iterator.copyProposer = ContextCopyProposer(context: tokens, minimumMatch: 6)
                    iterator.copiesNeedDrafterAgreement = true
                }
                var rounds: [String] = []
                var before = (0, 0)
                while let token = iterator.next() {
                    answer.append(token)
                    let now = (iterator.proposedCount, iterator.acceptedCount)
                    if now != before { rounds.append("\(now.0 - before.0)/\(now.1 - before.1)") }
                    before = now
                }
                drafts = " rounds=" + rounds.joined(separator: ",")
            }
            // The text is made up, so its token numbers may go to the local result file.
            report("\(label) answer \(kind) tokens=\(answer.map(String.init).joined(separator: ","))\(drafts)")
        }
    }

    /// Runs the action on an empty cache, and measures before and after it. An action that ends in
    /// `+late` skips the first measurement, because measuring also compiles kernels.
    static func run(context: ModelContext, drafter: any ResumableMTPDrafterModel, kvBits: Int?) throws {
        guard let action else { return }
        let late = action.hasSuffix("+late")
        let name = late ? String(action.dropLast(5)) : action
        if !late { try measure("before", context: context, drafter: drafter, kvBits: kvBits) }
        let parameters = GenerateParameters(maxTokens: 4, temperature: 0)
        let cache = try Engine.newTargetCache(for: context.model, parameters: parameters, kvBits: kvBits)
        switch name {
        case "none": break
        case "one-token":
            _ = step(1, cache: cache, context: context, state: nil, drafter: drafter, streams: true, checkpoint: false)
        case "two-plain":
            _ = step(2, cache: cache, context: context, state: nil, drafter: drafter, streams: false, checkpoint: false)
        case "two-streams":
            _ = step(2, cache: cache, context: context, state: nil, drafter: drafter, streams: true, checkpoint: false)
        case "two-checkpoint":
            _ = step(2, cache: cache, context: context, state: nil, drafter: drafter, streams: true, checkpoint: true)
        case "three-checkpoint":
            _ = step(3, cache: cache, context: context, state: nil, drafter: drafter, streams: true, checkpoint: true)
        case "primed-checkpoint":
            let start = MLXArray((0..<16).map { Int32(900 + $0) }).reshaped(1, -1)
            let primed = context.model(LMInput.Text(tokens: start), cache: cache, state: nil)
            eval(primed.logits)
            _ = step(
                2, cache: cache, context: context, state: primed.state, drafter: drafter, streams: true,
                checkpoint: true)
        default: fatalError("unknown probe action \(name)")
        }
        try measure("after", context: context, drafter: drafter, kvBits: kvBits)
    }
}
