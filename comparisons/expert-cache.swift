#!/usr/bin/env swift

// Replays recorded expert routes against a simulated expert memory, without a model.
//
// Usage: expert-cache.swift EXPERTS LAYERS PICKS DIRECTORY NAME...
//
// For each NAME, DIRECTORY holds NAME.routes and NAME-sequence.json. A routes file holds blocks: an Int32 with the number of tokens, and then PICKS UInt16 expert numbers per token. The blocks follow the layers of one prompt chunk, and then the next chunk. "start" in the sequence file is the first token of the answer. Compile it with "swiftc -O" first, because the interpreter is slow.

import Foundation

let arguments = CommandLine.arguments
let expertCount = Int(arguments[1])!, layerCount = Int(arguments[2])!, pickCount = Int(arguments[3])!
let directory = arguments[4], names = Array(arguments[5...])

/// The picks of one text: `picks[layer][token * pickCount + pick]`.
struct Recording {
    let name: String
    var picks: [[Int]]
    let start: Int
    var tokens: Int { picks[0].count / pickCount }

    /// Reads the routes and the start of the answer.
    init(name: String) throws {
        self.name = name
        let data = try Data(contentsOf: URL(fileURLWithPath: "\(directory)/\(name).routes"))
        let sequence =
            try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(directory)/\(name)-sequence.json")))
            as! [String: Any]
        start = sequence["start"] as! Int
        picks = Array(repeating: [], count: layerCount)
        var offset = 0, layer = 0
        data.withUnsafeBytes { bytes in
            while offset < bytes.count {
                let rows = Int(bytes.loadUnaligned(fromByteOffset: offset, as: Int32.self))
                offset += 4
                for index in 0 ..< rows * pickCount {
                    picks[layer].append(Int(bytes.loadUnaligned(fromByteOffset: offset + index * 2, as: UInt16.self)))
                }
                offset += rows * pickCount * 2
                layer = (layer + 1) % layerCount
            }
        }
        precondition(layer == 0 && picks.allSatisfy { $0.count == picks[0].count }, "incomplete recording")
    }

    /// The different experts that the tokens in `range` pick in `layer`.
    func experts(_ layer: Int, _ range: Range<Int>) -> Set<Int> {
        Set(picks[layer][range.lowerBound * pickCount ..< range.upperBound * pickCount])
    }
}

/// How the memory picks the expert that leaves.
enum Rule: String, CaseIterable {
    /// The one that was used longest ago.
    case leastRecent = "least recent"
    /// The one with the lowest use count, which fades by 0.7 every 4 steps, as in oMLX.
    case fadingCount = "fading count"
    /// The one that is used again last. No real memory can know this, so it is the upper limit.
    case perfect = "perfect"
}

/// The experts in memory, for one layer or for a group of layers that share their slots.
struct ExpertMemory {
    let capacity: Int
    let rule: Rule
    /// How many calls of `use` make one step of the model: one for the memory of a single layer, and one per layer for a shared pool.
    var callsPerStep = 1
    /// Experts in memory with their score. The lowest score leaves first.
    var resident: [Int: Double] = [:]
    var counts: [Int: Double] = [:]
    var calls = 0

    /// Uses the experts of one step and returns how many were missing. `nextUse` gives the next step that needs an expert.
    mutating func use(_ needed: [Int: Int], step: Int, nextUse: (Int) -> Int) -> Int {
        var missing = 0
        for (expert, uses) in needed {
            counts[expert, default: 0] += Double(uses)
            if resident[expert] == nil { missing += 1 }
            resident[expert] = 0
        }
        calls += 1
        if rule == .fadingCount, calls % (4 * callsPerStep) == 0 { counts = counts.mapValues { $0 * 0.7 } }
        for expert in needed.keys {
            switch rule {
            case .leastRecent: resident[expert] = Double(step)
            case .fadingCount: break
            case .perfect: resident[expert] = -Double(nextUse(expert))
            }
        }
        if resident.count > capacity {
            // The experts of this step stay as long as others can leave.
            let order = resident.map { (expert: $0.key, score: rule == .fadingCount ? counts[$0.key] ?? 0 : $0.value) }
                .sorted {
                    let (left, right) = (needed[$0.expert] != nil, needed[$1.expert] != nil)
                    return left != right ? !left : $0.score != $1.score ? $0.score < $1.score : $0.expert < $1.expert
                }
            for entry in order.prefix(resident.count - capacity) { resident[entry.expert] = nil }
        }
        return missing
    }
}

/// The result of one replayed answer.
struct Replay {
    var needed = 0, missing = 0, steps = 0, layersWithMiss = 0, stepsWithoutMiss = 0, firstMiss = 0
}

/// Replays the prompt in chunks of 512 tokens and then the answer in steps of `width` tokens, and counts only the answer. With `shared`, all layers use one pool.
func replay(_ recording: Recording, share: Double, rule: Rule, width: Int, shared: Bool = false) -> Replay {
    var ranges: [Range<Int>] = []
    var position = 0
    while position < recording.tokens {
        let end = position < recording.start ? min(position + 512, recording.start) : min(position + width, recording.tokens)
        ranges.append(position ..< end)
        position = end
    }
    let slots = Int(Double(expertCount) * share)
    var memories = Array(repeating: ExpertMemory(capacity: shared ? slots * layerCount : slots, rule: rule, callsPerStep: shared ? layerCount : 1), count: shared ? 1 : layerCount)
    var uses: [[Int]] = []
    if rule == .perfect {
        uses = Array(repeating: [], count: layerCount * expertCount)
        for (step, range) in ranges.enumerated() {
            for layer in 0 ..< layerCount { for expert in recording.experts(layer, range) { uses[layer * expertCount + expert].append(step) } }
        }
    }
    var result = Replay()
    for (step, range) in ranges.enumerated() {
        var missedLayers = 0, first = layerCount
        for layer in 0 ..< layerCount {
            var needed: [Int: Int] = [:]
            for pick in recording.picks[layer][range.lowerBound * pickCount ..< range.upperBound * pickCount] {
                needed[layer * expertCount + pick, default: 0] += 1
            }
            let missing = memories[shared ? 0 : layer].use(needed, step: step * layerCount + layer) { expert in
                uses[expert].first { $0 > step } ?? Int.max / 2
            }
            guard range.lowerBound >= recording.start else { continue }
            result.needed += needed.count
            result.missing += missing
            if missing > 0 { missedLayers += 1; first = min(first, layer) }
        }
        if range.lowerBound >= recording.start {
            result.steps += 1
            result.layersWithMiss += missedLayers
            result.firstMiss += first
            if missedLayers == 0 { result.stepsWithoutMiss += 1 }
        }
    }
    return result
}

/// A number with one decimal, or a percentage.
func percent(_ part: Int, _ whole: Int) -> String { String(format: "%.1f%%", 100 * Double(part) / Double(max(1, whole))) }
func average(_ sum: Int, _ count: Int) -> String { String(format: "%.1f", Double(sum) / Double(max(1, count))) }

let recordings = try names.map(Recording.init)

print("\n## Hit rate in the answer, one token per step\n\n| Text | In memory | \(Rule.allCases.map(\.rawValue).joined(separator: " | ")) | fading count, one pool | missing per token | layers with a miss | steps without a miss | layers before the first miss |")
print("|---|---|\(String(repeating: "---|", count: Rule.allCases.count + 5))")
for recording in recordings {
    for share in [0.125, 0.25, 0.35, 0.5, 0.75] {
        let results = Rule.allCases.map { replay(recording, share: share, rule: $0, width: 1) }
        let pool = replay(recording, share: share, rule: .fadingCount, width: 1, shared: true)
        let fading = results[1]
        print("| \(recording.name) | \(share * 100)% | \((results + [pool]).map { percent($0.needed - $0.missing, $0.needed) }.joined(separator: " | ")) | \(average(fading.missing, fading.steps)) | \(average(fading.layersWithMiss, fading.steps)) | \(percent(fading.stepsWithoutMiss, fading.steps)) | \(average(fading.firstMiss, fading.steps)) |")
    }
}

print("\n## Several tokens per step, fading count\n\n| Text | In memory | Tokens per step | Experts per step | Hit rate | Missing per step | Layers with a miss |\n|---|---|---|---|---|---|---|")
for recording in recordings {
    for share in [0.25, 0.35, 0.5] {
        for width in [1, 2, 4, 8] {
            let result = replay(recording, share: share, rule: .fadingCount, width: width)
            print("| \(recording.name) | \(share * 100)% | \(width) | \(average(result.needed, result.steps)) | \(percent(result.needed - result.missing, result.needed)) | \(average(result.missing, result.steps)) | \(average(result.layersWithMiss, result.steps)) |")
        }
    }
}

print("\n## Share of the experts that one prompt chunk uses\n\n| Text | Chunk | Average | Lowest layer | Highest layer | Missing per chunk at 25%, 35%, 50% (of all experts) |\n|---|---|---|---|---|---|")
for recording in recordings {
    for chunk in [512, 2048, 8192] where chunk <= recording.start {
        let ranges = stride(from: 0, to: recording.start - chunk + 1, by: chunk).map { $0 ..< $0 + chunk }
        let shares = (0 ..< layerCount).map { layer in
            ranges.reduce(0.0) { $0 + Double(recording.experts(layer, $1).count) / Double(expertCount) } / Double(ranges.count)
        }
        /// The share of all experts that a chunk reads, when memory keeps the most used ones.
        func missing(_ share: Double) -> String {
            var memories = Array(repeating: ExpertMemory(capacity: Int(Double(expertCount) * share), rule: .fadingCount), count: layerCount)
            var total = 0
            for (step, range) in ranges.enumerated() {
                for layer in 0 ..< layerCount {
                    var needed: [Int: Int] = [:]
                    for pick in recording.picks[layer][range.lowerBound * pickCount ..< range.upperBound * pickCount] { needed[pick, default: 0] += 1 }
                    let missed = memories[layer].use(needed, step: step) { _ in 0 }
                    if step > 0 || ranges.count == 1 { total += missed }
                }
            }
            return percent(total, max(1, ranges.count - 1) * layerCount * expertCount)
        }
        print("| \(recording.name) | \(chunk) | \(String(format: "%.0f%%", 100 * shares.reduce(0, +) / Double(layerCount))) | \(String(format: "%.0f%%", 100 * shares.min()!)) | \(String(format: "%.0f%%", 100 * shares.max()!)) | \([0.25, 0.35, 0.5].map(missing).joined(separator: ", ")) |")
    }
}

print("\n## How many picks of an answer a guess holds\n\n| Text | Previous token, 8 | Most used in this prompt, 16 / 32 / 64 | Most used in the other texts, 16 / 32 / 64 / 128 | From the layer before, 16 / 32 / 64 |\n|---|---|---|---|---|")
for recording in recordings {
    let answer = recording.start ..< recording.tokens
    let others = recordings.filter { $0.name != recording.name }
    var total = 0, previous = 0
    var prompt = [0, 0, 0], foreign = [0, 0, 0, 0], layerBefore = [0, 0, 0]
    for layer in 0 ..< layerCount {
        /// Use counts of this layer in one part of a text.
        func counts(_ source: Recording, _ range: Range<Int>) -> [Int] {
            var result = Array(repeating: 0, count: expertCount)
            for pick in source.picks[layer][range.lowerBound * pickCount ..< range.upperBound * pickCount] { result[pick] += 1 }
            return result
        }
        let own = counts(recording, 0 ..< recording.start)
        let ownOrder = own.indices.sorted { own[$0] > own[$1] }
        let other = others.map { counts($0, 0 ..< $0.tokens) }.reduce(Array(repeating: 0, count: expertCount)) { zip($0, $1).map(+) }
        let otherOrder = other.indices.sorted { other[$0] > other[$1] }
        // How often each expert follows each expert of the layer before, learned from the other texts and this prompt.
        var follows = Array(repeating: Float(0), count: expertCount * expertCount)
        var usesBefore = Array(repeating: Float(1), count: expertCount)
        if layer > 0 {
            for (source, end) in others.map({ ($0, $0.tokens) }) + [(recording, recording.start)] {
                for token in 0 ..< end {
                    for before in source.picks[layer - 1][token * pickCount ..< (token + 1) * pickCount] {
                        usesBefore[before] += 1
                        for pick in source.picks[layer][token * pickCount ..< (token + 1) * pickCount] { follows[before * expertCount + pick] += 1 }
                    }
                }
            }
        }
        for token in answer {
            let picks = recording.experts(layer, token ..< token + 1)
            total += picks.count
            previous += picks.intersection(recording.experts(layer, token - 1 ..< token)).count
            for (index, size) in [16, 32, 64].enumerated() { prompt[index] += picks.intersection(ownOrder.prefix(size)).count }
            for (index, size) in [16, 32, 64, 128].enumerated() { foreign[index] += picks.intersection(otherOrder.prefix(size)).count }
            guard layer > 0 else { continue }
            var scores = Array(repeating: Float(0), count: expertCount)
            for before in recording.picks[layer - 1][token * pickCount ..< (token + 1) * pickCount] {
                for expert in 0 ..< expertCount { scores[expert] += follows[before * expertCount + expert] / usesBefore[before] }
            }
            let order = scores.indices.sorted { scores[$0] > scores[$1] }
            for (index, size) in [16, 32, 64].enumerated() { layerBefore[index] += picks.intersection(order.prefix(size)).count }
        }
    }
    let laterLayers = total * (layerCount - 1) / layerCount
    print("| \(recording.name) | \(percent(previous, total)) | \(prompt.map { percent($0, total) }.joined(separator: " / ")) | \(foreign.map { percent($0, total) }.joined(separator: " / ")) | \(layerBefore.map { percent($0, laterLayers) }.joined(separator: " / ")) |")
}
