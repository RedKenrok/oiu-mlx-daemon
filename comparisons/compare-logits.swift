#!/usr/bin/env swift

// Applies the teacher forcing checks described in docs/technical/correctness.md.
//
// Usage:
//   compare-logits.swift DIRECTORY NAME...
//   compare-logits.swift runs DIRECTORY REFERENCE CANDIDATE NOISE_A NOISE_B
//
// The first form compares Swift with Python. The second compares any two runs, such as one engine with and without a kernel, and takes the noise from two further runs of the same path with different chunk sizes. Run names are file names in DIRECTORY without ".json".

import Foundation

/// A teacher-forcing run loaded from JSON.
struct TeacherForcingRun: Decodable {
    let topTokenIDs: [[Int]]
    let topLogProbabilities: [[Double]]
    let targetLogProbabilities: [Double]

    enum CodingKeys: String, CodingKey {
        case topTokenIDs = "top_ids"
        case topLogProbabilities = "top_logprobs"
        case targetLogProbabilities = "target_logprobs"
    }
}

/// Loads one teacher-forcing JSON file from disk.
func loadRun(at path: String) throws -> TeacherForcingRun {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    return try JSONDecoder().decode(TeacherForcingRun.self, from: data)
}

/// Computes the maximum and mean absolute difference on the fixed answer tokens.
func targetDifferences(left: TeacherForcingRun, right: TeacherForcingRun) -> (maximum: Double, average: Double) {
    // A rare alternative can hide errors on the fixed answer, so answer tokens get their own limits.
    precondition(
        left.targetLogProbabilities.count == right.targetLogProbabilities.count,
        "target_logprobs lengths differ")
    var maximum = 0.0
    var total = 0.0
    for (referenceValue, candidateValue) in zip(left.targetLogProbabilities, right.targetLogProbabilities) {
        let difference = abs(referenceValue - candidateValue)
        if difference > maximum { maximum = difference }
        total += difference
    }
    let average = left.targetLogProbabilities.isEmpty ? 0.0 : total / Double(left.targetLogProbabilities.count)
    return (maximum, average)
}

/// Computes the largest absolute difference across shared top-k alternatives and target tokens.
func largestDifference(left: TeacherForcingRun, right: TeacherForcingRun) -> Double {
    // Keep the check on shared alternatives even when the answer token agrees.
    var largest = 0.0
    let count = min(
        left.topTokenIDs.count,
        min(
            left.topLogProbabilities.count,
            min(
                right.topTokenIDs.count,
                min(
                    right.topLogProbabilities.count,
                    min(left.targetLogProbabilities.count, right.targetLogProbabilities.count)))))
    for index in 0..<count {
        var rightValuesByToken: [Int: Double] = [:]
        for (token, value) in zip(right.topTokenIDs[index], right.topLogProbabilities[index]) {
            rightValuesByToken[token] = value
        }
        for (token, value) in zip(left.topTokenIDs[index], left.topLogProbabilities[index]) {
            if let rightValue = rightValuesByToken[token] {
                largest = max(largest, abs(value - rightValue))
            }
        }
        largest = max(largest, abs(left.targetLogProbabilities[index] - right.targetLogProbabilities[index]))
    }
    return largest
}

/// Counts positions where the reference has a clear top token above noise and the candidate disagrees.
func topTokenMismatches(reference: TeacherForcingRun, candidate: TeacherForcingRun, noise: Double) -> Int {
    // Near ties can change order through floating-point rounding alone.
    var count = 0
    let positions = min(
        reference.topTokenIDs.count,
        min(reference.topLogProbabilities.count, candidate.topTokenIDs.count))
    for index in 0..<positions {
        let referenceValues = reference.topLogProbabilities[index]
        let referenceTokens = reference.topTokenIDs[index]
        let candidateTokens = candidate.topTokenIDs[index]
        if referenceValues.count >= 2, !referenceTokens.isEmpty, !candidateTokens.isEmpty,
            referenceValues[0] - referenceValues[1] > noise,
            referenceTokens[0] != candidateTokens[0]
        {
            count += 1
        }
    }
    return count
}

/// Describes the positions where the candidate puts another token first, and how many of those were clear: the first token of the reference had more than twice the probability of its second.
func describeChangedChoices(reference: TeacherForcingRun, candidate: TeacherForcingRun) -> String {
    let changed = zip(reference.topTokenIDs, candidate.topTokenIDs).enumerated()
        .filter { $0.element.0.first != $0.element.1.first }.map(\.offset)
    let clear = changed.filter { index in
        let values = reference.topLogProbabilities[index]
        return values.count >= 2 && values[0] - values[1] > log(2.0)
    }
    let places = clear.map { index in
        String(format: "%d (%.1f%%)", index, 100 * exp(reference.topLogProbabilities[index][0]))
    }
    return "  another token first at \(changed.count) positions, \(clear.count) of them a clear choice"
        + (places.isEmpty ? "" : ": " + places.joined(separator: ", "))
}

/// Compares Swift and Python runs for one or more named conversations.
func compareSwiftWithPython(directory: String, names: [String]) throws -> Int32 {
    var passed = true
    for name in names {
        let keys = ["py.512", "py.4096", "swift.512", "swift.4096"]
        var runs: [String: TeacherForcingRun] = [:]
        for key in keys {
            runs[key] = try loadRun(at: "\(directory)/\(name).\(key).json")
        }
        guard let python512 = runs["py.512"],
            let python4096 = runs["py.4096"],
            let swift512 = runs["swift.512"],
            let swift4096 = runs["swift.4096"]
        else {
            continue
        }
        let positions = python512.targetLogProbabilities.count
        let noisePython = largestDifference(left: python512, right: python4096)
        let noiseSwift = largestDifference(left: swift512, right: swift4096)
        // Each metric uses the larger of the two engines' chunk-size differences.
        let noise = max(noisePython, noiseSwift)
        let pythonTargetNoise = targetDifferences(left: python512, right: python4096)
        let swiftTargetNoise = targetDifferences(left: swift512, right: swift4096)
        let maximumLimit = 2.0 * max(pythonTargetNoise.maximum, swiftTargetNoise.maximum)
        let meanLimit = 2.0 * max(pythonTargetNoise.average, swiftTargetNoise.average)
        print(
            String(
                format: "%@: %d answer positions, noise python=%.4f swift=%.4f",
                name, positions, noisePython, noiseSwift))
        for chunk in ["512", "4096"] {
            guard let pythonRun = runs["py.\(chunk)"], let swiftRun = runs["swift.\(chunk)"] else { continue }
            let difference = largestDifference(left: pythonRun, right: swiftRun)
            let mismatches = topTokenMismatches(reference: pythonRun, candidate: swiftRun, noise: noise)
            let target = targetDifferences(left: pythonRun, right: swiftRun)
            let success =
                difference <= 2.0 * noise && mismatches == 0
                && target.maximum <= maximumLimit && target.average <= meanLimit
            passed = passed && success
            let verdict = success ? "PASS" : "FAIL"
            print(
                String(
                    format: "  chunk %@: target maximum %.6f (limit %.6f), mean %.6f (limit %.6f)",
                    chunk, target.maximum, maximumLimit, target.average, meanLimit))
            print(
                String(
                    format:
                        "  swift vs python, chunk %@: largest difference %.4f (limit %.4f), top token mismatches %d: %@",
                    chunk, difference, 2.0 * noise, mismatches, verdict))
        }
    }
    return passed ? 0 : 1
}

/// Compares one candidate run against one reference run using the noise of a second pair of runs.
func compareRuns(
    directory: String, referenceName: String, candidateName: String, noiseFirstName: String, noiseSecondName: String
) throws -> Int32 {
    let referenceRun = try loadRun(at: "\(directory)/\(referenceName).json")
    let candidateRun = try loadRun(at: "\(directory)/\(candidateName).json")
    let noiseFirstRun = try loadRun(at: "\(directory)/\(noiseFirstName).json")
    let noiseSecondRun = try loadRun(at: "\(directory)/\(noiseSecondName).json")
    let noise = largestDifference(left: noiseFirstRun, right: noiseSecondRun)
    let targetNoise = targetDifferences(left: noiseFirstRun, right: noiseSecondRun)
    let maximumLimit = 2.0 * targetNoise.maximum
    let meanLimit = 2.0 * targetNoise.average
    let difference = largestDifference(left: referenceRun, right: candidateRun)
    let mismatches = topTokenMismatches(reference: referenceRun, candidate: candidateRun, noise: noise)
    let target = targetDifferences(left: referenceRun, right: candidateRun)
    let success =
        difference <= 2.0 * noise && mismatches == 0
        && target.maximum <= maximumLimit && target.average <= meanLimit
    let positions = referenceRun.targetLogProbabilities.count
    let verdict = success ? "PASS" : "FAIL"
    print(
        String(
            format: "%@ vs %@: %d answer positions, noise %.4f",
            candidateName, referenceName, positions, noise))
    print(
        String(
            format: "  target maximum %.6f (limit %.6f), mean %.6f (limit %.6f)",
            target.maximum, maximumLimit, target.average, meanLimit))
    print(
        String(
            format: "  largest difference %.4f (limit %.4f), top token mismatches %d: %@",
            difference, 2.0 * noise, mismatches, verdict))
    print(describeChangedChoices(reference: referenceRun, candidate: candidateRun))
    return success ? 0 : 1
}

/// Entry point for argument dispatch.
func runMain() {
    let arguments = Array(CommandLine.arguments.dropFirst())
    do {
        if arguments.first == "runs" {
            guard arguments.count == 6 else {
                FileHandle.standardError.write(
                    Data("usage: compare-logits.swift runs DIRECTORY REFERENCE CANDIDATE NOISE_A NOISE_B\n".utf8))
                exit(2)
            }
            let status = try compareRuns(
                directory: arguments[1], referenceName: arguments[2], candidateName: arguments[3],
                noiseFirstName: arguments[4], noiseSecondName: arguments[5])
            exit(status)
        }
        guard arguments.count >= 2 else {
            FileHandle.standardError.write(Data("usage: compare-logits.swift DIRECTORY NAME...\n".utf8))
            exit(2)
        }
        let status = try compareSwiftWithPython(directory: arguments[0], names: Array(arguments.dropFirst()))
        exit(status)
    } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
    }
}

runMain()
