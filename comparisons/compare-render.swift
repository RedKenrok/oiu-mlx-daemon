#!/usr/bin/env swift

// Compares Swift and Python chat template output for each conversation in a directory.
//
// Usage: compare-render.swift DIRECTORY
//
// For every conversation this prints, per Swift path, whether the text and the token IDs are identical to Python, and where the first difference is.

import Foundation

/// One rendered prompt result containing text, tokens, or an error string.
struct RenderResult: Decodable {
    let text: String?
    let tokens: [Int]?
    let error: String?
}

/// Finds the first index where two arrays differ, or nil when they are equal.
func firstDifference<Element: Equatable>(left: [Element], right: [Element]) -> Int? {
    for (index, pair) in zip(left, right).enumerated() {
        if pair.0 != pair.1 {
            return index
        }
    }
    return left.count == right.count ? nil : min(left.count, right.count)
}

/// Returns a short escaped slice around a character offset for readable diagnostics.
func textWindow(_ text: String, around index: Int) -> String {
    let scalars = Array(text.unicodeScalars)
    let start = max(0, index - 40)
    let end = min(scalars.count, index + 60)
    let slice = String(String.UnicodeScalarView(scalars[start..<end]))
    return String(reflecting: slice)
}

/// Compares every conv*.python.json file against its matching conv*.swift.json file.
func compareDirectory(_ directory: String) throws {
    let directoryURL = URL(fileURLWithPath: directory)
    let entries = try FileManager.default.contentsOfDirectory(
        at: directoryURL, includingPropertiesForKeys: nil)
    let pythonFiles =
        entries
        .filter { $0.lastPathComponent.hasPrefix("conv") && $0.lastPathComponent.hasSuffix(".python.json") }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }

    let decoder = JSONDecoder()
    for pythonURL in pythonFiles {
        let name = pythonURL.lastPathComponent.split(separator: ".").first.map(String.init) ?? ""
        let swiftURL = directoryURL.appendingPathComponent("\(name).swift.json")
        let pythonResult = try decoder.decode(RenderResult.self, from: Data(contentsOf: pythonURL))
        let swiftResults = try decoder.decode([String: RenderResult].self, from: Data(contentsOf: swiftURL))

        for pathName in ["stock", "ordered"] {
            guard let swiftResult = swiftResults[pathName] else { continue }
            if pythonResult.error != nil || swiftResult.error != nil {
                let pythonError = pythonResult.error.map { String(reflecting: $0) } ?? "nil"
                let swiftError = swiftResult.error.map { String(reflecting: $0) } ?? "nil"
                print("\(name) \(pathName): python error=\(pythonError) swift error=\(swiftError)")
                continue
            }
            let pythonText = pythonResult.text ?? ""
            let swiftText = swiftResult.text ?? ""
            let pythonTokens = pythonResult.tokens ?? []
            let swiftTokens = swiftResult.tokens ?? []
            let textDifference = firstDifference(
                left: Array(pythonText.unicodeScalars), right: Array(swiftText.unicodeScalars))
            let tokenDifference = firstDifference(left: pythonTokens, right: swiftTokens)
            let status = textDifference == nil && tokenDifference == nil ? "IDENTICAL" : "DIFFERENT"
            var line = "\(name) \(pathName): \(status) tokens=\(pythonTokens.count)/\(swiftTokens.count)"
            if let textDifference {
                line +=
                    " text differs at \(textDifference): python=\(textWindow(pythonText, around: textDifference)) swift=\(textWindow(swiftText, around: textDifference))"
            }
            if let tokenDifference {
                line += " first token difference at \(tokenDifference)"
            }
            print(line)
        }
    }
}

/// Entry point for argument parsing.
func runMain() {
    let arguments = Array(CommandLine.arguments.dropFirst())
    guard arguments.count == 1 else {
        FileHandle.standardError.write(Data("usage: compare-render.swift DIRECTORY\n".utf8))
        exit(2)
    }
    do {
        try compareDirectory(arguments[0])
    } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
    }
}

runMain()
