import Foundation

/// Deterministic xorshift64* generator for reproducible parser fuzz runs without external dependencies.
private struct SplitMixGenerator {
    private var state: UInt64

    /// Initializes the generator with a non-zero seed.
    init(seed: UInt64) {
        self.state = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed
    }

    /// Returns the next pseudorandom 64-bit value.
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
        value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
        return value ^ (value >> 31)
    }

    /// Returns a random integer in `0..<upperBound`.
    mutating func nextInt(upperBound: Int) -> Int {
        guard upperBound > 1 else { return 0 }
        return Int(next() % UInt64(upperBound))
    }
}

/// Seed corpus covering JSON syntax, Chat Completions, Anthropic Messages, OpenAI Responses, and data URLs.
private let parserSeedCorpus: [[UInt8]] = [
    Array("".utf8),
    Array("{}".utf8),
    Array("[]".utf8),
    Array("null".utf8),
    Array(#"{"a":1,"b":[true,false,null,-0.0,1e309,"\uD800\uDC00"]}"#.utf8),
    Array(String(repeating: "[", count: 256).utf8),
    Array(
        #"{"model":"q","messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}],"tools":[{"type":"function","function":{"name":"f","parameters":{}}}],"max_tokens":16}"#
            .utf8),
    Array(
        #"{"model":"q","max_tokens":32,"system":[{"type":"text","text":"sys"}],"messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"tool_result","tool_use_id":"1","content":"ok"}]}],"thinking":{"type":"enabled","budget_tokens":1024},"output_config":{"effort":"medium","format":{"type":"json_schema","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}}"#
            .utf8),
    Array(
        #"{"model":"q","instructions":"sys","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"},{"type":"input_image","image_url":"data:image/jpeg;base64,/9j/"}]},{"type":"function_call_output","call_id":"1","output":"ok"}],"reasoning":{"effort":"high"}}"#
            .utf8),
    Array(
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aK1cAAAAASUVORK5CYII="
            .utf8),
    Array("data:image/webp;charset=utf-8;base64,UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQ//73v/+BiOh/AAA=".utf8),
    Array("data:;base64,".utf8),
    Array(
        ##"{"model":"q","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"r","schema":{"$defs":{"Loop":{"$ref":"#/$defs/Loop"}},"type":"object","properties":{"x":{"$ref":"#/$defs/Loop"}},"required":["x"],"additionalProperties":false}}}}"##
            .utf8),
    Array(
        #"<tool_call><function=write_file><parameter=path>a.swift</parameter><parameter=content>let s = "</parameter>"</parameter></function></tool_call>"#
            .utf8),
    Array(#"<tool_call>{"name":"bash","arguments":{"cmd":"ls","n":1}}</tool_call>"#.utf8),
    Array(#"<tool_call>{"arguments":{"path":"README.md"},"name":"read_file"}</tool_call>"#.utf8),
]

/// Mutates `bytes` in place using bit flips, insertions, deletions, splices, and token injections.
private func mutate(_ bytes: inout [UInt8], using generator: inout SplitMixGenerator, corpus: [[UInt8]]) {
    let operations = 1 + generator.nextInt(upperBound: 4)
    let interestingTokens: [[UInt8]] = [
        Array(#""type""#.utf8),
        Array(#""content""#.utf8),
        Array(#""messages""#.utf8),
        Array(#""input""#.utf8),
        Array("data:image/png;base64,".utf8),
        Array(#"\uD800"#.utf8),
        Array("999999999999999999999999".utf8),
        Array(#""response_format""#.utf8),
        Array(##""$ref":"#/$defs/A""##.utf8),
        Array("<tool_call>".utf8),
        Array("</tool_call>".utf8),
        Array("<function=".utf8),
        Array("<parameter=".utf8),
        Array("</parameter>".utf8),
        [0xFF, 0xFE, 0x00, 0x80],
    ]
    for _ in 0..<operations {
        switch generator.nextInt(upperBound: 7) {
        case 0:
            // Flip one bit.
            if !bytes.isEmpty {
                let index = generator.nextInt(upperBound: bytes.count)
                bytes[index] ^= UInt8(1 << generator.nextInt(upperBound: 8))
            }
        case 1:
            // Replace a byte with a random byte.
            if !bytes.isEmpty {
                let index = generator.nextInt(upperBound: bytes.count)
                bytes[index] = UInt8(truncatingIfNeeded: generator.next())
            }
        case 2:
            // Insert 1 to 16 random bytes.
            if bytes.count < 65_536 {
                let position = generator.nextInt(upperBound: bytes.count + 1)
                let count = 1 + generator.nextInt(upperBound: 16)
                var chunk: [UInt8] = []
                chunk.reserveCapacity(count)
                for _ in 0..<count {
                    chunk.append(UInt8(truncatingIfNeeded: generator.next()))
                }
                bytes.insert(contentsOf: chunk, at: position)
            }
        case 3:
            // Delete a slice.
            if !bytes.isEmpty {
                let start = generator.nextInt(upperBound: bytes.count)
                let maxLength = min(bytes.count - start, 64)
                let length = 1 + generator.nextInt(upperBound: maxLength)
                bytes.removeSubrange(start..<(start + length))
            }
        case 4:
            // Splice a slice from another seed.
            if bytes.count < 65_536,
                let donor = corpus.isEmpty ? nil : corpus[generator.nextInt(upperBound: corpus.count)], !donor.isEmpty
            {
                let start = generator.nextInt(upperBound: donor.count)
                let end = start + 1 + generator.nextInt(upperBound: min(donor.count - start, 128))
                let insertAt = generator.nextInt(upperBound: bytes.count + 1)
                bytes.insert(contentsOf: donor[start..<end], at: insertAt)
            }
        case 5:
            // Insert a structural JSON or data-URL token.
            if bytes.count < 65_536 {
                let token = interestingTokens[generator.nextInt(upperBound: interestingTokens.count)]
                let insertAt = generator.nextInt(upperBound: bytes.count + 1)
                bytes.insert(contentsOf: token, at: insertAt)
            }
        default:
            // Duplicate a chunk to stress nesting and repetition limits.
            if !bytes.isEmpty, bytes.count < 32_768 {
                let start = generator.nextInt(upperBound: bytes.count)
                let length = 1 + generator.nextInt(upperBound: min(bytes.count - start, 64))
                let chunk = Array(bytes[start..<(start + length)])
                let insertAt = generator.nextInt(upperBound: bytes.count + 1)
                bytes.insert(contentsOf: chunk, at: insertAt)
            }
        }
    }
    if bytes.count > 65_536 {
        bytes.removeLast(bytes.count - 65_536)
    }
}

/// Standalone ASan-instrumented parser fuzzer entry point used when `-sanitize=fuzzer` is unavailable.
@main
struct FuzzRunner {
    /// Runs every seed followed by timed mutations against `fuzzOneInput` for `OIU_FUZZ_SECONDS`.
    static func main() {
        let seconds = Double(ProcessInfo.processInfo.environment["OIU_FUZZ_SECONDS"] ?? "10") ?? 10
        let seed =
            UInt64(ProcessInfo.processInfo.environment["OIU_FUZZ_SEED"] ?? "") ?? UInt64(Date().timeIntervalSince1970)
        var generator = SplitMixGenerator(seed: seed)
        var corpus = parserSeedCorpus
        var executions = 0

        for sample in corpus {
            sample.withUnsafeBufferPointer { buffer in
                if let base = buffer.baseAddress {
                    _ = fuzzOneInput(base, buffer.count)
                } else {
                    var dummy: UInt8 = 0
                    _ = fuzzOneInput(&dummy, 0)
                }
            }
            executions += 1
        }

        let start = ContinuousClock.now
        let deadline = start.advanced(by: .milliseconds(Int(max(1, seconds * 1000))))
        while ContinuousClock.now < deadline {
            var candidate = corpus[generator.nextInt(upperBound: corpus.count)]
            mutate(&candidate, using: &generator, corpus: corpus)
            candidate.withUnsafeBufferPointer { buffer in
                if let base = buffer.baseAddress {
                    _ = fuzzOneInput(base, buffer.count)
                } else {
                    var dummy: UInt8 = 0
                    _ = fuzzOneInput(&dummy, 0)
                }
            }
            if corpus.count < 256, generator.nextInt(upperBound: 64) == 0 {
                corpus.append(candidate)
            }
            executions += 1
        }
        let elapsed = max(
            0.001,
            Double(start.duration(to: .now).components.seconds) + Double(
                start.duration(to: .now).components.attoseconds) * 1e-18)
        let rate = Int(Double(executions) / elapsed)
        print("Done \(executions) runs in \(String(format: "%.2f", elapsed))s (\(rate) exec/s, seed=\(seed))")
    }
}
