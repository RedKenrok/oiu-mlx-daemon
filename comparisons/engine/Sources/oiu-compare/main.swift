import Foundation
import Jinja
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import Metal
import OrderedCollections
import Tokenizers

// MARK: - Tokenizer bridge

/// Adapts a swift-transformers tokenizer to the protocol mlx-swift-lm expects.
/// This is the same code the MLXHuggingFace macro generates, written out so
/// this program does not need the macro target or the Hugging Face downloader.
struct TokenizerBridge: MLXLMCommon.Tokenizer {
    let upstream: any Tokenizers.Tokenizer

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }
    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try upstream.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: additionalContext)
    }
}

/// Loads the tokenizer from the model directory with swift-transformers.
struct TransformersLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        TokenizerBridge(upstream: try await AutoTokenizer.from(modelFolder: directory))
    }
}

// MARK: - Helpers

/// The program only loads checkpoints from local folders, so nothing may ever be downloaded.
struct LocalFilesOnly: Downloader {
    /// Refuses every download.
    func download(
        id: String, revision: String?, matching patterns: [String], useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        throw CocoaError(.fileNoSuchFile)
    }
}

/// Reads "--name value" pairs from the command line.
struct Arguments {
    var values: [String: String] = [:]

    init(_ arguments: ArraySlice<String>) {
        var iterator = arguments.makeIterator()
        while let key = iterator.next() {
            if key.hasPrefix("--") { values[String(key.dropFirst(2))] = iterator.next() ?? "" }
        }
    }

    func string(_ name: String) -> String {
        guard let value = values[name] else { fatalError("missing --\(name)") }
        return value
    }

    func int(_ name: String, default fallback: Int) -> Int {
        values[name].flatMap(Int.init) ?? fallback
    }
}

/// Writes a JSON object with sorted keys, so two reports can be compared as text.
func writeJSON(_ object: Any, to path: String) throws {
    let data = try JSONSerialization.data(
        withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: URL(fileURLWithPath: path))
}

// MARK: - Order-preserving JSON

/// Parses JSON straight into Jinja values and keeps the key order of objects.
/// Foundation's JSONSerialization returns unordered dictionaries, and swift-jinja
/// sorts the keys of those. Python keeps the order of the request, and the chat
/// template prints tool schemas with tojson, so the order changes the prompt.
struct OrderedJSONParser {
    let bytes: [UInt8]
    var index = 0

    init(_ data: Data) { bytes = Array(data) }

    mutating func parse() throws -> Jinja.Value {
        let value = try parseValue()
        skipWhitespace()
        guard index == bytes.count else { throw error("trailing data") }
        return value
    }

    func error(_ message: String) -> NSError {
        NSError(domain: "json", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(message) at \(index)"])
    }

    mutating func skipWhitespace() {
        while index < bytes.count, [0x20, 0x0A, 0x0D, 0x09].contains(bytes[index]) { index += 1 }
    }

    mutating func parseValue() throws -> Jinja.Value {
        skipWhitespace()
        guard index < bytes.count else { throw error("unexpected end") }
        switch bytes[index] {
        case UInt8(ascii: "{"):
            index += 1
            var object = OrderedDictionary<String, Jinja.Value>()
            skipWhitespace()
            if bytes[index] == UInt8(ascii: "}") { index += 1; return .object(object) }
            while true {
                skipWhitespace()
                let key = try parseString()
                skipWhitespace()
                guard bytes[index] == UInt8(ascii: ":") else { throw error("expected :") }
                index += 1
                object[key] = try parseValue()
                skipWhitespace()
                if bytes[index] == UInt8(ascii: ",") { index += 1; continue }
                guard bytes[index] == UInt8(ascii: "}") else { throw error("expected }") }
                index += 1
                return .object(object)
            }
        case UInt8(ascii: "["):
            index += 1
            var array = [Jinja.Value]()
            skipWhitespace()
            if bytes[index] == UInt8(ascii: "]") { index += 1; return .array(array) }
            while true {
                array.append(try parseValue())
                skipWhitespace()
                if bytes[index] == UInt8(ascii: ",") { index += 1; continue }
                guard bytes[index] == UInt8(ascii: "]") else { throw error("expected ]") }
                index += 1
                return .array(array)
            }
        case UInt8(ascii: "\""):
            return .string(try parseString())
        case UInt8(ascii: "t"):
            index += 4
            return .boolean(true)
        case UInt8(ascii: "f"):
            index += 5
            return .boolean(false)
        case UInt8(ascii: "n"):
            index += 4
            return .null
        default:
            let start = index
            while index < bytes.count, "+-0123456789.eE".utf8.contains(bytes[index]) { index += 1 }
            let text = String(decoding: bytes[start ..< index], as: UTF8.self)
            if let integer = Int(text) { return .int(integer) }
            guard let double = Double(text) else { throw error("bad number") }
            return .double(double)
        }
    }

    // Lets JSONSerialization decode the escapes of one string, which keeps
    // this parser small and the escape handling exact.
    mutating func parseString() throws -> String {
        guard bytes[index] == UInt8(ascii: "\"") else { throw error("expected string") }
        let start = index
        index += 1
        while bytes[index] != UInt8(ascii: "\"") {
            index += bytes[index] == UInt8(ascii: "\\") ? 2 : 1
        }
        index += 1
        let literal = Data(bytes[start ..< index])
        guard let string = try JSONSerialization.jsonObject(with: literal, options: .fragmentsAllowed) as? String
        else { throw error("bad string") }
        return string
    }
}

/// Converts JSONSerialization output into values the stock tokenizer path accepts.
func sendable(_ value: Any) -> any Sendable {
    switch value {
    case let string as String: return string
    case let number as NSNumber:
        if CFGetTypeID(number) == CFBooleanGetTypeID() { return number.boolValue }
        if CFNumberIsFloatType(number) { return number.doubleValue }
        return number.intValue
    case let array as [Any]: return array.map(sendable)
    case let dictionary as [String: Any]: return dictionary.mapValues(sendable)
    default: return String?.none
    }
}

// MARK: - Commands

/// Renders one normalised conversation in two ways and writes text and tokens.
/// "stock" is what mlx-swift-lm does with plain dictionaries, "ordered" keeps
/// the key order of the request.
func render(_ arguments: Arguments) async throws {
    let directory = URL(fileURLWithPath: arguments.string("model"))
    let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
    let inputData = try Data(contentsOf: URL(fileURLWithPath: arguments.string("input")))
    var report: [String: Any] = [:]

    let plain = try JSONSerialization.jsonObject(with: inputData) as! [String: Any]
    let messages = (plain["messages"] as! [[String: Any]]).map { $0.mapValues(sendable) }
    let tools = (plain["tools"] as? [[String: Any]])?.map { $0.mapValues(sendable) }
    let kwargs = (plain["kwargs"] as? [String: Any])?.mapValues(sendable)
    do {
        let tokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: kwargs)
        report["stock"] = [
            "tokens": tokens, "text": tokenizer.decode(tokens: tokens, skipSpecialTokens: false),
        ]
    } catch {
        report["stock"] = ["error": "\(error)"]
    }

    var parser = OrderedJSONParser(inputData)
    guard case .object(let ordered) = try parser.parse() else { fatalError("input is not an object") }
    do {
        let templateText = try String(
            contentsOf: directory.appending(path: "chat_template.jinja"), encoding: .utf8)
        let template = try Template(templateText, with: .init(lstripBlocks: true, trimBlocks: true))
        var context: [String: Jinja.Value] = [
            "messages": ordered[.string("messages")]!,
            "add_generation_prompt": .boolean(true),
        ]
        if let toolValue = ordered[.string("tools")], toolValue != .null { context["tools"] = toolValue }
        if case .object(let extra)? = ordered[.string("kwargs")] {
            for (key, value) in extra { if case .string(let name) = key { context[name] = value } }
        }
        if let bos = tokenizer.bosToken { context["bos_token"] = .string(bos) }
        if let eos = tokenizer.eosToken { context["eos_token"] = .string(eos) }
        let text = try template.render(context)
        report["ordered"] = ["text": text, "tokens": tokenizer.encode(text: text, addSpecialTokens: false)]
    } catch {
        report["ordered"] = ["error": "\(error)"]
    }
    try writeJSON(report, to: arguments.string("out"))
}

/// Loads the model of `--model` for the teacher-forcing commands. With `--backed-gb N`, the
/// lookup tables stay in the checkpoint file, as in the daemon, so Qwen4 fits on a 32 GB Mac.
/// `--prompt-kernels all` or `none` turns the Qwen4 prompt-step kernels on or off, so a run with
/// them can be compared with a run without them. `int8` adds the 8-bit expert kernels to `all`,
/// and `int8-groups` adds them with one activation scale per group of 64. `--factory vlm` loads the
/// model from MLXVLM, for models that MLXLLM does not have, such as Muse Glimmer. `--expert-memory-mb`
/// keeps only that much of the routed experts in memory, as `expert_memory` does in the daemon.
func loadForcingModel(_ arguments: Arguments) async throws -> ModelContext {
    let directory = URL(fileURLWithPath: arguments.string("model"))
    switch arguments.values["prompt-kernels"] {
    case "none": Qwen4PromptKernels.enabled = []
    case "all", nil: Qwen4PromptKernels.enabled = .all
    case "int8": Qwen4PromptKernels.enabled = Qwen4PromptKernels.all.union(.int8Experts)
    case "int8-groups": Qwen4PromptKernels.enabled = Qwen4PromptKernels.all.union([.int8Experts, .int8GroupScales])
    case let other?: fatalError("--prompt-kernels must be all, none, int8 or int8-groups, not \(other)")
    }
    let backedGigabytes = arguments.int("backed-gb", default: 0)
    // Named here because the general `loadModel` would prefer MLXVLM for every model that both have.
    let factory: any ModelFactory =
        arguments.values["factory"] == "vlm" ? VLMModelFactory.shared : LLMModelFactory.shared
    let expertMegabytes = arguments.int("expert-memory-mb", default: 0)
    let context =
        backedGigabytes > 0
        ? try await factory.load(
            from: LocalFilesOnly(), using: TransformersLoader(),
            configuration: ModelConfiguration(
                directory: directory, embeddingStorage: .backed,
                expertMemoryBytes: expertMegabytes > 0 ? expertMegabytes * 1_000_000 : nil))
        : try await factory.load(from: directory, using: TransformersLoader())
    // MLX counts file-backed tables as active memory and waits for the GPU above its limit.
    Memory.memoryLimit += backedGigabytes << 30
    if expertMegabytes > 0 {
        guard let streaming = expertStreaming(of: context.model) else {
            fatalError("--expert-memory-mb needs --backed-gb, and a model with more experts than fit")
        }
        print("\(streaming.slotsPerLayer) of \(streaming.expertsPerLayer) experts per layer in memory")
    }
    return context
}

/// Writes a sequence for `logits`: the first "length" tokens of a text file as
/// the prompt, then a greedy answer of "answer" tokens. For models that no
/// Python reference can load in memory, such as Qwen4 on a 32 GB Mac.
func sequence(_ arguments: Arguments) async throws {
    let context = try await loadForcingModel(arguments)
    let text = try String(contentsOfFile: arguments.string("text"), encoding: .utf8)
    let prompt = Array(
        context.tokenizer.encode(text: text, addSpecialTokens: false)
            .prefix(arguments.int("length", default: 1000)))
    var iterator = try TokenIterator(
        input: LMInput(text: .init(tokens: MLXArray(prompt))), model: context.model,
        parameters: GenerateParameters(maxTokens: arguments.int("answer", default: 64), temperature: 0))
    var answer: [Int] = []
    while let token = iterator.next() { answer.append(token) }
    try writeJSON(["tokens": prompt + answer, "start": prompt.count], to: arguments.string("out"))
}

/// Teacher forcing: feeds a fixed token sequence in chunks and records, for
/// every position from "start", the top 5 log-probabilities and the
/// log-probability of the token that actually follows. "answer-chunk" sets
/// the chunk size from the last prompt token on. A size of 1 reads the answer
/// one token at a time, as decoding does, so kernels that only run for a few
/// tokens are part of the check. "kv-bits 8" stores the keys and values in 8 bits, as the
/// daemon does with `kv_bits = 8`.
func logits(_ arguments: Arguments) async throws {
    let context = try await loadForcingModel(arguments)
    let input = try JSONSerialization.jsonObject(
        with: Data(contentsOf: URL(fileURLWithPath: arguments.string("input")))) as! [String: Any]
    let tokens = input["tokens"] as! [Int]
    let start = input["start"] as! Int
    let chunk = arguments.int("chunk", default: 512)
    let answerChunk = arguments.int("answer-chunk", default: chunk)

    var cache = try context.model.newCache(parameters: nil)
    if arguments.int("kv-bits", default: 16) == 8 {
        for index in cache.indices where type(of: cache[index]) == KVCacheSimple.self {
            cache[index] = QuantizedKVCache(groupSize: 64, bits: 8)
        }
        quantizeListedKeyValueCaches(cache)
    }
    var state: LMOutput.State? = nil
    var topIds: [[Int]] = [], topLogprobs: [[Float]] = [], targetLogprobs: [Float] = []
    var offset = 0
    while offset < tokens.count - 1 {
        // The prompt chunks stop at the last prompt token, where the answer chunks start.
        let end =
            offset < start - 1
            ? min(offset + chunk, start - 1) : min(offset + answerChunk, tokens.count - 1)
        let piece = MLXArray(Array(tokens[offset ..< end])).reshaped(1, -1)
        let output = context.model(LMInput.Text(tokens: piece), cache: cache, state: state)
        state = output.state
        // Positions before "start - 1" predict prompt tokens, which the checks skip.
        let first = max(start - 1, offset)
        if first < end {
            let rows = output.logits[0, (first - offset) ..< (end - offset), 0...].asType(.float32)
            let logprobs = rows - logSumExp(rows, axis: -1, keepDims: true)
            let order = argSort(-logprobs, axis: -1)[0..., 0 ..< 5]
            let values = takeAlong(logprobs, order, axis: -1)
            let targets = MLXArray(Array(tokens[(first + 1) ... end])).reshaped(-1, 1)
            let targetValues = takeAlong(logprobs, targets, axis: -1)
            eval(order, values, targetValues)
            let count = end - first
            let orderFlat = order.asArray(Int32.self), valueFlat = values.asArray(Float.self)
            for row in 0 ..< count {
                topIds.append(orderFlat[row * 5 ..< row * 5 + 5].map { Int($0) })
                topLogprobs.append(Array(valueFlat[row * 5 ..< row * 5 + 5]))
            }
            targetLogprobs += targetValues.asArray(Float.self)
        } else {
            eval(cache.flatMap { $0.state })
        }
        offset = end
    }
    try writeJSON(
        ["top_ids": topIds, "top_logprobs": topLogprobs, "target_logprobs": targetLogprobs,
         "start": start, "chunk": chunk, "answer_chunk": answerChunk],
        to: arguments.string("out"))
}

/// Reads random blocks of "block-kb" from the file "file" on 1 to 12 threads, past the file cache,
/// and prints the speed and the time per block. It shows what a missed expert costs.
func ssdRead(_ arguments: Arguments) throws {
    let block = arguments.int("block-kb", default: 1770) << 10
    let total = arguments.int("blocks", default: 1500)
    let descriptor = open(arguments.string("file"), O_RDONLY)
    guard descriptor >= 0 else { fatalError("cannot open \(arguments.string("file"))") }
    defer { close(descriptor) }
    // The file cache would answer a repeated block from memory.
    guard fcntl(descriptor, F_NOCACHE, 1) == 0 else { fatalError("cannot turn off the file cache") }
    let page = Int(getpagesize())
    let length = (block + page - 1) / page * page
    let slots = (Int(lseek(descriptor, 0, SEEK_END)) - length) / page
    // More threads than cores would not run at once here.
    for threads in [1, 2, 4, 8, 12] {
        let offsets = (0 ..< total).map { _ in Int.random(in: 0 ..< slots) * page }
        let perThread = total / threads
        let times = LockedTimes()
        let start = ContinuousClock.now
        DispatchQueue.concurrentPerform(iterations: threads) { thread in
            let buffer = UnsafeMutableRawPointer.allocate(byteCount: length, alignment: page)
            defer { buffer.deallocate() }
            for index in 0 ..< perThread {
                let before = ContinuousClock.now
                guard pread(descriptor, buffer, length, off_t(offsets[thread * perThread + index])) == length
                else { fatalError("a read failed: errno \(errno)") }
                times.append(milliseconds(before.duration(to: .now)))
            }
        }
        let elapsed = milliseconds(start.duration(to: .now)) / 1000
        let sorted = times.sorted()
        print(
            String(
                format: "{\"block_kb\":%d,\"threads\":%d,\"gigabytes_per_second\":%.2f,\"median_ms\":%.3f,\"p99_ms\":%.3f}",
                length >> 10, threads, Double(sorted.count * length) / 1e9 / elapsed, sorted[sorted.count / 2],
                sorted[sorted.count * 99 / 100]))
    }
}

/// Durations that several threads add to.
final class LockedTimes: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Double] = []

    func append(_ value: Double) { lock.withLock { values.append(value) } }
    func sorted() -> [Double] { lock.withLock { values.sorted() } }
}

/// A duration in milliseconds.
func milliseconds(_ duration: Duration) -> Double {
    Double(duration.components.seconds) * 1000 + Double(duration.components.attoseconds) / 1e15
}

/// Runs chains of 28 and 40 GPU steps of about "step-size" squared, sent at once and with a wait and a
/// read-back after each, and prints the extra time per step. It shows what it costs when the CPU has
/// to know the picked experts of every layer.
func gpuWait(_ arguments: Arguments) {
    let size = arguments.int("step-size", default: 1024)
    let weight = MLXRandom.normal([size, size]) / Float(size).squareRoot()
    let start = MLXRandom.normal([64, size])
    eval(weight, start)
    for steps in [28, 40] {
        /// The median time of one chain.
        func time(waiting: Bool) -> Double {
            var times: [Double] = []
            for round in 0 ..< 40 {
                let before = ContinuousClock.now
                var x = start
                for _ in 0 ..< steps {
                    x = tanh(matmul(x, weight))
                    if waiting { _ = x[0, 0].item(Float.self) }
                }
                eval(x)
                if round >= 10 { times.append(milliseconds(before.duration(to: .now))) }
            }
            return times.sorted()[times.count / 2]
        }
        let (together, waiting) = (time(waiting: false), time(waiting: true))
        print(
            String(
                format: "{\"steps\":%d,\"together_ms\":%.3f,\"waiting_ms\":%.3f,\"extra_ms_per_step\":%.4f}", steps,
                together, waiting, (waiting - together) / Double(steps)))
    }
}

/// How the CPU gets a result of every step, in `eventWait`.
enum StepWait: String, CaseIterable {
    /// Never. All steps are in one command buffer.
    case together
    /// Each step has a command buffer, and the CPU waits for it to end before it sends the next one.
    case buffers
    /// All steps are sent at once. After each step the GPU signals a shared event, and waits until the CPU has answered.
    case event
    /// The same, but the CPU checks the event in a loop and does not sleep.
    case spinning
}

/// Runs chains of 28 and 40 GPU steps in plain Metal, in each way of `StepWait`, and prints the extra time per step. It shows what a wait costs when the command buffers do not have to end. "work" sets the length of a step.
func eventWait(_ arguments: Arguments) throws {
    let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void step(device float* values [[buffer(0)]], constant uint& work [[buffer(1)]], uint index [[thread_position_in_grid]]) {
            float value = values[index];
            for (uint round = 0; round < work; round++) { value = fma(value, 0.999f, 0.001f); }
            values[index] = value;
        }
        """
    let device = MTLCreateSystemDefaultDevice()!
    let queue = device.makeCommandQueue()!
    let pipeline = try device.makeComputePipelineState(
        function: device.makeLibrary(source: source, options: nil).makeFunction(name: "step")!)
    let count = 1 << 16
    let values = device.makeBuffer(length: count * 4, options: .storageModeShared)!
    var work = UInt32(arguments.int("work", default: 4000))
    /// Adds one step to a command buffer.
    func encode(_ buffer: MTLCommandBuffer) {
        let encoder = buffer.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(values, offset: 0, index: 0)
        encoder.setBytes(&work, length: 4, index: 1)
        encoder.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }
    var sum: Float = 0
    /// Reads one value of the last step, as the picks of a router would be read.
    func read() { sum += values.contents().load(as: Float.self) }
    for steps in [28, 40] {
        /// The median time of one chain.
        func time(_ wait: StepWait) -> Double {
            var times: [Double] = []
            for round in 0 ..< 60 {
                let before = ContinuousClock.now
                var buffer = queue.makeCommandBuffer()!
                switch wait {
                case .together:
                    for _ in 0 ..< steps { encode(buffer) }
                    buffer.commit()
                case .buffers:
                    for step in 0 ..< steps {
                        encode(buffer)
                        buffer.commit()
                        guard step < steps - 1 else { break }
                        buffer.waitUntilCompleted()
                        read()
                        buffer = queue.makeCommandBuffer()!
                    }
                case .event, .spinning:
                    let event = device.makeSharedEvent()!
                    for step in 0 ..< steps {
                        encode(buffer)
                        guard step < steps - 1 else { break }
                        buffer.encodeSignalEvent(event, value: UInt64(2 * step + 1))
                        buffer.encodeWaitForEvent(event, value: UInt64(2 * step + 2))
                    }
                    buffer.commit()
                    for step in 0 ..< steps - 1 {
                        let value = UInt64(2 * step + 1)
                        if wait == .spinning {
                            var checks = 0
                            while event.signaledValue < value {
                                checks += 1
                                // A failed command buffer never signals. Its status is slower to read than the event, so it is read rarely.
                                if checks % 1_000_000 == 0, buffer.status == .error { fatalError("the GPU failed: \(String(describing: buffer.error))") }
                            }
                        } else {
                            guard event.wait(untilSignaledValue: value, timeoutMS: 10_000) else { fatalError("the GPU did not answer") }
                        }
                        read()
                        event.signaledValue = value + 1
                    }
                }
                buffer.waitUntilCompleted()
                guard buffer.status == .completed else { fatalError("the GPU failed: \(String(describing: buffer.error))") }
                if round >= 10 { times.append(milliseconds(before.duration(to: .now))) }
            }
            return times.sorted()[times.count / 2]
        }
        let together = time(.together)
        for wait in StepWait.allCases {
            let total = time(wait)
            print(
                String(
                    format: "{\"steps\":%d,\"wait\":\"%@\",\"total_ms\":%.3f,\"extra_ms_per_step\":%.4f}", steps, wait.rawValue,
                    total, (total - together) / Double(steps)))
        }
    }
    guard sum.isFinite else { fatalError("the steps gave no number") }
}

/// Times every dense product of the layers in "layers" (such as "0,3") on random prompt rows, for each
/// row count in "rows", and prints one JSON line per product. It reads only those tensors, so it
/// needs little memory. Run it with `MLX_ENABLE_INT8_QMM=1` to time MLX's 8-bit products, on an MLX
/// that has them.
func products(_ arguments: Arguments) throws {
    let directory = URL(fileURLWithPath: arguments.string("model"))
    /// Reads one JSON file of the checkpoint.
    func json(_ name: String) throws -> [String: Any] {
        try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appending(path: name))) as! [String: Any]
    }
    let files = try json("model.safetensors.index.json")["weight_map"] as! [String: String]
    let quantization = try json("config.json")["quantization"] as! [String: Any]
    let layers = arguments.string("layers").split(separator: ",").map { ".layers.\($0)." }
    let rowCounts = arguments.string("rows").split(separator: ",").compactMap { Int($0) }
    let names = files.keys.filter { name in
        name.hasSuffix(".scales") && !name.contains("ngram") && (layers.contains { name.contains($0) })
    }.map { String($0.dropLast(".scales".count)) }.sorted()
    var shards: [String: [String: MLXArray]] = [:]
    /// The tensor `name`, read lazily from its file.
    func tensor(_ name: String) throws -> MLXArray {
        let file = files[name]!
        if shards[file] == nil { shards[file] = try loadArrays(url: directory.appending(path: file)) }
        return shards[file]![name]!
    }
    for name in names {
        let (weight, scales, biases) = try (tensor("\(name).weight"), tensor("\(name).scales"), tensor("\(name).biases"))
        // Routed experts hold one matrix per expert and run in their own kernels.
        guard weight.ndim == 2 else { continue }
        eval(weight, scales, biases)
        let own = quantization[name] as? [String: Any]
        let groupSize = own?["group_size"] as? Int ?? quantization["group_size"] as! Int
        let inputs = scales.dim(1) * groupSize
        let bits = weight.dim(1) * 32 / inputs
        for rows in rowCounts {
            let x = MLXRandom.normal([1, rows, inputs]).asType(scales.dtype)
            eval(x)
            var times: [Double] = []
            for round in 0 ..< 25 {
                let start = ContinuousClock.now
                eval(quantizedMM(x, weight, scales: scales, biases: biases, transpose: true, groupSize: groupSize, bits: bits))
                let duration = start.duration(to: .now)
                // The first rounds compile the kernel and wake the GPU.
                if round >= 5 { times.append(Double(duration.components.attoseconds) / 1e15) }
            }
            times.sort()
            print(
                String(
                    format: "{\"name\":\"%@\",\"rows\":%d,\"inputs\":%d,\"outputs\":%d,\"bits\":%d,\"group\":%d,\"median_ms\":%.4f,\"minimum_ms\":%.4f}",
                    name, rows, inputs, weight.dim(0), bits, groupSize, times[times.count / 2], times[0]))
        }
    }
}

// MARK: - Sampler

/// Times the default sampling of Qwen (temperature 1, top-p 0.95, top-k 20) on made-up scores, without a model. "rows" is the number of tokens in the step.
func sampler(_ arguments: Arguments) {
    let vocabulary = arguments.int("vocabulary", default: 248_320)
    let sampler = TopPSampler(temperature: 1, topP: 0.95, topK: 20, seed: 1)
    /// The median time of 60 runs, after 10 runs that compile the kernels.
    func median(_ body: () -> MLXArray) -> Double {
        var times: [Double] = []
        for round in 0 ..< 70 {
            let start = ContinuousClock.now
            eval(body())
            let duration = start.duration(to: .now)
            if round >= 10 { times.append(Double(duration.components.attoseconds) / 1e15) }
        }
        return times.sorted()[30]
    }
    for rows in (arguments.values["rows"] ?? "1,2,8,16").split(separator: ",").compactMap({ Int($0) }) {
        // Scores with a few clear candidates, as a model gives them.
        let logits = MLXRandom.normal([rows, vocabulary], key: MLXRandom.key(7)) * 3
        eval(logits)
        print(
            String(
                format: "{\"rows\":%d,\"distribution_ms\":%.3f,\"sample_ms\":%.3f}",
                rows, median { sampler.logProbabilities(logits: logits) }, median { sampler.sample(logits: logits) }))
    }
}

// MARK: - Main

let commandLine = CommandLine.arguments
let arguments = Arguments(commandLine.dropFirst(2))
switch commandLine.count > 1 ? commandLine[1] : "" {
case "render": try await render(arguments)
case "logits": try await logits(arguments)
case "sequence": try await sequence(arguments)
case "products": try products(arguments)
case "ssd-read": try ssdRead(arguments)
case "gpu-wait": gpuWait(arguments)
case "event-wait": try eventWait(arguments)
case "sampler": sampler(arguments)
case "cache-attention": cacheAttention(arguments)
default: print("usage: oiu-compare render|logits|sequence|products|ssd-read|gpu-wait|event-wait|sampler|cache-attention --name value ...")
}
