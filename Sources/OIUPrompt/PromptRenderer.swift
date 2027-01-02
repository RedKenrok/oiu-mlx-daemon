import Foundation
import Jinja
import OIUConfig
import OIUProtocol
import os

/// A prompt after the chat template, image geometry planning, and the tokenizer.
public struct RenderedPrompt: Sendable {
    public var tokens: [Int]
    /// Cache keys parallel to `tokens`: identical for text tokens, and deterministic negative hashes
    /// at each image placeholder position so prompts with different images never collide in caches.
    public var cacheKeys: [Int]
    /// Token ranges of each expanded image placeholder run in `tokens`.
    public var imageRanges: [Range<Int>]
    /// Validated images and pre-expansion tokens waiting to be converted into MLX arrays inside `EngineActor`.
    public var pendingImages: PendingPromptImages?
    /// True when the prompt ends inside an open think block, so the first
    /// generated text is reasoning.
    public var primedReasoning: Bool
    /// The token position where the last message ends and the generation prompt
    /// begins, when the template makes that clear. The next step of the same
    /// conversation shares the prompt up to here.
    public var resumeLength: Int?
    /// Positions where the prompt cache should take a snapshot: the end of the
    /// stable start (system prompt and tools) and the end of the last message.
    public var snapshotPoints: [Int]
    /// The end of the stable start (system prompt and tools), from which other conversations can start too.
    public var stableStart: Int? = nil
    /// True when segmented encoding fell back to one-pass tokenizing for this prompt.
    public var segmentationFallback: Bool
    /// Tokens that end the answer to this prompt, next to the end tokens of the model.
    public var endTokens: Set<Int> = []

    /// Creates a rendered prompt, defaulting `cacheKeys` to `tokens` for text-only callers.
    public init(
        tokens: [Int], cacheKeys: [Int]? = nil, imageRanges: [Range<Int>] = [],
        pendingImages: PendingPromptImages? = nil,
        primedReasoning: Bool, resumeLength: Int? = nil, snapshotPoints: [Int] = [],
        segmentationFallback: Bool = false
    ) {
        self.tokens = tokens
        self.cacheKeys = cacheKeys ?? tokens
        self.imageRanges = imageRanges
        self.pendingImages = pendingImages
        self.primedReasoning = primedReasoning
        self.resumeLength = resumeLength
        self.snapshotPoints = snapshotPoints
        self.segmentationFallback = segmentationFallback
    }
}

/// Renders the model's chat template the way Python transformers does.
///
/// mlx-swift-lm's own path converts messages to plain Swift dictionaries,
/// and swift-jinja sorts their keys. This renderer passes ordered values
/// straight to swift-jinja, with the same options transformers uses
/// (trim_blocks and lstrip_blocks), so the prompt matches token for token.
public struct PromptRenderer: Sendable {
    public let modelName: String
    let template: Template
    public let tokenizer: any PromptTokenizer
    let specialTokens: [String: Jinja.Value]
    /// The tokens of the last stable start. Agents send the same system prompt and
    /// tools on every request, so this saves encoding thousands of tokens again.
    let stableStartTokens = OSAllocatedUnfairLock<(text: String, tokens: [Int])?>(initialState: nil)
    /// Tokenizes prompts piece by piece so special-token strings in message data stay plain text.
    let segmentedEncoder: SegmentedEncoder?
    /// Model family conventions chosen once from the checkpoint's `config.json`.
    public let family: any ModelFamily
    /// The family's tokens for completing in the middle, or nil when the tokenizer does not have each of them as one token.
    let fillInMiddle: FillInMiddleTokens?
    /// Raw Jinja chat template source used by the family to check supported template variables.
    let templateSource: String
    /// Pure-Swift image placeholder geometry for expanding tokens without building MLX arrays.
    public let imageGeometry: ImagePlaceholderGeometry?
    /// Image size rule supplied by the model family (or uio's `claude-high` fallback).
    public let imageSizeRule: any ImageSizeRule
    /// The scaled sizes of images seen before.
    private let scaledImageSizes = ScaledImageSizes()
    /// Tracks whether a segmentation fallback has already been logged for this model.
    private let loggedSegmentationFallback = OSAllocatedUnfairLock(initialState: false)
    /// Tracks template feature warnings already logged for this model so each warning logs once.
    private let loggedTemplateWarnings = OSAllocatedUnfairLock<Set<String>>(initialState: [])
    /// Counts how many prompts fell back from segmented encoding to one-pass tokenizing.
    let segmentationFallbackCount = OSAllocatedUnfairLock(initialState: 0)

    /// Initializes a prompt renderer for `modelDirectory` using pure-Swift image geometry for VLMs.
    public init(
        modelDirectory: URL, tokenizer: any PromptTokenizer, chatTemplate: String? = nil,
        modelName: String? = nil, cacheDirectory: URL? = nil,
        imageGeometry: ImagePlaceholderGeometry? = nil
    ) throws {
        let resolvedName = modelName ?? modelDirectory.lastPathComponent
        self.modelName = resolvedName
        let templateFile = modelDirectory.appending(path: "chat_template.jinja")
        let configuration =
            (try? Data(contentsOf: modelDirectory.appending(path: "tokenizer_config.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
        let source: String
        if let chatTemplate, !chatTemplate.isEmpty {
            let expanded = Configuration.expand(chatTemplate)
            do {
                source = try String(contentsOfFile: expanded, encoding: .utf8)
            } catch {
                throw APIError.server("Could not read chat_template at \(expanded).")
            }
        } else if let text = try? String(contentsOf: templateFile, encoding: .utf8) {
            source = text
        } else if let text = configuration["chat_template"] as? String, !text.isEmpty {
            source = text
        } else {
            let folderName = modelDirectory.lastPathComponent
            throw APIError.server(
                ChatTemplateFetcher.missingTemplateMessage(
                    for: modelDirectory, modelName: resolvedName, folderName: folderName))
        }
        template = try Template(source, with: .init(lstripBlocks: true, trimBlocks: true))
        templateSource = source
        let detectedFamily = ModelFamilyRegistry.detect(in: modelDirectory)
        family = detectedFamily
        for warning in detectedFamily.validateTemplate(source, modelName: resolvedName) {
            log(warning)
        }
        self.tokenizer = tokenizer
        fillInMiddle = detectedFamily.fillInMiddle.flatMap { tokens in
            [tokens.prefix, tokens.suffix, tokens.middle]
                .allSatisfy { Self.singleToken($0, in: tokenizer) != nil } ? tokens : nil
        }
        segmentedEncoder = SegmentedEncoder(
            modelDirectory: modelDirectory, tokenizer: tokenizer, cacheDirectory: cacheDirectory)
        var tokens: [String: Jinja.Value] = [:]
        for key in ["bos_token", "eos_token", "pad_token", "unk_token"] {
            if let value = configuration[key] as? String { tokens[key] = .string(value) }
        }
        specialTokens = tokens
        imageSizeRule = detectedFamily.imageSizeRule(in: modelDirectory)
        self.imageGeometry =
            imageGeometry
            ?? ImagePlaceholderGeometry.load(
                modelDirectory: modelDirectory, tokenizer: tokenizer, family: detectedFamily)
    }

    /// Returns true when the template references `reasoning_effort` along with all four Qwen4
    /// effort names (`xhigh`, `high`, `low`, `off`), regardless of whitespace or formatting.
    static func detectsQwen4Effort(in templateSource: String) -> Bool {
        Qwen4Family.detectsQwen4Effort(in: templateSource)
    }

    /// Pre-converted Jinja context shared across the up to four template renders of one request
    /// (full prompt, without generation prompt, lastQueryEnd, and stableStart) so messages and
    /// tool schemas are adapted and converted to `Jinja.Value` only once per request.
    private struct PreparedRenderContext {
        let adapted: ChatRequest
        let messageValues: [Jinja.Value]
        let baseContext: [String: Jinja.Value]
    }

    /// Adapts `request` and converts its messages, tools, and template arguments to `Jinja.Value` once.
    private func prepareRenderContext(for request: ChatRequest) -> PreparedRenderContext {
        let adapted = family.adapt(request)
        var context = specialTokens
        if let tools = adapted.tools { context["tools"] = .array(tools.map(\.jinjaValue)) }
        let thinking = family.templateArguments(for: adapted, templateSource: templateSource)
        if let warning = thinking.warning {
            logTemplateWarningOnce(warning)
        }
        for (key, value) in thinking.arguments { context[key] = value.jinjaValue }
        for (key, value) in adapted.templateArguments { context[key] = value.jinjaValue }
        return PreparedRenderContext(
            adapted: adapted,
            messageValues: adapted.messages.map(\.jinjaValue),
            baseContext: context)
    }

    /// Renders `messages` against a pre-built `baseContext`.
    private func renderPrepared(
        messages: [Jinja.Value], baseContext: [String: Jinja.Value], generationPrompt: Bool
    ) throws -> String {
        var context = baseContext
        context["messages"] = .array(messages)
        context["add_generation_prompt"] = .boolean(generationPrompt)
        do {
            return try template.render(context)
        } catch is TemplateException {
            // Leave the template's raise_exception message out of the error because a template can
            // build it from the conversation text.
            throw APIError.invalidRequest("The chat template refused the conversation.")
        } catch {
            throw APIError.invalidRequest("The chat template failed to render the conversation.")
        }
    }

    /// Renders a chat request into tokens, cache keys, pending image inputs, reasoning priming state, and snapshot points.
    public func render(_ request: ChatRequest) throws -> RenderedPrompt {
        if let rawPrompt = request.rawPrompt { return try renderRaw(rawPrompt, suffix: request.rawSuffix) }
        let prepared = prepareRenderContext(for: request)
        let adapted = prepared.adapted
        let text = try renderPrepared(
            messages: prepared.messageValues, baseContext: prepared.baseContext, generationPrompt: true)
        let messagesText = try? renderPrepared(
            messages: prepared.messageValues, baseContext: prepared.baseContext, generationPrompt: false)
        let generationPromptSuffix: Substring =
            if let messagesText, text.utf8.starts(with: messagesText.utf8) {
                text[text.utf8.index(text.startIndex, offsetBy: messagesText.utf8.count)...]
            } else {
                ""
            }
        let primed = Self.endsInsideReasoningBlock(generationPromptSuffix, delimiters: family.reasoningDelimiters)

        let baseTokens: [Int]
        let boundaries: [Int: Int]?
        var fellBack = false
        if let segmentedEncoder {
            // Only the message strings differ from the first render, so the tools and arguments are not converted again.
            let segments = PromptSegmenter.segments(of: text, request: adapted) { marked in
                try self.renderPrepared(
                    messages: marked.messages.map(\.jinjaValue), baseContext: prepared.baseContext,
                    generationPrompt: true)
            }
            if let segments {
                let pieces =
                    family.supportsQwenXMLToolSchema
                    ? PromptSegmenter.joiningToolCallBodies(segments, in: text) : segments
                let encoded = try segmentedEncoder.encode(pieces, in: text)
                baseTokens = encoded.tokens
                boundaries = encoded.boundaries
            } else {
                recordSegmentationFallback()
                fellBack = true
                baseTokens = tokenizer.encode(text: text, addSpecialTokens: false)
                boundaries = nil
            }
        } else {
            baseTokens = tokenizer.encode(text: text, addSpecialTokens: false)
            boundaries = nil
        }

        let (baseResumeLength, baseLastQueryEnd, baseStableStart) = snapshotPositions(
            for: prepared, text: text, messagesText: messagesText, tokens: baseTokens, boundaries: boundaries)

        guard !adapted.images.isEmpty else {
            var rendered = RenderedPrompt(
                tokens: baseTokens, primedReasoning: primed, resumeLength: baseResumeLength,
                snapshotPoints: [baseStableStart, baseLastQueryEnd, baseResumeLength].compactMap { $0 },
                segmentationFallback: fellBack)
            rendered.stableStart = baseStableStart
            return rendered
        }

        return try renderWithImages(
            adapted, baseTokens: baseTokens, baseResumeLength: baseResumeLength,
            baseLastQueryEnd: baseLastQueryEnd, baseStableStart: baseStableStart,
            primedReasoning: primed, segmentationFallback: fellBack)
    }

    /// The number of `text` when the tokenizer reads it as one token, and nil otherwise.
    private static func singleToken(_ text: String, in tokenizer: any PromptTokenizer) -> Int? {
        let tokens = tokenizer.encode(text: text, addSpecialTokens: false)
        return tokens.count == 1 && tokens[0] == tokenizer.convertTokenToId(text) ? tokens[0] : nil
    }

    /// Encodes text that a client wrote for the model itself, without the chat template. With a `suffix`, the model writes the text between the two.
    ///
    /// Special tokens in the text count as special tokens, because editors use them to mark the text around the cursor. In chat messages they stay plain text.
    private func renderRaw(_ prompt: String, suffix: String?) throws -> RenderedPrompt {
        var text = prompt
        if let suffix {
            guard let fillInMiddle else {
                throw APIError.invalidRequest(
                    "\"suffix\" is not supported by the model \"\(modelName)\", because it cannot complete in the middle of a text."
                )
            }
            text = fillInMiddle.prompt(before: prompt, after: suffix)
        }
        // The tokenizer adds the tokens that the model expects at the start, unless the client already wrote them.
        let hasStartToken = tokenizer.bosToken.map { !$0.isEmpty && text.hasPrefix($0) } ?? false
        let tokens = tokenizer.encode(text: text, addSpecialTokens: !hasStartToken)
        guard !tokens.isEmpty else { throw APIError.invalidRequest("\"prompt\" must hold at least one token.") }
        var snapshot: Int?
        var endTokens: Set<Int> = []
        // An editor can also write the tokens itself, so this looks at the text and not at `suffix`.
        if let fillInMiddle, let gap = text.range(of: fillInMiddle.suffix), text.contains(fillInMiddle.middle),
            let marker = Self.singleToken(fillInMiddle.suffix, in: tokenizer), let end = tokens.firstIndex(of: marker)
        {
            endTokens = Set(fillInMiddle.ends.compactMap { Self.singleToken($0, in: tokenizer) })
            // The text after the cursor follows the text that changes, so the last line before the cursor counts.
            snapshot = lastLineStart(of: String(text[..<gap.lowerBound]), in: Array(tokens[..<end]))
        } else {
            snapshot = lastLineStart(of: text, in: tokens)
        }
        var rendered = RenderedPrompt(
            tokens: tokens, primedReasoning: false, resumeLength: snapshot, snapshotPoints: snapshot.map { [$0] } ?? [])
        rendered.endTokens = endTokens
        return rendered
    }

    /// The token position where the last line of raw `text` begins, or `nil` when a token spans that place.
    ///
    /// An editor sends the text before the cursor again after each change, and those changes are mostly in the last line.
    private func lastLineStart(of text: String, in tokens: [Int]) -> Int? {
        let withoutFinalBreaks = text.lastIndex { !$0.isNewline }
        guard let end = withoutFinalBreaks, let lineBreak = text[..<end].lastIndex(where: \.isNewline) else {
            return nil
        }
        return position(before: String(text[text.index(after: lineBreak)...]), endingAt: tokens.count, in: tokens)
    }

    /// Records a segmentation fallback, logging once per model and incrementing the per-renderer counter.
    private func recordSegmentationFallback() {
        segmentationFallbackCount.withLock { $0 += 1 }
        let shouldLog = loggedSegmentationFallback.withLock { logged -> Bool in
            guard !logged else { return false }
            logged = true
            return true
        }
        if shouldLog {
            log("prompt renderer: segmented encoding fell back to one-pass tokenizing for \(modelName)")
        }
    }

    /// Computes resumeLength, lastQueryEnd, and stableStart on `tokens` (before any image expansion).
    private func snapshotPositions(
        for prepared: PreparedRenderContext, text: String, messagesText: String?, tokens: [Int],
        boundaries: [Int: Int]?
    ) -> (resumeLength: Int?, lastQueryEnd: Int?, stableStart: Int?) {
        var resumeLength: Int?
        var lastQueryEnd: Int?
        if let messages = messagesText, text.utf8.starts(with: messages.utf8) {
            var messagesEnd = boundaries?[messages.utf8.count]
            if messagesEnd == nil {
                let suffix = String(text[text.utf8.index(text.startIndex, offsetBy: messages.utf8.count)...])
                messagesEnd =
                    suffix.isEmpty ? tokens.count : position(before: suffix, endingAt: tokens.count, in: tokens)
            }
            if let messagesEnd {
                // A template without a generation prompt ends with the messages.
                // The model must still read one token to answer, so the cache resumes before the last one.
                resumeLength = min(messagesEnd, tokens.count - 1)
                if let boundaries {
                    lastQueryEnd = lastQueryEndFromBoundaries(prepared, messages: messages, boundaries: boundaries)
                }
                if lastQueryEnd == nil {
                    lastQueryEnd = self.lastQueryEnd(
                        prepared, messages: messages, messagesEnd: messagesEnd, tokens: tokens)
                }
            }
        }
        let stable: Int?
        if let boundaries {
            stable = stableStartFromBoundaries(prepared, text: text, boundaries: boundaries)
        } else {
            stable = stableStart(prepared, text: text, tokens: tokens)
        }
        return (resumeLength, lastQueryEnd, stable)
    }

    /// Decodes each new image on arrival, scales it down to `imageSizeRule` (dropping raw bytes),
    /// expands image placeholders from scaled dimensions without building MLX arrays, and maps
    /// snapshot points into expanded indices.
    private func renderWithImages(
        _ adapted: ChatRequest, baseTokens: [Int], baseResumeLength: Int?, baseLastQueryEnd: Int?,
        baseStableStart: Int?, primedReasoning: Bool, segmentationFallback: Bool
    ) throws -> RenderedPrompt {
        guard let imageGeometry else {
            throw APIError.invalidRequest("This model does not support image input.")
        }
        // A new image is decoded here, so a corrupt one fails before admission. An image from an earlier turn
        // only needs its size, because the model mostly has it in its cache already.
        let scaledImages = try adapted.images.map { try scaledImageSizes.prepare($0, using: imageSizeRule) }
        let dimensions = scaledImages.map { (width: $0.width, height: $0.height) }
        let expanded = try imageGeometry.expand(dimensions: dimensions, in: baseTokens)
        let tokens = expanded.tokens
        let imageRanges = expanded.imageRanges
        let pendingImages = PendingPromptImages(
            images: scaledImages, baseTokens: baseTokens, imageTokenId: imageGeometry.imageTokenId)

        var cacheKeys = tokens
        for (imageIndex, range) in imageRanges.enumerated() where imageIndex < scaledImages.count {
            let image = scaledImages[imageIndex]
            for (patchOffset, tokenIndex) in range.enumerated() {
                cacheKeys[tokenIndex] = image.cacheKey(patchIndex: patchOffset)
            }
        }

        /// Maps a position before the image expansion to the same place after it.
        func expandedPosition(_ basePosition: Int) -> Int {
            Self.expandedPosition(
                forBasePosition: basePosition, imageRanges: imageRanges,
                markerTokensPerSide: imageGeometry.markerTokensPerSide)
        }
        let resumeLength = baseResumeLength.map(expandedPosition)
        let lastQueryEnd = baseLastQueryEnd.map(expandedPosition)
        let stableStart = baseStableStart.map(expandedPosition)

        // Never snapshot inside an image's patch token run so every image sits wholly in one segment.
        let safeSnapshots = [stableStart, lastQueryEnd, resumeLength].compactMap { $0 }.filter { point in
            !imageRanges.contains { $0.lowerBound < point && point < $0.upperBound }
        }
        var rendered = RenderedPrompt(
            tokens: tokens, cacheKeys: cacheKeys, imageRanges: imageRanges, pendingImages: pendingImages,
            primedReasoning: primedReasoning, resumeLength: resumeLength, snapshotPoints: safeSnapshots,
            segmentationFallback: segmentationFallback)
        rendered.stableStart = stableStart
        return rendered
    }

    /// Maps a token index in the pre-expansion `baseTokens` array to its corresponding index
    /// in the post-expansion `tokens` array after image placeholders were expanded to `imageRanges`, with
    /// `markerTokensPerSide` more tokens before and after each range.
    static func expandedPosition(
        forBasePosition basePosition: Int, imageRanges: [Range<Int>], markerTokensPerSide: Int = 0
    ) -> Int {
        var shift = 0
        for range in imageRanges {
            let baseImageIndex = range.lowerBound - markerTokensPerSide - shift
            if baseImageIndex < basePosition {
                shift += range.count - 1 + 2 * markerTokensPerSide
            } else {
                break
            }
        }
        return basePosition + shift
    }

    /// Returns true when `suffix` ends inside an unclosed reasoning block for `delimiters`.
    public static func endsInsideReasoningBlock(_ suffix: Substring, delimiters: ReasoningDelimiters?) -> Bool {
        guard let delimiters else { return false }
        let open = suffix.range(of: delimiters.start, options: .backwards)
        let close = suffix.range(of: delimiters.end, options: .backwards)
        return open.map { open in close.map { $0.lowerBound < open.lowerBound } ?? true } ?? false
    }

    /// Returns true when the generation prompt suffix ends inside an unclosed `<think>` block.
    static func endsInsideThinkBlock(_ suffix: Substring) -> Bool {
        endsInsideReasoningBlock(suffix, delimiters: ReasoningDelimiters(start: "<think>", end: "</think>"))
    }

    /// Placeholder user message reused for `stableStart` probes without re-converting per request.
    private static let stableStartPlaceholder: Jinja.Value = OrderedJSON.object(["role": "user", "content": "."])
        .jinjaValue

    /// Finds `lastQueryEnd` using segmented UTF-8 piece boundaries when available.
    private func lastQueryEndFromBoundaries(
        _ prepared: PreparedRenderContext, messages: String, boundaries: [Int: Int]
    ) -> Int? {
        guard let last = prepared.adapted.messages.lastIndex(where: { $0["role"]?.string == "user" }),
            last < prepared.adapted.messages.count - 1
        else { return nil }
        guard
            let probeText = try? renderPrepared(
                messages: Array(prepared.messageValues[...last]),
                baseContext: prepared.baseContext, generationPrompt: false),
            messages.utf8.starts(with: probeText.utf8)
        else { return nil }
        return boundaries[probeText.utf8.count]
    }

    /// Finds `stableStart` using segmented UTF-8 piece boundaries, matching one token before the
    /// last shared piece boundary.
    private func stableStartFromBoundaries(
        _ prepared: PreparedRenderContext, text: String, boundaries: [Int: Int]
    ) -> Int? {
        let hasSystem = prepared.adapted.messages.first?["role"]?.string == "system"
        let probeMessages =
            (hasSystem ? [prepared.messageValues[0]] : []) + [Self.stableStartPlaceholder]
        guard
            let probeText = try? renderPrepared(
                messages: probeMessages, baseContext: prepared.baseContext, generationPrompt: false)
        else { return nil }
        let shared = zip(text.utf8, probeText.utf8).prefix { $0 == $1 }.count
        let end = boundaries.filter { $0.key <= shared }.max { $0.key < $1.key }?.value ?? 0
        return end > 1 ? end - 1 : nil
    }

    /// The token position where `text` begins, given that it ends at `end`.
    ///
    /// The text is encoded on its own and must match the tokens just before `end`.
    /// If a token spans the boundary, there is no clean point, and the cache simply
    /// gets no snapshot there.
    func position(before text: String, endingAt end: Int, in tokens: [Int]) -> Int? {
        let encoded = tokenizer.encode(text: text, addSpecialTokens: false)
        guard !encoded.isEmpty, encoded.count < end, tokens[(end - encoded.count)..<end].elementsEqual(encoded)
        else { return nil }
        return end - encoded.count
    }

    /// Finds the end of the last user message.
    ///
    /// A new user message can change how a template renders the turns after the
    /// previous one. Qwen templates, for example, drop the think block of assistant
    /// turns before the last user message. A snapshot here keeps everything up to
    /// the last user message when the next user message arrives. Only the text after
    /// it is encoded, which in an agent loop is a few turns.
    private func lastQueryEnd(
        _ prepared: PreparedRenderContext, messages: String, messagesEnd: Int, tokens: [Int]
    ) -> Int? {
        guard let last = prepared.adapted.messages.lastIndex(where: { $0["role"]?.string == "user" }),
            last < prepared.adapted.messages.count - 1
        else { return nil }
        guard
            let probeText = try? renderPrepared(
                messages: Array(prepared.messageValues[...last]),
                baseContext: prepared.baseContext, generationPrompt: false),
            messages.utf8.starts(with: probeText.utf8)
        else {
            return nil
        }
        let suffix = String(messages[messages.utf8.index(messages.startIndex, offsetBy: probeText.utf8.count)...])
        return position(before: suffix, endingAt: messagesEnd, in: tokens)
    }

    /// Finds the end of the stable start: the text every conversation with the
    /// same system prompt and tools begins with.
    ///
    /// The template renders the conversation's system message (if any) with a
    /// placeholder user message. The text both renders share is the stable start,
    /// whatever the template does with the system prompt and the tools. The point
    /// sits one token before the end of the shared tokens, because the last shared
    /// token may merge with different text in another conversation.
    private func stableStart(_ prepared: PreparedRenderContext, text: String, tokens: [Int]) -> Int? {
        let hasSystem = prepared.adapted.messages.first?["role"]?.string == "system"
        let probeMessages =
            (hasSystem ? [prepared.messageValues[0]] : []) + [Self.stableStartPlaceholder]
        guard
            let probeText = try? renderPrepared(
                messages: probeMessages, baseContext: prepared.baseContext, generationPrompt: false)
        else { return nil }
        let sharedUTF8 = zip(text.utf8, probeText.utf8).prefix { $0 == $1 }.count
        guard sharedUTF8 > 0 else { return nil }
        // Back off to a valid UTF-8 scalar boundary if the divergence fell mid-code-point.
        var boundary = text.utf8.index(text.startIndex, offsetBy: sharedUTF8)
        while boundary > text.startIndex, String.Index(boundary, within: text) == nil {
            boundary = text.utf8.index(before: boundary)
        }
        let sharedText = String(text[..<boundary])
        guard !sharedText.isEmpty else { return nil }
        let sharedTokens: [Int]
        if let known = stableStartTokens.withLock({ $0 }), known.text == sharedText {
            sharedTokens = known.tokens
        } else {
            sharedTokens = tokenizer.encode(text: sharedText, addSpecialTokens: false)
            stableStartTokens.withLock { $0 = (sharedText, sharedTokens) }
        }
        let point = commonPrefixLength(sharedTokens, tokens) - 1
        return point > 0 ? point : nil
    }

    /// Maps an OpenAI or uio effort to one of Qwen4's levels: off, low, high and xhigh.
    static func templateEffort(_ effort: String) -> String? {
        Qwen4Family.templateEffort(effort)
    }

    /// Logs a template warning once per renderer instance.
    private func logTemplateWarningOnce(_ warning: String) {
        let shouldLog = loggedTemplateWarnings.withLock { logged -> Bool in
            guard !logged.contains(warning) else { return false }
            logged.insert(warning)
            return true
        }
        if shouldLog {
            log("prompt renderer: \(warning)")
        }
    }

    public func renderText(_ request: ChatRequest, generationPrompt: Bool = true) throws -> String {
        let prepared = prepareRenderContext(for: request)
        return try renderPrepared(
            messages: prepared.messageValues, baseContext: prepared.baseContext, generationPrompt: generationPrompt)
    }
}
