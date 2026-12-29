import Foundation
import Testing

@testable import OIUConfig
@testable import OIUProtocol

/// Unit tests covering `ModelFamilyRegistry` detection and all model families (`Qwen35Family`,
/// `Qwen4Family`, `MuseGlimmerFamily`, `Mistral5Family`, `GemmaFamily`, and `GenericFamily`).
struct ModelFamilyTests {
    /// Verifies that `ModelFamilyRegistry.detect` selects the expected family from `model_type` and `architectures`.
    @Test func detectsFamiliesFromModelTypeAndArchitectures() {
        #expect(ModelFamilyRegistry.detect(modelType: "qwen3_5").identifier == "qwen35")
        #expect(ModelFamilyRegistry.detect(modelType: "qwen3_8").identifier == "qwen35")
        #expect(ModelFamilyRegistry.detect(modelType: "qwen4_moe").identifier == "qwen4")
        #expect(ModelFamilyRegistry.detect(modelType: "muse_glimmer").identifier == "muse_glimmer")
        #expect(ModelFamilyRegistry.detect(modelType: "muse_spark").identifier == "generic")
        #expect(ModelFamilyRegistry.detect(modelType: "gemma3").identifier == "gemma")
        #expect(ModelFamilyRegistry.detect(modelType: "gemma4").identifier == "gemma4")
        #expect(ModelFamilyRegistry.detect(modelType: "diffusion_gemma").identifier == "gemma4")
        #expect(ModelFamilyRegistry.detect(modelType: "mistral3").identifier == "generic")
        #expect(ModelFamilyRegistry.detect(modelType: "mistral_large5").identifier == "mistral5")
        #expect(
            ModelFamilyRegistry.detect(modelType: "", architectures: ["Qwen4ForConditionalGeneration"]).identifier
                == "qwen4")
        #expect(
            ModelFamilyRegistry.detect(modelType: "", architectures: ["Gemma4ForConditionalGeneration"]).identifier
                == "gemma4")
    }

    /// Verifies role mapping, tool-call normalization, reasoning delimiters, warm-up flags, and
    /// auxiliary MTP paths across every family.
    @Test func familyConventionsMatchSpecifications() throws {
        let request = try ChatRequest.parse(
            Data(
                #"""
                {
                  "model": "m",
                  "reasoning_effort": "xhigh",
                  "messages": [
                    {"role": "developer", "content": "sys"},
                    {"role": "user", "content": "hi"},
                    {"role": "system", "content": "interrupted"},
                    {"role": "assistant", "content": "", "tool_calls": [
                      {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{\"path\":\".\"}"}}
                    ]}
                  ]
                }
                """#.utf8))

        // Qwen3.5 / Qwen4 rewrite developer/later system roles and parse tool-call arguments into objects.
        let qwen35 = Qwen35Family()
        let qwen35Adapted = qwen35.adapt(request)
        #expect(qwen35Adapted.messages.map { $0["role"]?.string } == ["system", "user", "user", "assistant"])
        #expect(
            qwen35Adapted.messages[3]["tool_calls"]?.array?.first?["function"]?["arguments"]?["path"]?.string == ".")
        #expect(qwen35.reasoningDelimiters == ReasoningDelimiters(start: "<think>", end: "</think>"))
        #expect(qwen35.auxiliaryMTPFiles == ["optiq/mtp.safetensors"])
        #expect(!qwen35.warmUpNeedsPrimedCache)

        let qwen4 = Qwen4Family()
        #expect(qwen4.warmUpNeedsPrimedCache)
        #expect(qwen4.auxiliaryMTPFiles == ["optiq/mtp.safetensors"])
        let qwen4Template = "{% if reasoning_effort in ['xhigh','high','low','off'] %}{% endif %}"
        #expect(
            qwen4.templateArguments(for: request, templateSource: qwen4Template).arguments["reasoning_effort"]
                == .string("xhigh"))
        #expect(qwen4.validateTemplate(qwen4Template, modelName: "Q4").isEmpty)
        #expect(!qwen4.validateTemplate("{% if enable_thinking %}{% endif %}", modelName: "Q4").isEmpty)

        // Muse Glimmer keeps every role, parses arguments, and has no level without reasoning.
        let muse = MuseGlimmerFamily()
        let museAdapted = muse.adapt(request)
        #expect(museAdapted.messages.map { $0["role"]?.string } == ["developer", "user", "system", "assistant"])
        #expect(museAdapted.messages[3]["tool_calls"]?.array?.first?["function"]?["arguments"]?["path"]?.string == ".")
        #expect(
            muse.templateArguments(for: request, templateSource: "").arguments["reasoning_effort"] == .string("xhigh"))
        let levels = ["none", "off", "minimal", "low", "medium", "high", "xhigh", "max", "unknown"]
        #expect(
            levels.map(MuseGlimmerFamily.templateEffort)
                == ["low", "low", "low", "low", "medium", "high", "xhigh", "xhigh", nil])
        #expect(muse.writesRecipientFrames && muse.toolParserRejectsMissingNullableArguments)

        // Mistral 5 maps developer to system, keeps tool-call arguments as text, and has three levels.
        let mistral = Mistral5Family()
        let mistralAdapted = mistral.adapt(request)
        #expect(mistralAdapted.messages.map { $0["role"]?.string } == ["system", "user", "system", "assistant"])
        #expect(
            mistralAdapted.messages[3]["tool_calls"]?.array?.first?["function"]?["arguments"]?.string
                == #"{"path":"."}"#)
        #expect(
            levels.map(Mistral5Family.templateEffort)
                == ["low", "low", "low", "low", "high", "high", "max", "max", nil])
        #expect(
            mistral.templateArguments(for: request, templateSource: "").arguments["reasoning_effort"]
                == .string("max"))
        #expect(mistral.forcedToolCallPrefix(named: "ls") == "[TOOL_CALLS]ls[ARGS]")
        #expect(mistral.streamsExperts)

        // Gemma 3 and Gemma 4 preserve messages, declare sliding-window layers, and separate Gemma 4 reasoning.
        let gemma3 = GemmaFamily(isGemma4: false)
        #expect(gemma3.hasSlidingWindowLayers)
        #expect(gemma3.reasoningDelimiters == nil)
        #expect(gemma3.preferredToolCallFormat == "gemma")

        let gemma4 = GemmaFamily(isGemma4: true)
        #expect(gemma4.hasSlidingWindowLayers)
        #expect(gemma4.reasoningDelimiters == ReasoningDelimiters(start: "<|channel>", end: "<channel|>"))
        #expect(gemma4.preferredToolCallFormat == "gemma4")
        let gemma4Thinking = gemma4.templateArguments(
            for: request, templateSource: "{% if enable_thinking %}{% endif %}")
        #expect(gemma4Thinking.arguments["enable_thinking"] == .bool(true))
        #expect(gemma4Thinking.warning == nil)
        #expect(!gemma4.validateTemplate("{{ messages }}", modelName: "G4").isEmpty)

        // Generic family does not inject enable_thinking into templates that do not declare it.
        let generic = GenericFamily()
        let genericNoToggle = generic.templateArguments(for: request, templateSource: "{{ messages }}")
        #expect(genericNoToggle.arguments.isEmpty)
        #expect(genericNoToggle.warning != nil)
        let genericWithToggle = generic.templateArguments(
            for: request, templateSource: "{% if enable_thinking %}{% endif %}")
        #expect(genericWithToggle.arguments["enable_thinking"] == .bool(true))
        #expect(genericWithToggle.warning == nil)
    }

    /// Verifies that `ModelCatalog.capabilities` publishes `image_size` for vision checkpoints with a family rule.
    @Test func modelCapabilitiesExposeFamilyImageSizeDescriptor() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-fam-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3_5","vision_config":{}}"#.utf8)
            .write(to: directory.appendingPathComponent("config.json"))
        try Data(#"{"patch_size":16,"merge_size":2,"min_pixels":4096,"max_pixels":16777216}"#.utf8)
            .write(to: directory.appendingPathComponent("preprocessor_config.json"))

        var config = Configuration()
        config.model = directory.path
        let capabilities = ModelCatalog.capabilities(for: config)
        #expect(capabilities.vision)
        #expect(capabilities.reasoning)
        #expect(capabilities.imageSize?.patchSize == 16)
        #expect(capabilities.imageSize?.mergeSize == 2)
        #expect(capabilities.imageSize?.minPixels == 4_096)
        #expect(capabilities.imageSize?.maxPixels == 1_280 * 32 * 32)
    }

    /// A model completes in the middle only when its family was checked and its tokenizer names all three tokens.
    @Test(arguments: [
        ("qwen3_5", true, true), ("qwen3_5", false, false), ("qwen4", true, false), ("gemma3", true, false),
    ])
    func fillInMiddleNeedsFamilyAndTokens(modelType: String, hasTokens: Bool, isSupported: Bool) throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-fam-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data("{\"model_type\":\"\(modelType)\"}".utf8).write(to: directory.appendingPathComponent("config.json"))
        let contents = ["<|fim_prefix|>", "<|fim_suffix|>"] + (hasTokens ? ["<|fim_middle|>"] : [])
        let tokens = contents.map { "{\"content\":\"\($0)\"}" }.joined(separator: ",")
        try Data("{\"added_tokens\":[\(tokens)]}".utf8).write(to: directory.appendingPathComponent("tokenizer.json"))
        var config = Configuration()
        config.model = directory.path
        #expect(ModelCatalog.capabilities(for: config).fillInMiddle == isSupported)
    }
}
