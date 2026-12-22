# VLM support: OptiQ vision sidecar and direct image prompt preparation

Applies after `required/0005`.

## Why

OptiQ Qwen3.5 and Qwen3.8 checkpoints store their vision encoder in `optiq_vision.safetensors` outside `model.safetensors.index.json`, and a server with its own chat template renderer needs VLM processors to preprocess images and expand image placeholder tokens directly.

## The change

- **OptiQ vision sidecar.** `MLXVLM.Qwen35` conforms to `AdditionalWeightFilesProviding` returning `["optiq_vision.safetensors"]`, loading vision weights lazily only on the first image request. `MLXVLM.Qwen35.prepare` also drops transient `precomputedPositionIds` from returned target state.
- **Direct image prompt preparation.** New `ImagePromptPreparing` protocol and `PreparedImagePrompt` struct in `MLXLMCommon`, implemented by `Qwen3VLProcessor`, `Inkling2Processor`, and `MessageGeneratorUserInputProcessor`.

## Checks

`make test-vendor` and `PromptCacheCorrectnessTests.cachedImagePromptsMatchFreshAndSeparateDifferentImages` pass.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
