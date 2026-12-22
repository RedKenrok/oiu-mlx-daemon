# Qwen3.5 MTP draft head vocabulary slicing

Applies after `speed/0017`.

## Why

Qwen3.5 and Qwen3.8 have a 248,320-token vocabulary. On every Multi-Token Prediction (MTP) draft token, the drafter projects its hidden state through the target model's full `lm_head` (or tied `embed_tokens`). On `Qwen3.5-0.8B` and `Qwen3.5-4B`, that single vocabulary projection dominates drafter latency because the drafter itself has only one transformer layer. The first 65,536 tokens (`0 ..< 65_536`) plus the special tokens (`248_044 ..< 248_320`) cover almost every English, code, and control token while reading about 26.5% of the head rows. Because the target model still verifies every drafted token against the full 248,320-token vocabulary, slicing the drafter head cannot change output correctness.

## What

- `Libraries/MLXLMCommon/Models/Qwen35MTPShared.swift`:
  - Adds `Qwen35MTPShared.DraftHeadCache`, which lazily caches storage-sharing `QuantizedLinear` views over rows `0 ..< 65_536` and `specialTokenStart ..< vocabularySize` for both untied `QuantizedLinear` `lm_head` and tied `QuantizedEmbedding` `embed_tokens`.
  - Fills the skipped middle range with `-infinity` before sampling so returned token IDs match the full vocabulary directly. Falls back to full-vocabulary `sampleMTPSeed` whenever the head is not quantized or does not match the expected layout.
  - Threads `vocabularySize`, `specialTokenStart`, and `draftHeadCache` through `prepareDrafterState`, `resumeDrafterState`, `draftBlock`, and `commitDrafterState`.
- `Libraries/MLXLLM/Models/Qwen35MTP.swift` and `Libraries/MLXVLM/Models/Qwen35MTP.swift`:
  - Stores a `DraftHeadCache` on `Qwen35MTPDraftModel` and `Qwen35VLMNextNDraftModel` and passes `configuration.vocabularySize` and `draftHeadCache` into all four `Qwen35MTPShared` entry points.
- `Tests/MLXLMTests/Qwen35SpeedPatchTests.swift`:
  - Adds `draftHeadCacheMatchesQuantizedHeadOnCommonAndSpecialRanges`, verifying both untied `QuantizedLinear` and tied `QuantizedEmbedding` heads on common and special token rows.

## Licence

MIT. See [patches/LICENSE-MIT](../../LICENSE-MIT).
