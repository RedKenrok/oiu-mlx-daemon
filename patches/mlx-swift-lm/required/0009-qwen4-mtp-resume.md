# Continue Qwen4 LLM and VLM MTP drafters across generations

Applies after `required/0008` (uses the public continuation API from `required/0001`).

## Why

Without `ResumableMTPDrafterModel` conformance, `MTPSpeculativeTokenIterator` drops speculation whenever the main cache already holds a prefix, which happens on every agent turn after the first.

## The change

- Conforms `Qwen4ExpMTPDraftModel` (`MLXLLM`) and `Qwen4MoEMTPDraftModel` (`MLXVLM`) to `ResumableMTPDrafterModel` with chunked `resume` and `finalize` in `Qwen4ExpMTPPredictor`, counting held tokens through `CacheList` children because `CacheList.offset` is 0.

## Checks

`Qwen4MoETests.testMTPDecodingContinuesAWarmCache` passes.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
