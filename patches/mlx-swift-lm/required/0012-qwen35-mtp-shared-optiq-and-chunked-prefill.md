# Qwen3.5 MTP: shared implementation, OptiQ weights, and chunked prefill

Applies after `required/0011`. Keeps single-draft verification (`maximumBlockSize = 2`, `maximumNativeTargetCacheRewind = 1`). Wide verify and draft chaining live in `speed/0002`.

## Why

OptiQ Qwen3.5 and Qwen3.8 checkpoints place their MTP head in `optiq/mtp.safetensors` with separate quantization settings (`mtplx_mtp_quantization`). Upstream also duplicated about 320 lines between `MLXLLM` and `MLXVLM`, called synchronous `eval(state.cache)` between 512-token drafter chunks, and lacked `MTPChunkedPromptPrefillModel` on Qwen3.5 text and VLM targets.

## The change

- **Shared implementation.** Adds `Libraries/MLXLMCommon/Models/Qwen35MTPShared.swift` deduplicating OptiQ file validation, quantization override, chunked drafter prefill with `asyncEval`, warm resume, single-draft `draftBlock`, and `commitDrafterState`.
- **Safe OptiQ weight discovery.** Conforms both drafters to `AdditionalWeightFilesProviding`, validating that `mtp_file` stays inside the checkpoint folder (refusing leading `/` and `..` path components) and falling back to `optiq/mtp.safetensors`.
- **Chunked MTP prefill.** Conforms `Qwen35TextModel`, `Qwen35Model`, and `MLXVLM.Qwen35` to `MTPChunkedPromptPrefillModel`.

## Checks

`Qwen35MTPTests` (`optiqAuxiliaryFileLoadsWithFactory`, `mtpFileOutsideTheCheckpointIsRefused`) passes in both `MLXLLM` and `MLXVLM`.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
