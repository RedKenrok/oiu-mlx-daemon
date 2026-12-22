# Qwen3.5 LLM and VLM 15-token wide verify and chained MTP drafts

Applies after `speed/0001`.

## Why

Verifying up to 15 drafts (from chained MTP drafts or `ContextCopyProposer`) in one forward pass speeds up repetitive edits and dense Qwen3.8-27B generation.

## The change

- Saves stacked recurrent and convolution checkpoints for batch size 1 in both `MLXLLM` and `MLXVLM` `Qwen35GatedDeltaNet` and raises `maximumNativeTargetCacheRewind` to 15.
- Raises `maximumBlockSize` to 8 on `Qwen35MTPDraftModel` and `Qwen35VLMNextNDraftModel`, chains additional drafts on the drafter's own hidden states in `Qwen35MTPShared.draftBlock`, and trims chained entries in `commitDrafterState`.

## Checks

`Qwen35MTPTests` (`verifyCheckpointsRewindToEveryToken`, `deepDraftsAndChunkedPrefillMatchGreedy`) passes.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
