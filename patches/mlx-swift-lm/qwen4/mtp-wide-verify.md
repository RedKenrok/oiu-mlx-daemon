# Qwen4 LLM and VLM 15-token wide verify and chained MTP drafts

## Why

Upstream Qwen4 verified one draft per round and capped fused decode kernels at 8 rows. Supporting 15-token wide verify lets `ContextCopyProposer` (`common/mtp-context-copy`) verify up to 15 copied tokens in a single step.

## The change

- Writes stacked Gated DeltaNet recurrent checkpoints and PLE windows per kept token count and raises `maximumNativeTargetCacheRewind` to 15 on both `Qwen4ExpModel` and `Qwen4MoE`.
- Widens Qwen4 decode kernels from 8 to 16 token rows so 15-draft verify steps stay on the fused kernels.
- Raises `maximumBlockSize` to 8 and adds chained drafting on both `Qwen4ExpMTPDraftModel` and `Qwen4MoEMTPDraftModel`.

## Checks

`Qwen4MoETests` (`testVerifyCheckpointsRewindToEveryToken`, `testWideVerifyStepsLeaveTheModelUnchanged`, `testDeepDraftsWriteTheGreedyTokens`) passes. The tests of `qwen4/decode-kernels-8-bit` also run the hyper-connection and expert kernels with 16 rows.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
