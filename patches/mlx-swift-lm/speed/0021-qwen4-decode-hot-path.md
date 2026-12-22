# Qwen4 decode hot path: direct n-gram rows and a prepared MTP head

Applies after `speed/0020`.

## Why

- In every Qwen4 decode or verify step, layer 2 looks up 16 n-gram rows per token in the file-backed shards. The MLX lookup hashes the tokens on the GPU, reads the row numbers back, then runs a gather on each touched shard's CPU stream, a concatenation and a reorder: about 40 small operations a step. The hashing kernels also wait behind the GPU work queued before them.
- The Qwen4 MTP head never fused its quantized projections, and it cast its bfloat16 router to float32 in every draft and commit. `LanguageModel.prepare()` does this for the target, but drafters are not `LanguageModel`s, so the loader never prepared them.

## The change

- `Qwen4ExpNGramEmbedding`: a step of 1 to 16 tokens in one row, with file-backed 4-bit or 8-bit affine shards and bfloat16 scales and biases, hashes its tokens on the CPU stream and calls `directLookup`. That reads and dequantizes the rows on the CPU, one shard per thread, into one `MLXArray`. Other steps and resident tables keep the MLX lookup.
- `FileBackedQuantizedEmbedding.readsRowsDirectly` and `dequantizedRows(_:into:)`: the row reader. It repeats MLX's `affine_dequantize` kernel (one fused multiply-add in float, rounded once to bfloat16), so the rows match the MLX lookup bit for bit.
- `MTPDrafterPreparing` (`MTPDrafterModel.swift`): a hook that `prepareInferenceState`, and so `materializeModelForInference`, calls on drafters after their weights load. `Qwen4ExpMTPDraftModel` and `Qwen4MoEMTPDraftModel` adopt it and call `Qwen4ExpMTPPredictor.prepareFusedProjections()`: the fused q, k, v and indexer projection, the shared expert fusion where the group sizes allow it, and the float32 router.

## Checks

- `Qwen4MoETests.testDirectShardLookupMatchesTheMLXLookup`: file-backed shards read directly give the logits of resident shards bit for bit, with 4-bit and 8-bit shards, in prefill, decode and a 3-token verify step.
- `Qwen4MoETests.testPreparedDrafterMatchesThePlainOne`: the prepared head drafts the same tokens and fills the same caches as the plain head, bit for bit.
- On the Mac mini (M6, 32 GB), teacher forcing with `Qwen4-35B-A3B-oQ4e-mtp` (1,000 prompt and 128 answer tokens, answer chunks of 1, 2 and 16) wrote identical files with the direct lookup and the MLX lookup.

## Results

See [performance](../../../docs/technical/performance.md#qwen4-decode-hot-path). The direct lookup made file edits with long copies about 2.5% faster. Prose and long-context decode moved within the noise. The prepared head did not change the speed measurably.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
