# Tensor-unit prompt attention for Qwen4, based on oMLX

Adds `Libraries/MLXLMCommon/Models/Qwen4ExpPromptAttentionNAX.swift` and `Tests/MLXLMTests/Qwen4ExpPromptAttentionNAXTests.swift`, and changes `Qwen4Exp.swift`, `Qwen4ExpPromptKernels.swift`, and `Qwen4ExpPromptAttentionBenchmarkTests.swift`. `Qwen4PromptKernels.attention` controls it.

## Why

On M5 and newer GPUs with Metal 4 tensor units, oMLX's tensor-unit kernels (`qsa_nax.py`) read prompts faster than both MLX's sparse attention and the `simdgroup_matrix` kernels of `qwen4/prompt-attention-simdgroup`. A 21,004-token prompt on the Mac mini (M6, 32 GB) took about 1.7 s longer with MLX's path than with these kernels.

## The change

On GPUs with tensor units (M5 and newer), for bf16, head dim 256, compression ratio 4 and 8 to 16 query heads per kv head, a prompt step longer than the kernel row limit runs three tensor-unit kernels (reusing the MLX-matching norms and rotary of `qwen4/prompt-attention-simdgroup`):

- **Indexer block scores.** Scores each query against the pooled key blocks with a tensor-unit multiply into float32 `[rows, blocks]`.
- **Indexer top-k.** An 8-bit atomic-histogram radix select picks the highest visible blocks per query, in ascending block order. Unused picks hold `n`, the block count, so the attention kernel skips them.
- **Block attention.** One threadgroup of two simdgroups runs one (query, kv head) on 16-row tensor-unit tiles, reading the picked blocks and then the query's own block up to itself with an online softmax, and writing `[1, rows, heads, dims]` directly.

The block attention puts the query heads of one kv head in the rows of one 16-row tile, so it needs 8 to 16 heads per kv head; with fewer, the rows past the heads would write into the next kv head's output. The kv cache must be a plain `KVCacheSimple`, and the batch must be 1. M1 to M4 GPUs use the MIT `simdgroup_matrix` path of `qwen4/prompt-attention-simdgroup`, and other shapes fall back to `qwen4/prompt-attention-kernels` or MLX. `Qwen4PromptKernels.recommended` now returns `.all` on every Apple Silicon GPU.

## Checks

`Qwen4ExpPromptAttentionNAXTests` compares each kernel with a float32 MLX reference on small shapes, with non-zero offsets, and returns early on GPUs without tensor units. `Qwen4ExpPromptAttentionBenchmarkTests` (`QWEN4_ATTENTION_BENCHMARK=1`) switches to timing the NAX kernels on M5 and newer GPUs. In oiu on the Mac mini (M6, 32 GB), Qwen4-35B-A3B teacher forcing over 4,000 prompt and 128 answer tokens gave a largest logit difference of 2.25 against a limit of 4.62 (twice the noise between 512- and 4,096-token chunks), and a largest answer-token difference of 0.62 against 1.19, with no top-token changes.

## Results

On the Mac mini (M6, 32 GB), in oiu, a 21,004-token prompt took 13.26 to 13.33 s with these kernels (and the norms and rotary of `qwen4/prompt-attention-simdgroup`) and 15.0 s without the attention kernel. A 31,580-token prompt took 20.37 to 20.41 s and 22.4 s. At 2,048 rows with 20,000 tokens cached, the indexer scores and top-k take 1.4 and 2.0 ms against 14.4 ms for MLX's path, and the norms and rotary 0.43 ms against 1.2 ms.

## Licence

This patch and this note use the [Apache License, Version 2.0](../../LICENSE-APACHE). They adapt the Metal source of `qsa_nax.py` from [oMLX](https://github.com/jundot/omlx), Copyright 2025 oMLX contributors, changed for mlx-swift-lm. The new Swift file carries the same copyright and licence notice and states that it is a modified version.
