# Clean-room MIT prompt attention, indexer scoring, and top-k kernels for Qwen4

Lives in its own file `Libraries/MLXLMCommon/Models/Qwen4ExpPromptAttention.swift`, controlled by `Qwen4PromptKernels.attention`, and includes small-shape Metal GPU tests in `Tests/MLXLMTests/Qwen4ExpPromptKernelTests.swift`.

## Why

The previous prompt attention patch derived its Metal kernel code from oMLX, under the Apache License 2.0, which did not fit the MIT licence of this patch. In addition, its top-k kernel compiled a separate Metal pipeline for every integer value of `PER = ceil(blocks / threads)` as a conversation grew.

## The change

This patch writes all four prompt-attention kernels from scratch under the MIT License from Qwen4's mathematical specification:

- **Fused Q/K RMSNorm, partial RoPE, and gate split.** Normalizes `q` and `k` (supporting both raw and `1 + w` converted norm weights), applies interleaved partial rotary embeddings to the first `ropeDimensions`, and splits the attention gate in one kernel.
- **Fused indexer block scoring.** Scores query blocks against pooled key blocks with exact causal masking.
- **Deterministic block top-k with power-of-two `PER`.** Selects top-k key blocks per query block using an in-threadgroup bitonic/insertion selection with `PER` rounded up to a power of two (`nextPowerOfTwo`) so pipeline compilation stays bounded as conversations grow.
- **Block-sparse online-softmax FlashAttention.** Computes exact causal block-sparse attention (`GQA`, arbitrary `offset`, `headDim = 128`) using two compile-time matrix backends: Metal 4 `tensor_ops::matmul2d` on M5/M6 tensor-unit GPUs and `simdgroup_matrix` on M1–M4 GPUs, so the kernel runs and is verified on every Apple Silicon Mac.

## Checks

`Qwen4ExpPromptKernelTests` verifies all four kernels on Metal GPU against MLX reference implementations across small and edge-case shapes (including non-zero cache offsets, causal masking, partial RoPE, and block-sparse selection).

## Results

On the Mac mini (M6, 32 GB) and the MacBook Air (M1, 8 GB), these kernels are slower than MLX's own sparse attention path: on the Mac mini (M6, 32 GB), a 21,004-token prompt took 17.6 to 18.6 s with them and 15.0 to 16.1 s without them, on both matrix paths; on the MacBook Air (M1, 8 GB) at 2,048 rows with 20,000 cached tokens, their top-k kernel takes 213.5 ms against 47.4 ms for MLX. `qwen4/prompt-attention-simdgroup` (MIT `simdgroup_matrix` on M1 to M4) and `qwen4/prompt-attention-nax` (Apache-2.0 tensor units on M5 and newer) now run faster kernels in their place on every Apple Silicon GPU, leaving these portable kernels only for fallback shapes ([performance](../../../docs/technical/performance.md#qwen4-prompt-attention-on-apple-m1-to-m4)).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
