# Copy the conv state out of the prompt chunk

Applies to `vendor/mlx-swift-lm`, on its own.

## Why

Qwen3.5-family models (`Qwen35` in MLXLLM and MLXVLM, `Qwen3Next`) and `FalconH1` keep the last `kernel - 1` rows of the convolution input as the cache's conv state. The code took them with `contiguous(input[0..., (-nKeep)..., 0...])`. Those rows already lie next to each other in memory, so MLX's `contiguous` returns a view of the same buffer and copies nothing. The conv state then keeps the whole convolution input of its prompt chunk alive: for Qwen3.8-27B about 20 KB per token per layer, or about 1 MB per token over its 48 linear-attention layers. Every snapshot of the prompt cache holds its own chunk this way. On the Mac mini (M6, 32 GB), a cache entry of 1,500 tokens held 2 to 3 GB that its arrays do not report, and uio runs with two subagents ran Metal out of memory. mlx-lm has the same code.

## The change

Take the rows with `take` along the sequence axis. A gather always writes a new array, so the state holds only its own rows. The values are the same: teacher forcing on Qwen3.8-27B gives byte-identical logits.

`MambaCache.restoreSpeculativeCheckpoint` had the same problem. It took one row of the stacked MTP checkpoints with `contiguous`, which kept every checkpoint of the step alive. It now takes the row with `take` as well.

Qwen4 kept rows the same way: `keepLast` in `Qwen4Exp.swift` (the conv states and the n-gram context of a step), the conv state of the prompt kernel path of `qwen4/prompt-gated-delta-net-kernels`, and `RewindableConvolutionCache` in `KVCache.swift` when it records a step and when it rewinds. These now use `copyRows` (in `KVCache.swift`), a helper that takes rows along axis 1 with `take`, so later code does not repeat the mistake.

## Checks

- `CopyRowsTests` shows that `contiguous` of the last rows stays inside its source buffer and that `copyRows` gets a buffer of its own with the same values.
- `Qwen4ExpTests`, `Qwen4MoETests` and `TokenSegmentableKVCacheTests` pass.
- On Qwen4-35B-A3B, prompts of 22,000 to 31,000 tokens left the same footprint with and without the copy, and the peak was 0.15 GB lower with it (`docs/technical/performance.md`).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
