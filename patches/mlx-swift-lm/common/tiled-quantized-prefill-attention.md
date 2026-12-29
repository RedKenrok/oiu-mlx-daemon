# Tiled query blocks for quantized prefill attention

Bounds temporary attention score memory during long quantized KV cache prefill on `head_dim = 256` (and `192` / `512` / MLA) checkpoints.

## Why

`AttentionUtils.swift` sends prompt steps over a `QuantizedKVCache` on `head_dim = 256` models (such as Qwen3.5 and Qwen3.8) to `quantizedScaledDotProductAttention`, because MLX has no fused attention for that head size on M1 to M4. On M5 and newer, [tensor-unit-attention-over-quantized-cache](tensor-unit-attention-over-quantized-cache.md) and [fused-attention-for-short-prompt-steps](fused-attention-for-short-prompt-steps.md) give steps of at least 64 rows to MLX's fused kernel, so only shorter steps take this route there.

Without tiles, `quantizedScaledDotProductAttention` computes one full `[B, nQHeads, L, kL]` score tensor and softmax tensor for the entire prompt step (`L = 512` on 8 GB Macs, `L = 2048` on 32 GB Macs). At 36k tokens on `Qwen3.5-4B` on the MacBook Air (M1, 8 GB), that scratch matrix takes over 1.2 GB and removes nearly all of the context window that `kv_bits = 8` gains. On `Qwen3.8-27B` (`L = 2048`, 24 query heads), it would exceed 12 GB at 65k tokens.

## The change

When `L > 64` and `kL >= 2048`, `quantizedScaledDotProductAttention` in `Libraries/MLXLMCommon/KVCache.swift` splits the query sequence into 64-row tiles, slices `.causal` or `.array`/`.arrays` masks per tile, evaluates each tile output so MLX immediately recycles the tile's score and softmax buffers, and concatenates the tile outputs along axis 2. Short decode and verify calls (`L <= 64`) keep the original single-pass path unchanged.

## Checks

Verified with `make vendor`, `make test-vendor`, `PromptCacheCorrectnessTests.quantizedKVCacheDriftAndDiskReuse` (teacher-forcing parity against untiled/16-bit), and `oiu calibrate --dry-run` with `kv_bits = 8` on `Qwen3.5-4B-OptiQ-4bit`.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
