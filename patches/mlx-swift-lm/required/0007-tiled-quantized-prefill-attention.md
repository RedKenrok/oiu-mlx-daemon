# Tiled query blocks for quantized prefill attention

Applies after `required/0006`. Bounds temporary attention score memory during long quantized KV cache prefill on `head_dim = 256` (and `192` / `512` / MLA) checkpoints.

## Why

`AttentionUtils.swift` routes `QuantizedKVCache` prefill on `head_dim = 256` models (such as Qwen3.5 and Qwen3.8) to `quantizedScaledDotProductAttention` instead of fused Flash Attention. Previously, `quantizedScaledDotProductAttention` computed one full `[B, nQHeads, L, kL]` score tensor and softmax tensor across the entire prefill chunk (`L = 512` on 8 GB Macs, `L = 2048` on 32 GB Macs). At 36k tokens on `Qwen3.5-4B` on the MacBook Air (M1, 8 GB), that scratch matrix consumed over 1.2 GB and erased nearly all of `kv_bits = 8`'s context-window gain; on `Qwen3.8-27B` (`chunk = 2048`, 24 query heads), it would exceed 12 GB at 65k tokens.

## The change

When `L > 64` and `kL >= 2048`, `quantizedScaledDotProductAttention` in `Libraries/MLXLMCommon/KVCache.swift` splits the query sequence into 64-row tiles, slices `.causal` or `.array`/`.arrays` masks per tile, evaluates each tile output so MLX immediately recycles the tile's score and softmax buffers, and concatenates the tile outputs along axis 2. Short decode and verify calls (`L <= 64`) keep the original single-pass path unchanged.

## Checks

Verified with `make vendor`, `make test-vendor`, `PromptCacheCorrectnessTests.quantizedKVCacheDriftAndDiskReuse` (teacher-forcing parity against untiled/16-bit), and `oiu calibrate --dry-run` with `kv_bits = 8` on `Qwen3.5-4B-OptiQ-4bit`.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
