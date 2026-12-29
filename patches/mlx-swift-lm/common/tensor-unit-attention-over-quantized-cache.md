# Read prompts over an 8-bit cache on the tensor units

## Why

Qwen3.5 and Qwen3.8 have an attention head size of 256. For that size, `quantizedCacheAttention` always took the route with quantized products: blocks of 64 rows, with a wait for the GPU after each block. On M5 and newer GPUs, MLX has a fused attention kernel for this size that runs on the tensor units, but it only reads 16-bit keys and values.

## The change

`usesDequantizedTensorUnitAttention` in `AttentionUtils.swift` follows the rule by which MLX picks that kernel: tensor units, 16-bit queries, a mask, and at least 512 rows (1,024 with fewer than 8 heads). For such a step, the cached keys and values of one layer become 16-bit for the time of the step, and MLX's kernel reads them. Shorter steps and older GPUs keep the blocks of [tiled-quantized-prefill-attention](tiled-quantized-prefill-attention.md).

## Results

Mac mini (M6, 32 GB), prompts of source code, `kv_bits = 8`:

| Model | Prompt tokens | Before | After | 16-bit cache |
|---|---|---|---|---|
| Qwen3.5-9B | 46,265 | 74.3 s | 59.3 s | 59.3 s |
| Qwen3.5-9B | 57,756 | 94.3 s | 77.4 s | 77.4 s |
| Qwen3.8-27B | 36,704 | 152.8 s | 143.6 s | 137.5 s |

The peak footprint stays the same. Qwen3.8-27B reads prompts in steps of 512 tokens, and converts its cache once per step, so a small gap remains.

## Checks

`KVCacheTests` checks the limits of the rule, and compares the output with the route through quantized products.

Teacher forcing on Qwen3.5-9B (4,000 and 24,000 tokens) and Qwen3.8-27B (4,000 tokens) stays within the limits of [correctness](../../../docs/technical/correctness.md), against the old route with the same prompt steps of 512 tokens and against a 16-bit cache.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
