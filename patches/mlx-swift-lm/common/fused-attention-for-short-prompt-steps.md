# Fused attention for short prompt steps

## Why

Qwen3.5 and Qwen3.8 have an attention head size of 256. For that size, MLX picks its fused attention kernel only from 512 rows on. For a shorter prompt step, such as a follow-up message, it writes the score of every new token against every cached token to memory. That is slower, and the memory grows with the conversation.

## The change

`usesTensorUnitAttention` in `AttentionUtils.swift` (named `usesDequantizedTensorUnitAttention` before this patch) now starts at 64 rows, for queries with at least 8 heads. For those steps, `attentionWithCacheUpdate` asks MLX for its fused kernel with `forceFused`. This holds for a 16-bit cache, and for an 8-bit cache after [tensor-unit-attention-over-quantized-cache](tensor-unit-attention-over-quantized-cache.md) has made one layer 16-bit.

Steps below 64 rows and GPUs without tensor units keep their route.

## Results

The kernel alone, on the Mac mini (M6, 32 GB), with 24 query heads, 4 key heads and 50,000 cached tokens:

| Rows | MLX's choice | Fused | Extra memory of MLX's choice |
|---|---|---|---|
| 64 | 11.2 ms | 6.4 ms | none measured |
| 256 | 44.6 ms | 28.3 ms | 423 MB |
| 511 | 95.6 ms | 58.7 ms | 1,047 MB |

The fused kernel needs none of that extra memory. With 16 or 32 rows it is up to 34% slower at 50,000 cached tokens, or level, so the limit is 64. With 16 query heads, 64 rows are 15% faster.

Reading a follow-up message, each number the mean of two turns, on 50,000 cached tokens (Qwen3.5-9B) and 34,000 to 36,000 (Qwen3.8-27B):

| Model | `kv_bits` | About 165 new tokens | About 390 | About 460 |
|---|---|---|---|---|
| Qwen3.5-9B | 16 | 0.59 → 0.60 s | 0.96 → 0.86 s | 1.15 → 1.04 s |
| Qwen3.5-9B | 8 | 0.66 → 0.55 s | 1.16 → 0.90 s | 1.41 → 1.07 s |
| Qwen3.8-27B | 16 | 1.45 → 1.34 s | 2.59 → 2.41 s | 3.04 → 2.88 s |
| Qwen3.8-27B | 8 | 1.66 → 1.41 s | 3.05 → 2.48 s | 3.55 → 2.94 s |

## Checks

`KVCacheTests` checks the limits of the rule, and compares steps of 64 and 300 rows with attention in 32 bits, for both caches and both kinds of causal mask.

Teacher forcing with prompt steps of 300 tokens, on Qwen3.5-9B (4,000 and 24,000 tokens) and Qwen3.8-27B (4,000 tokens), changes no top token. Two values are just above their limit in [correctness](../../../docs/technical/correctness.md): the largest difference of any top token on Qwen3.5-9B with a 16-bit cache (0.5004, limit 0.5000), and that of an answer token on Qwen3.8-27B with an 8-bit cache (0.163, limit 0.159).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
