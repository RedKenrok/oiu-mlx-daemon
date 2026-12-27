# The 8-bit cache waits for the GPU after every 64 rows on Qwen3.5 and Qwen3.8

| | |
| --- | --- |
| Expected impact | Medium with `kv_bits = 8` |
| Confidence | High on the code path, medium on the gain |
| Size of the change | Small to medium |
| Affects | Qwen3.5 and Qwen3.8 with `kv_bits = 8` and at least 2,048 cached tokens |

## Problem

Prompt attention over an 8-bit cache has a fast path. It converts the keys and values back to 16-bit and uses the fused attention kernel of MLX. A head size of 256 is left out, because MLX "routes 192 and 256 to its unfused path".

Qwen3.5 and Qwen3.8 have a head size of 256. Their queries are split into tiles of 64 rows, and the CPU waits for the GPU after each tile. A chunk of 2,048 tokens needs 32 waits per attention layer. On Qwen3.8, with 16 such layers, that is 512 waits.

The reason is out of date on M5 and newer. There, MLX uses a fused kernel for size 256 from 1,024 rows, or from 512 rows in 16-bit with at least 8 heads.

## Where

- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/AttentionUtils.swift:219-222`: the list of head sizes.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/KVCache.swift:3350, 3395`: the tiles and `eval(tileOut)`.
- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/scaled_dot_product_attention.cpp:1736-1747`: the fused path for size 256.

## Expected impact

The difference between the two caches is the upper limit of the gain (measured):

| Model | Tokens | 8-bit | 16-bit |
| --- | --- | --- | --- |
| Qwen3.5-9B | 44,090 | 67.9 s | 55.7 s |
| Qwen3.5-9B | 57,600 | 94.3 s | 78.6 s |
| Qwen3.8-27B | 34,553 | 161.5 s | 146.0 s |

How much of it comes from the waits is not known.

## Possible solutions

1. **Allow size 256 when MLX has a fused kernel for the shape.** This needs a temporary 16-bit copy of one layer, about 236 MB at 57,600 tokens (calculated).
2. **Keep the tiles, but do not wait after each one.** Use `asyncEval` or larger tiles. This also helps M1 to M4. More tiles in flight need more memory.

**Risk.** Solution 1 changes the rounding, so the checks in [correctness](../technical/correctness.md) apply. Solution 2 should keep the same arithmetic if the tile size stays the same.

## How to measure

The three prompts of the table with `kv_bits = 8`, with peak memory. Then the 8-bit drift test.

## Related work

The 8-bit kernels of Qwen4 (`qwen4/8-bit-key-value-cache`) do not help Qwen3.5 and Qwen3.8. `common/tiled-quantized-prefill-attention` added the tiles to limit memory, and that reason still holds on M1 to M4.
