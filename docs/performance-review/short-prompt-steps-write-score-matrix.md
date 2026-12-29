# Prompt steps write the full score matrix on Qwen3.5 and Qwen3.8 on M1 to M4

| | |
| --- | --- |
| Expected impact | Medium for memory, low for speed |
| Confidence | High on the path, medium on the effect |
| Size of the change | Small to medium |
| Affects | Qwen3.5 and Qwen3.8 with the 16-bit cache, on M1 to M4 |

## Problem

For a head size of 256, MLX picks its unfused attention for many shapes. This path writes the score of every query against every cached token to memory, and the size grows with the context.

On M1 to M4, this happens for nearly every step. MLX fuses only when the step covers the whole prompt and has at least 2,048 rows.

On M5 and newer, `common/fused-attention-for-short-prompt-steps` uses the fused kernel from 64 rows on. The shorter steps that are left write little.

## Where

- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/scaled_dot_product_attention.cpp:1736-1769`: the choice between the two paths.
- `vendor/mlx-swift-lm/Libraries/MLXVLM/Models/Qwen35.swift:594-640`: `attend`.
- `vendor/mlx-swift/Source/MLX/MLXFast.swift:166`: `forceFused` is `false` by default.

## Expected impact

Calculated for the scores alone: about 436 MB for 512 tokens of Qwen3.5-4B on 26,624 cached tokens, on the MacBook Air (M1, 8 GB).

Lower peak memory allows a longer context window. It is not known whether the step reserve in `EngineMemory.swift:237` covers a short step at full context.

## Possible solutions

1. **Pass `forceFused: true` above a size limit.** This is a small change. On an M6 the fused kernel is also faster from 64 rows on, but M1 to M4 use another kernel, so measure it there.
2. **Split the queries into tiles above a size limit**, as `common/tiled-quantized-prefill-attention` does for the 8-bit cache, but without a wait after each small tile.

**Risk.** The rounding changes, so the checks in [correctness](../technical/correctness.md) apply.

## How to measure

Peak memory and time of a 300-token turn on 20,000 cached tokens with Qwen3.5-4B, and `oiu calibrate --dry-run` for the 4B model on the MacBook Air (M1, 8 GB).

## Related work

`common/tiled-quantized-prefill-attention` solves the same problem for the 8-bit cache only.