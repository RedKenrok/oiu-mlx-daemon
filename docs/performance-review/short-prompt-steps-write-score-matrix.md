# Short prompt steps write the full score matrix on Qwen3.5 and Qwen3.8

| | |
| --- | --- |
| Expected impact | Medium for memory, low for speed |
| Confidence | High on the path, medium on the effect |
| Size of the change | Small to medium |
| Affects | Qwen3.5 and Qwen3.8 with the 16-bit cache |

## Problem

For a head size of 256, MLX picks its unfused attention for many shapes. This path writes the score of every query against every cached token to memory, and the size grows with the context.

- On M5 and newer, this happens for steps of 9 to 511 tokens. A short agent turn or a small last chunk is such a step.
- On M1 to M4, it happens for nearly every step. MLX fuses only when the step covers the whole prompt and has at least 2,048 rows.

## Where

- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/scaled_dot_product_attention.cpp:1736-1769`: the choice between the two paths.
- `vendor/mlx-swift-lm/Libraries/MLXVLM/Models/Qwen35.swift:594-640`: `attend`.
- `vendor/mlx-swift/Source/MLX/MLXFast.swift:166`: `forceFused` is `false` by default.

## Expected impact

Calculated for the scores alone:

- Qwen3.8 on the Mac mini (M6, 32 GB), 511 new tokens on 59,392 cached: about 1.46 GB.
- Qwen3.5-4B on the MacBook Air (M1, 8 GB), 512 tokens on 26,624 cached: about 436 MB.

Lower peak memory allows a longer context window. It is not known whether the step reserve in `EngineMemory.swift:237` covers a short step at full context.

## Possible solutions

1. **Pass `forceFused: true` above a size limit.** This is a small change. The rules of MLX suggest that the fused kernel is slower for these shapes, so it trades speed for memory.
2. **Split the queries into tiles above a size limit**, as `common/tiled-quantized-prefill-attention` does for the 8-bit cache, but without a wait after each small tile.

**Risk.** The rounding changes, so the checks in [correctness](../technical/correctness.md) apply.

## How to measure

Peak memory and time of a 300-token turn on 50,000 cached tokens with Qwen3.8. Then `oiu calibrate --dry-run` for the 4B model on the MacBook Air (M1, 8 GB).

## Related work

`common/tiled-quantized-prefill-attention` solves the same problem for the 8-bit cache only. One of the review agents judged that the fused paths cover all shapes that oiu uses. The rules in the MLX source do not support that for steps of 9 to 511 tokens.
