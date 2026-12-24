# The vision encoder pads each block, and MLX pads again

| | |
| --- | --- |
| Expected impact | Low to medium for requests with new images |
| Confidence | High on the code, low on the gain |
| Size of the change | Small |
| Affects | Images on Qwen4 and Qwen3.8 |

## Problem

The vision encoder has a head size of 72. The Swift code pads the queries, keys and values to 80, because MLX had no fused kernel for 72. The MLX that oiu uses now has one.

On M5 and newer, MLX itself pads 72 or 80 to 96 for images of at least 512 patches. The first padding is then a useless copy. On M1 to M4, attention runs at 80 instead of 72, which is 11% wider.

Each block also computes the same cosine and sine tables twice, once for the queries and once for the keys.

## Where

- `vendor/mlx-swift-lm/Libraries/MLXVLM/Models/Qwen3VL.swift:598-625`: `let fusedDims = [64, 80, 128]`.
- `vendor/mlx-swift-lm/Libraries/MLXVLM/Models/Qwen3VL.swift:576-592`: `applyRotary` computes the tables.
- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/scaled_dot_product_attention.cpp`: supports 72, and pads 72 and 80 to 96.

## Expected impact

Not known. The docs have no time for the vision encoder.

## Possible solutions

1. **Add 72 to `fusedDims`.**
2. **Compute the tables once per image** and pass them to the blocks. This also helps Qwen3.5-4B, which has a head size of 64.

**Risk.** Low. Solution 2 should be exact. Solution 1 can change the rounding on M1 to M4.

## How to measure

Time the encoder alone for one small and one large image, and compare the image embeddings.

## Plans

No plan covers this.
