# Inkling 2 writes a large position table for every layer of a prompt chunk

| | |
| --- | --- |
| Expected impact | Low to medium, at most about 5% of prefill |
| Confidence | High that the table is written, medium on the gain |
| Size of the change | Medium |
| Affects | Prompts on Inkling 2 |

## Problem

Inkling 2 adds a bias to each attention score that depends on the distance between two tokens. For prompts, the model writes 1,024 bias values per query and head to memory. The attention kernel then reads them back. The decode kernel computes the same values inside the kernel and writes nothing.

## Where

- `vendor/mlx-swift-lm/Libraries/MLXVLM/Models/Inkling2.swift:896`: `let positionBias = relativeLogits(relative)`.
- `vendor/mlx-swift-lm/Libraries/MLXVLM/Models/Inkling2Kernels.swift:343`: `inkling2RelativeAttention` reads the table.
- `vendor/mlx-swift-lm/Libraries/MLXVLM/Models/Inkling2Kernels.swift`, `relativeDecodeSource`: the decode version.

## Expected impact

A chunk of 2,048 tokens writes about 100 MB per layer visit, or about 4.8 GB over 48 visits (calculated). At an assumed 100 GB/s, this is at most about 5% of the 2.1 s that a chunk takes.

## Possible solutions

1. **Compute the bias inside the attention kernel**, once per row, as decode does. A block of several rows may not fit in the fast memory of the GPU, so it may need smaller pieces.
2. **Limit the table to distances that exist.** This helps only in contexts shorter than 1,024 tokens.

**Risk.** Medium. The rounding to 16-bit must stay the same as in the table.

## How to measure

The kernel alone at 2,048 rows, and then a prompt of 20,000 tokens.

## Related work

The feature request for Inkling 2 kernels covers decode of several tokens, not prompts.
