# A faster Gated DeltaNet kernel exists upstream

| | |
| --- | --- |
| Expected impact | Low, about 1 to 2% of prefill |
| Confidence | High that the path is used, medium on the size |
| Size of the change | Medium |
| Affects | Prompt steps of Qwen4, Qwen3.5 and Qwen3.8 on M5 and newer |

## Problem

Gated DeltaNet is the recurrent layer of these models. For prompt steps, MLX 0.32.5 uses a kernel that needs more registers than the GPU has, so it moves values to memory and back. It also does more matrix work than needed. MLX 0.33.0 has a faster version.

## Where

- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/gated_delta_update.cpp:18-27`: the choice of the kernel.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/GatedDelta.swift`: `fastGatedDelta` calls it.
- Upstream: [pull request 5074](https://github.com/ml-explore/mlx/pull/5074).

## Expected impact

Upstream measured 2.09 instead of 2.96 ms for 2,048 tokens on a MacBook Air (M5). Calculated from that number:

| Model | Layers | Saving per 2,048 tokens | Share of the prompt time |
| --- | --- | --- | --- |
| Qwen4 | 30 | about 26 ms | about 2% |
| Qwen3.5-4B | 24 | about 21 ms | about 2% |
| Qwen3.8-27B | 48 | about 60 ms | under 1% |

An M6 can gain less.

## Possible solutions

1. **Take it with MLX 0.33.0** (see [the report on overhead per operation](mlx-overhead-per-operation.md)).
2. **Backport the kernel.** A patch must then also update the generated copies in `vendor/mlx-swift/Source/Cmlx/mlx-generated/`, as `patches/mlx-swift/int8-dense-products` does for the INT8 kernels.

**Risk.** Real. The new kernel computes the inverse of a matrix in another way, so the rounding can differ. All checks in [correctness](../technical/correctness.md) apply.

## How to measure

The prompts of 21,004 and 31,580 tokens, and the kernel alone at 2,048 tokens.

## Related work

`common/gated-delta-net-prompt-kernels` speeds up the steps around this kernel, so the gains add up. INT8 prefill concerns the projections of this layer, not the recurrence.
