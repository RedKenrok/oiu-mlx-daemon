# Keep sorted experts inside their matrix

Applies to MLX itself (the submodule of mlx-swift). [The patch in `mlx-swift/`](../mlx-swift/bound-expert-matrix-columns.md) makes the same change in the copy that mlx-swift compiles.

## Why

On M5 and newer GPUs, MLX multiplies long prompt steps with quantised experts in blocks of 64 columns. When the width of an expert is not a multiple of 64, the last block also read the scales and weights after the end of the row. For the last row of the last expert, those lie outside the matrix. The kernel multiplies them by zero, but zero times NaN is NaN. So a correct model could return NaN, depending on what else was in memory.

## The change

The kernels write zeros for the columns past the end, and do not read them. This is upstream MLX's own code, from [#4993](https://github.com/ml-explore/mlx/pull/4993), for affine and floating-point weights (such as MXFP4). The MLX that oiu pins (`cfc675e9`) does not have it yet.

The experts of the released Qwen4 checkpoint have widths that are a multiple of 64, so its answers do not change.

## How it was checked

`FeatureSettingsTests.sortedExpertsReadNoScalePastTheEnd` puts NaN after the scales of experts with a width of 96. Without the patch, the product holds NaN. `Qwen4MoETests.testNextTokenLogitsKeepTheLastRowAndTheCache`, with experts of width 32, failed in 4 of 40 runs without the patch, and in none of 40 with it.

## Upstream note

Remove this patch and its partner once mlx-swift moves to an MLX that has this change.

## Licence

This patch and this note use the [MIT License](../LICENSE-MIT). The code is from [MLX](https://github.com/ml-explore/mlx), Copyright Apple Inc., under the same licence.
