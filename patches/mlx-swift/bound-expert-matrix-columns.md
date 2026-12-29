# The bounds for sorted experts in mlx-swift's generated text

Applies to mlx-swift, next to [`mlx/bound-expert-matrix-columns`](../mlx/bound-expert-matrix-columns.md).

## Why

MLX compiles these kernels at run time, from the generated text in `Source/Cmlx/mlx-generated/` and not from the MLX submodule. Without this patch, the change in the submodule has no effect.

## The change

`quantized_nax.cpp` and `fp_quantized_nax.cpp` get the same lines that `mlx/bound-expert-matrix-columns` adds to the headers.

## How it was checked

`FeatureSettingsTests.sortedExpertsReadNoScalePastTheEnd` compiles and runs the affine kernel, and `sortedExpertsWithFloatingPointWeightsMatchThePlainProduct` the kernel for floating-point weights.

## Licence

This patch and this note use the [MIT License](../LICENSE-MIT). The code is from [MLX](https://github.com/ml-explore/mlx), Copyright Apple Inc., under the same licence.
