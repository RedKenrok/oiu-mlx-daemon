# INT8 path for dense quantized products

Applies to MLX itself (the submodule of mlx-swift). [The patch in `mlx-swift/`](../mlx-swift/int8-dense-products.md) adds the same kernels to the copy that mlx-swift compiles.

## Why

On M5 and newer GPUs, a long prompt step spends most of its time in products of activations and quantized weights. The tensor units multiply 8-bit integers faster than 16-bit floats.

## The change

This is upstream MLX's own code, taken from [#4802](https://github.com/ml-explore/mlx/pull/4802) with the fixes of [#5115](https://github.com/ml-explore/mlx/pull/5115). The MLX that oiu pins (`cfc675e9`) does not have it yet.

- A first kernel rounds each group of the activations to signed 8-bit integers, with one scale per group. A second kernel multiplies them with the integer weights on the tensor units.
- It runs for affine weights of 4, 6 or 8 bits in groups of 64 or more, with bfloat16 activations, at least 32 rows, and an output that is large enough for the number of GPU cores. All other products take the same path as before.
- It is off by default. The run-time setting `MLX_ENABLE_INT8_QMM` turns it on. oiu sets it for each model it loads, through `oiu_set_mlx_int8_products` in `Sources/CMLXConfiguration`, because mlx-c has no function for MLX's settings.

## How it was checked

`Int8ProductTests.denseInt8ProductsFollowTheSwitch` checks that the switch works, that a product of 512 rows stays within 2% of the 16-bit product, and that a product of 16 rows does not change. Prompts of real checkpoints take about 19 to 22% less time on Qwen3.5 and Qwen3.8, and 20 to 25% less on Muse Glimmer. [INT8 prefill](../../docs/reference/configuration.md#int8-prefill-int8_prefill--true) says how much the answers change.

## Upstream note

Remove this patch and its partner once mlx-swift moves to an MLX that has these changes.

## Licence

This patch and this note use the [MIT License](../LICENSE-MIT). The code is from [MLX](https://github.com/ml-explore/mlx), Copyright Apple Inc., under the same licence.
