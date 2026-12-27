# The INT8 kernels in mlx-swift's generated text

Applies to mlx-swift, next to [`mlx/int8-dense-products`](../mlx/int8-dense-products.md).

## Why

MLX compiles these kernels at run time, from source text inside the program. mlx-swift does not take that text from the MLX submodule. It keeps a generated copy in `Source/Cmlx/mlx-generated/`. Without this patch, MLX asks for kernels that the text does not hold.

## The change

`quantized_nax.cpp` holds the text of MLX's `quantized_nax.h` between a fixed start and end. The patch adds the same lines to it that `mlx/int8-dense-products` adds to the header. The copy of the header in `mlx-generated/metal/` is not changed, because no shader that mlx-swift compiles includes it.

## How it was checked

Before the change, the text in the generated file was equal to the header at the pinned commits. The new text is the patched header. `FeatureSettingsTests.denseInt8ProductsFollowTheSwitch` compiles and runs the kernels.

## Licence

This patch and this note use the [MIT License](../LICENSE-MIT). The code is from [MLX](https://github.com/ml-explore/mlx), Copyright Apple Inc., under the same licence.
