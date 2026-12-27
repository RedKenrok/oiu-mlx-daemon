# INT8 path for large products only

Applies to MLX itself (the submodule of mlx-swift), on top of [int8-dense-products](int8-dense-products.md).

## Why

The INT8 path first rounds the activations, which is an extra step. For a small weight, that step costs more than the faster product gains. MLX decides by the size of the output alone, so it also uses the path for small weights when the prompt step is long. In Qwen4, those products took back half to nearly all of the gain of the large ones.

## The change

`use_qmm_int_nax` also needs a weight of at least 4,194,304 values (inputs times outputs). All other products keep the 16-bit path.

## How it was checked

`oiu-compare products` timed every dense product of two layers of Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.5-9B and Qwen3.5-4B, with 512 and 2,048 rows ([performance](../../docs/technical/performance.md#int8-prefill-with-mlxs-dense-products)). Weights of up to 2.6 million values were at most 4% faster and up to 42% slower. Those of 4.2 to 5.2 million were 0 to 10% faster, and those of 8.4 million and more 13 to 52% faster. `FeatureSettingsTests.denseInt8ProductsFollowTheSwitch` checks that a small weight does not change. On Qwen4, long prompts are read 10 to 13% faster, and the output passes the drift check, which it did not without this limit.

## Upstream note

Remove this patch when MLX itself leaves out small weights.

## Licence

This patch and this note use the [MIT License](../LICENSE-MIT).
