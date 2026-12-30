# Large products in passes of rows

Applies to MLX itself (the submodule of mlx-swift), on top of [int8-dense-products](int8-dense-products.md).

## Why

A quantised product on tensor units runs in tiles of 64 output columns and a few rows. Every tile reads its rows of the input again, and the GPU does not run the tiles row by row. When the input is larger than the last cache of the GPU, those reads come from memory. So in MLX, one product of 2,048 rows takes up to 5.9 times as long as one of 512 rows, where equal speed would be 4 times.

## The change

`qmm_nax` and `qmm_int_nax` in `quantized.cpp` send a product in several passes, each over so many rows that their input fits in 6 MB. The kernels and the tiles stay the same, so the result is the same in every bit. The passes write different rows, so they need no barrier between them. Products with a batch dimension, small products, products that MLX splits along their input, and GPUs without tensor units work as in MLX.

## How it was checked

`Int8ProductTests.largeProductsInPassesEqualTheirRows` compares a product with the same product in separate blocks of rows, with and without INT8.

## Results

Milliseconds per 16-bit product on the Mac mini (M6, 32 GB):

| Product | Rows | MLX | With this patch |
|---|---|---|---|
| Muse Glimmer `down_proj` (19,968 to 6,656) | 512 | 11.3 | 7.0 |
| Muse Glimmer `down_proj` | 2,048 | 63.3 | 27.1 |
| Muse Glimmer `up_proj` (6,656 to 19,968) | 2,048 | 38.9 | 27.2 |
| Qwen3.8-27B `down_proj` | 512 | 6.8 | 5.2 |
| Qwen3.8-27B `down_proj` | 2,048 | 40.3 | 20.4 |
| Qwen3.5-9B `down_proj` | 2,048 | 20.9 | 11.8 |

With the patch, the length of a prompt step matters little for these models. Only long prompts of Muse Glimmer with `prefill_bits = 8` are still 8% slower with steps of 1,024 tokens or more than with 512.

## Upstream note

Remove this patch when MLX itself limits the rows of a pass, or when its kernels no longer read the input again for every tile.

## Licence

This patch and this note use the [MIT License](../LICENSE-MIT).
