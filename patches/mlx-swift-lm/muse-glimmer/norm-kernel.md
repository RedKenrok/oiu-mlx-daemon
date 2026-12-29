# One kernel for the norms of Muse Glimmer

## Why

Each of the 52 layers of Muse Glimmer has four norms. After the attention and after the MLP, the model normalises the output, adds it to the input, and normalises the sum for the next block. That takes several kernels, which pass the squares of all rows through memory in float32.

## The change

`MuseGlimmerNorms.swift` holds one kernel that does all three. The decoder layer uses it twice: between its attention and its MLP, and between its MLP and the attention of the next layer. The arithmetic stays the same, except for the order in which the squares of a row are added and the rounding of their mean. So a value can round differently. Other types than bfloat16 and float16, and the CPU, use the separate norms.

## Results

Milliseconds for one norm, addition and norm at a hidden size of 6,656, on the Mac mini (M6, 32 GB):

| Rows | Separate | One kernel |
|---|---|---|
| 1 | 0.041 | 0.022 |
| 16 | 0.068 | 0.023 |
| 512 | 1.07 | 0.18 |
| 2,048 | 4.41 | 0.73 |

On Muse-Glimmer-1.5-30B-oQ4e, prompts of 1,400 to 18,976 tokens take 2 to 7% less time, and 6 to 7% less with `int8_prefill`. [Performance](../../../docs/technical/performance.md#muse-glimmer-15-on-the-mac-mini-m6-32-gb) has the times.

## Checks

`MuseGlimmerNormTests` compares the kernel with the separate norms, for one to 512 rows, for batches and for arrays that are not contiguous. It also runs a tiny bfloat16 model with and without the kernel: the logits and the layer outputs differ less than bfloat16 differs from float32. `MUSE_NORM_BENCHMARK=1` times the kernel. Teacher forcing over 4,000 prompt and 128 answer tokens of two texts stays within the limits, with prompt steps of 512 and 2,048 tokens and with answer steps of 1 and 16. No top token with a clear lead changes.

## Licence

This patch and this note use the [Apache License, Version 2.0](../../LICENSE-APACHE). They adapt the Metal source of `norm_kernels.py` from [oMLX](https://github.com/jundot/omlx), Copyright 2025 oMLX contributors, changed for mlx-swift-lm. The new Swift file carries the same copyright and licence notice and states that it is a modified version.
