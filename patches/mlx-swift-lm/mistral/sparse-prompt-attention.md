# Read only the picked tokens of a long prompt

## Why

Mistral 5 Nano has sparse attention: an indexer scores all earlier tokens, and each token reads only the 2,048 best of them. While it read a prompt, the model still gave all earlier tokens to MLX's attention, with a mask over those that were not picked. It also sorted all scores to find the picks. So the work per token grew with the length of the prompt.

## The change

`NemoSparsePromptAttention.swift` adds two kernels:

- **The picks.** Three histograms of the scores find the lowest score that gets in, and a last pass writes the tokens in their order. The picks are the same as before, also for equal scores.
- **The attention.** Each token is one group of threads on the tensor units (M5 and newer), which reads its 2,048 picks from the cache itself, 32 at a time. It needs no mask and no copy. Picks after the token itself stay hidden.

Without tensor units, the attention keeps the mask, and the kernel for the picks still replaces the sort. `mistral/8-bit-key-value-cache` adds the same attention for an 8-bit cache. Steps of one or two tokens do not change. Training keeps the mask as well, because the kernel has no gradient.

## Checks

`NemoSparsePromptAttentionTests` compares the picks with those of MLX's sort, for random and equal scores, zeros of both signs, hidden tokens, and widths from 33 to 20,000. It compares the attention with the masked attention in float32, for bfloat16 and float16, over a cache with spare room. Later tokens have large values, so an error in what a token may see shows.

The attention adds the same values in another order, so its rounding differs a little.

## Licence

This patch and this note use the [Apache License, Version 2.0](../../LICENSE-APACHE). The attention adapts the Metal source of `sparse_mqa_nax.py` from [oMLX](https://github.com/jundot/omlx), Copyright 2025 oMLX contributors. The new Swift file carries the copyright and licence notice, and states that it is a modified version.
