# Keep the keys and values of Mistral 5 in 8 bits

## Why

The keys and values of Mistral 5 Nano take most of the memory of a conversation. In 8 bits they take about half of that memory. The model can already write over such a cache, because steps of one or two tokens gather the picked rows. But a prompt step gave all earlier tokens to the attention, with a mask over those that were not picked. The kernel of `mistral/sparse-prompt-attention` reads only the picked tokens, but it expected 16 bits.

## The change

- **The cache.** `quantizeListedKeyValueCaches` now also changes the keys and values of Mistral 5. The index keys next to them stay 16-bit, because they decide which tokens the attention reads.
- **A prompt step.** The attention adds all tokens of the step to the cache first. Each part of the step then reads the cache up to its own last token.
- **The attention.** `makeAttentionKernel` builds the kernel of `mistral/sparse-prompt-attention` for both kinds of cache from one source. Only the two places that read a row differ: for 8 bits, a thread reads 8 values, and multiplies them with the scale of their group.

Without tensor units, a prompt step uses quantized products with a mask over the tokens that were not picked.

## Checks

`NemoSparsePromptAttentionTests` compares the kernel over an 8-bit cache with masked attention in float32 over the same rounded values. `NemoChonkTests` compares a prompt step of 600 tokens over an 8-bit cache with 600 steps of one token, and the older test of a small quantized cache covers the route without the kernel.

## Licence

This patch and this note use the [Apache License, Version 2.0](../../LICENSE-APACHE), because the kernel adapts the Metal source of `sparse_mqa_nax.py` from [oMLX](https://github.com/jundot/omlx), Copyright 2025 oMLX contributors.
