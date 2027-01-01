# Read an 8-bit cache on the tensor units while writing

## Why

Muse Glimmer writes much slower with an 8-bit cache as the conversation grows. Its heads have 128 values, and `common/decode-attention-over-quantized-cache` only covers 256. So each step went through separate quantized products, which write a score for every cached token. Steps of more than 8 tokens, which drafts and copies make, did the same on every model.

## The change

`QuantizedCacheSplitAttention.swift` adds a kernel after the design of MLX's `steel_attention_split`. The heads that share a key head, times the tokens of the step, are the rows of one matrix, which the tensor units multiply with 32 cached tokens at a time. The cache is split into parts that run at the same time, and the join kernel of `common/decode-attention-over-quantized-cache` puts them together. The rows stay 8-bit in memory, and only the values that a lane multiplies next become 16-bit.

It covers head sizes of 128 and 256, steps of 1 to 63 tokens, no mask, a causal mask, and a Boolean mask with one value for each pair of a new and a cached token. Other masks and batches of more than one keep the old route. It needs tensor units (M5 and newer). The number of parts follows MLX: about 320 threadgroups, or 160 on a base chip. Only a base chip has been timed. Without them, the kernel for a head size of 256 and up to 8 tokens stays in use. From 64 tokens on, MLX's prompt kernel over a cache turned into 16 bits is faster, so prompts keep that route.

The join kernel now takes its sizes from the shapes. As numbers in the source, they would compile a new kernel each time the number of parts changes.

`hasQuantizedCacheDecodeKernel` says whether a shape has a fast kernel. oiu logs a line at the load of a model that has none.

## Results

Time of the attention alone, for 13 layers in the shape of Muse Glimmer, in milliseconds on the Mac mini (M6, 32 GB), with `oiu-compare cache-attention`:

| Tokens in the cache | Tokens per step | Before | After | 16-bit cache |
|---|---|---|---|---|
| 30,000 | 1 | 11.2 | 2.9 | 5.3 |
| 30,000 | 16 | 53.9 | 15.3 | 32.9 |
| 120,000 | 1 | 83.1 | 7.1 | 20.0 |
| 120,000 | 8 | 325.3 | 30.5 | 27.5 |
| 120,000 | 16 | 276.6 | 57.5 | 115.1 |

In the shape of Qwen3.5-9B with 8 layers and 120,000 tokens, a step of one token takes 22.5 instead of 27.4 ms, and one of 8 tokens 27.1 instead of 263.4 ms.

**Slower alternatives.** The kernel that takes each query on its own, extended to a head size of 128, needs 462 ms for a step of 8 tokens over 120,000. Turning the cache of each layer into 16 bits needs 66 ms, and up to 2 GB of memory at 260,000 tokens.

## Checks

`KVCacheTests` compares the output with the quantized products in float32, for 1 to 63 tokens, both head sizes, 1 to 32 queries per key head, three cache lengths, bfloat16 and float16, a cache whose last tokens were replaced, and causal, sparse and empty masks. The hidden tokens have large values, so a mask error shows. One test lists the supported models that take this route, so a new model must be added there.

## Licence

This patch and this note use the [Apache License, Version 2.0](../../LICENSE-APACHE). The layout of the lanes, the order of the loads and the running softmax adapt the Metal source of `qsa_nax.py` from [oMLX](https://github.com/jundot/omlx), Copyright 2025 oMLX contributors, which `qwen4/prompt-attention-nax` also uses. The new Swift file carries the copyright and licence notice, and states that it is a modified version. The split of the cache into parts follows MLX.
