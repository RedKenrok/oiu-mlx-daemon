# Decode over an 8-bit cache in one kernel

## Why

With an 8-bit cache, a decode step multiplied the query with all cached keys, wrote the scores, ran a softmax, and multiplied the result with all cached values, as separate steps. With a 16-bit cache, MLX does all of this in one kernel, so decoding over the 8-bit cache fell behind as the context grew.

## The change

`QuantizedCacheDecodeAttention.swift` adds a kernel after the design of MLX's `sdpa_vector_2pass`. It reads the 8-bit rows directly, and keeps a running softmax in 32 or 64 blocks of tokens. A second kernel joins the blocks.

`quantizedCacheAttention` uses it for steps of 1 to 8 tokens, also with drafts, when the cache is 8-bit affine in groups of 64, the head size is 256 (Qwen3.5 and Qwen3.8), the batch size is 1, and the cache holds at least 1,024 tokens. Other shapes keep the old route.

## Results

Mac mini (M6, 32 GB), tokens per second over 64 tokens, `kv_bits = 8`:

| Model | Tokens in the cache | Before | After | 16-bit cache |
|---|---|---|---|---|
| Qwen3.5-9B | 13,836 | 22.4 | 23.2 | 23.4 |
| Qwen3.5-9B | 49,036 | 16.1 | 19.4 | 19.2 |
| Qwen3.5-9B, with the MTP head | 49,036 | 23.9 | 25.1 | 25.0 |
| Qwen3.8-27B | 14,569 | 7.2 | 7.5 | 7.6 |

The kernel does not need tensor units. On M5 and newer, `common/tensor-unit-decode-attention-over-quantized-cache` replaces it with a faster one, so this kernel now serves M1 to M4. It has not been timed there.

## Checks

`KVCacheTests` compares the output with the route through quantized products in float32, for 1 to 8 tokens, 1 to 6 queries per key head, two cache lengths, and causal, sparse and empty masks. The hidden tokens have large values, so a mask error shows.

Teacher forcing with `kv_bits = 8` on Qwen3.5-9B (4,000 and 24,000 tokens) and Qwen3.8-27B (4,000 tokens), with answer steps of 1, 2 and 8 tokens, changes no top token, and all answer tokens stay within the limits of [correctness](../../../docs/technical/correctness.md). At 24,000 tokens, one alternative with a probability of about 0.001% differs more than the limit. The routes without this kernel differ from each other by a similar amount there.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
