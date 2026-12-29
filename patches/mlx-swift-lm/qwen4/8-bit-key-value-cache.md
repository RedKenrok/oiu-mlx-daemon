# Qwen4 attention on an 8-bit KV cache

## Why

- Qwen4 keeps 20,480 bytes of 16-bit attention keys and values per token, next to 2,720 bytes of indexer keys. In 8 bits the keys and values take 10,880 bytes, so a longer conversation fits in the same memory.
- The sparse attention kernels read the 16-bit cache buffers by index. MLX's own attention on an 8-bit cache reads every token of the conversation, and not only the blocks that the indexer picked.
- Converting the whole layer back to 16 bits before each step would write and read all keys and values again. A long prompt step is limited by exactly that memory traffic.

## The change

- `Qwen4ExpKeyValueCache.swift` (new): `Qwen4ExpKeyValueCache` wraps the key and value cache of an attention layer, either `KVCacheSimple` or an 8-bit affine `QuantizedKVCache`. `append` returns the whole buffers with the scales and biases. `appendDense` returns 16-bit keys and values, for the two kernels that cannot read 8-bit rows: the portable one and `Qwen4ExpSparseAttention`.
- The tensor-unit kernel (`qwen4/prompt-attention-nax`), the `simdgroup_matrix` kernel (`qwen4/prompt-attention-simdgroup`) and the decode kernel of mlx-swift-lm (`qwen4_exp_qsa_decode_partials`) are each compiled in two versions from one source. A short block of Metal macros in front of the source decides how a row is read. The 8-bit version reads one byte per dimension, multiplies it by the scale of its group in float32 and adds the bias. The tensor units take bfloat16, so that kernel then rounds once.
- The indexer keys adopt `FullPrecisionKVCache` (`common/eight-bit-list-caches`), so `quantizeListedKeyValueCaches` gives each empty Qwen4 attention layer an 8-bit cache for its keys and values. The indexer keys stay 16-bit, because rounding them could change which blocks attention reads. The MTP head makes its own cache, which also stays 16-bit.

## Checks

- `Qwen4ExpKeyValueCacheTests.promptKernelsReadEightBitRows` and `decodeKernelReadsEightBitRows`: each kernel gives the same attention for 8-bit rows as its 16-bit version gives for the same rows converted first. They cover groups of 64 and 32, and a cache that has grown past its first buffer.
- `Qwen4ExpKeyValueCacheTests.modelRunsWithEightBitCache`: a small model with Qwen4's head sizes predicts nearly the same with both caches, with the kernels on and off, over prompt chunks, single tokens and a step of two tokens.
- `PromptCacheCorrectnessTests.quantizedKVCacheDriftAndDiskReuse` in oiu: drift, and a round trip through the SSD cache, on a generated Qwen4 checkpoint.
- On Qwen4-35B-A3B, long prompts are read 5 to 13% faster on M5 and newer, and no top token with a clear lead changes ([8-bit cache](../../../docs/reference/configuration.md#8-bit-kv-cache-kv_bits--8)). The speed on M1 to M4 is not measured.

## Licence

This patch also changes the oMLX-based kernel of `qwen4/prompt-attention-nax`, so the patch and this note use the [Apache License, Version 2.0](../../LICENSE-APACHE). That kernel derives from oMLX (https://github.com/jundot/omlx), `omlx/patches/mlx_vlm_qwen4_exp_compat/qsa_nax.py`, Copyright 2025 oMLX contributors.
