# More INT8 prefill for Qwen4

`int8_prefill` (`speed/0020`, based on oMLX) rounds only the routed expert activations of Qwen4 to 8-bit integers. It reads long prompts 3 to 6% faster, against 10 to 15% for oMLX's INT8 prefill ([performance](../technical/performance.md#int8-prefill-ported-from-omlx)). This plan rounds more of the prompt step, to find out how much faster prompts get. The user then decides whether the setting becomes the default on M5 and newer GPUs.

A patch may be heavily based on oMLX when that makes oiu faster. Such a patch uses the Apache License 2.0 and says so in the Licence section of its note ([patches](../../patches/README.md)).

## Why INT8 prefill is expected to perform better

On Apple M5 and newer GPUs (Metal 4 tensor units), long prompt steps (`rows = 1,024` to `2,048`) are compute-bound in matrix multiplications rather than memory-bandwidth bound on weights. Three hardware effects make 8-bit integer activation products faster than 16-bit bfloat16 products in this regime:

- **Higher tensor-unit math throughput.** Integer `int8 × int8 -> int32` matrix multiply-accumulate runs at roughly double the operations per cycle of `bf16 × bf16 -> fp32` on Metal 4 tensor units. Dequantizing 4-bit or 8-bit weights into `int8` integers instead of `bf16` also skips floating-point scale/bias math inside the inner `K` loop, moving dequantization scales to a single per-row and per-group epilogue multiply after accumulation.
- **Half the activation memory traffic and threadgroup storage.** Each quantized activation takes 1 byte instead of 2 bytes (plus one float32 scale per row, less than 0.2% overhead at `hidden = 2,048`). Staging 1-byte activations through threadgroup memory cuts tile storage and load traffic in half, which lets more threadgroups stay resident per GPU core and hides memory latency better.
- **Why routed experts alone gave only 3 to 6%.** `speed/0011` already runs Qwen4's routed experts on fast 16-bit tensor-unit kernels, and routed experts split 2,048 tokens across 256 experts into smaller per-expert groups (~64 rows per expert). By contrast, dense projections (attention `q/k/v/o`, Gated DeltaNet `qkv/z/out`, and the shared expert `gate/up/down`) multiply all 2,048 rows as tall dense matrices, which stay much more compute-bound and spend a large share of each layer's remaining time.

## MLX's own INT8 products

MLX has an INT8 path for dense products (`MLX_ENABLE_INT8_QMM=1`, off by default): [#4802](https://github.com/ml-explore/mlx/pull/4802), with fixes in [#5115](https://github.com/ml-explore/mlx/pull/5115). It takes 4-, 6- and 8-bit affine weights in groups of 64 or more, for prompt steps of at least 32 rows. The MLX that oiu pins (`cfc675e9`) does not have it yet, but the changes apply to it without conflicts. So no new kernels are needed for the dense projections. In `Qwen4-35B-A3B-oQ4e` they all have 8-bit weights.

## What to report

- The prefill time with and without INT8 for a prompt of about 21,000 tokens and one of about 31,600 tokens (`comparisons/source-prompt.sh` with 68,000 and 108,000 characters, timed with `comparisons/stream-time.sh`) on the Mac mini (M6, 32 GB).
- The drift in teacher forcing over 4,000 prompt and 128 answer tokens, next to the limits of [correctness](../technical/correctness.md), and the changed top tokens.
- The score of uio's evaluation suite (`tools/eval` in `../uio-coding-agent`) with the setting on and off.

## Steps

1. **Measure where the gain is.** `oiu-compare products` times every dense product of a layer, with and without the INT8 path, for prompt steps of 128 to 2,048 rows. Then time prompts of about 21,000 and 31,600 tokens in four builds: 16-bit, 8-bit experts, 8-bit dense products, and both. Also time oMLX with `a8_prefill_enabled` on and off on the same prompts.
2. **Check the drift.** Teacher forcing over 4,000 prompt and 128 answer tokens for each of the four builds. The path also rounds the input of the indexer, which picks the blocks that attention reads, so look at that projection first when the drift is too large.
3. **Choose the projections.** The setting of MLX is one switch for the whole process. When only some products gain (large outputs, groups of 64), or some cause too much drift, give the choice to the caller instead.
4. **Package it.** Take the MLX changes as a patch in `patches/mlx/`. mlx-swift keeps a generated copy of the kernel text (`mlx-generated/quantized_nax.cpp`), so either the patch scripts learn to patch that tree too, or oiu waits until mlx-swift moves to an MLX with this path. Let `int8_prefill` turn it on.
5. **Fused dense `gate + up + SiLU` prefill kernel for Qwen3.8-27B.** `speed/0016` fuses `gate_proj + up_proj` into one product followed by a separate `split` and `swiGLU`. That writes and reads a `[512, 34,816]` tensor again (about 35 MB per layer). A fused kernel computes `silu(gate) * up` in registers before it writes `[512, 17,408]`. Start only when step 1 shows that the INT8 path alone is not enough for this model.
6. **Decide the default.** Run uio's evaluation suite. Give the user the results above. The user decides whether `int8_prefill` is on by default on GPUs with tensor units.
