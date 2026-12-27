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

An experimental build with this path reads prompts of 21,000 to 34,000 tokens 5 to 6% faster, and 10 to 12% faster together with the 8-bit experts. On Qwen3.8-27B, the same path alone reads prompts of 4,000 to 21,000 tokens 26 to 34% faster. It speeds up the large products and slows down the small ones ([performance](../technical/performance.md#int8-prefill-ported-from-omlx)).

## What to report

- The prefill time of prompts of about 21,000 and 31,600 tokens (`comparisons/source-prompt.sh` with 68,000 and 108,000 characters, timed with `comparisons/stream-time.sh`) with INT8 for the chosen products only.
- The drift in teacher forcing over 4,000 prompt and 128 answer tokens, next to the limits of [correctness](../technical/correctness.md), and the changed top tokens.
- The score of uio's evaluation suite (`tools/eval` in `../uio-coding-agent`) with the setting on and off.

## Steps

1. **Time oMLX on the same day.** Run it with `a8_prefill_enabled` on and off on the same prompts.
2. **Choose the products.** MLX has one switch for the whole process, so give the choice to the caller instead. On Qwen4, use the path for `q_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z` and `out_proj`. Leave out `k_proj`, `v_proj`, the indexer, the shared expert and the hyper-connections, because they get slower. On Qwen3.8-27B, use it for all dense products of the prompt step, as in the timed build.
3. **Check the drift.** Qwen3.8-27B is not checked yet, and it gains the most, so start there. On Qwen4, check it again with the chosen products. The largest difference of any top token is above the limit, for the 8-bit experts too, but only at tokens with a probability below one in a million. With the chosen products the indexer reads its input in 16 bits, which may lower the drift.
4. **Package it.** Take the MLX changes as a patch in `patches/mlx/`. mlx-swift keeps a generated copy of the kernel text (`mlx-generated/quantized_nax.cpp`), so either the patch scripts learn to patch that tree too, or oiu waits until mlx-swift moves to an MLX with this path. Let `int8_prefill` turn it on.
5. **Fused dense `gate + up + SiLU` prefill kernel for Qwen3.8-27B.** `speed/0016` fuses `gate_proj + up_proj` into one product followed by a separate `split` and `swiGLU`. That writes and reads a `[512, 34,816]` tensor again (about 35 MB per layer). A fused kernel computes `silu(gate) * up` in registers before it writes `[512, 17,408]`. The INT8 path already gives 26 to 34%, so do this only if the user wants more.
6. **Decide the default.** Run uio's evaluation suite. Give the user the results above. The user decides whether `int8_prefill` is on by default on GPUs with tensor units.
