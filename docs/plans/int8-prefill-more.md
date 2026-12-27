# More INT8 prefill for Qwen4

On Qwen4, `int8_prefill` (`speed/0020`, based on oMLX) rounds only the routed expert activations to 8-bit integers. It reads long prompts 3 to 6% faster, against 10 to 15% for oMLX's INT8 prefill ([performance](../technical/performance.md#int8-prefill-ported-from-omlx)). On Qwen3.5 and Qwen3.8, the setting uses MLX's own INT8 products and gives 25 to 32%. This plan uses those products for Qwen4 too. The user then decides whether the setting becomes the default on M5 and newer GPUs.

A patch may be heavily based on oMLX when that makes oiu faster. Such a patch uses the Apache License 2.0 and says so in the Licence section of its note ([patches](../../patches/README.md)).

## Why INT8 prefill is expected to perform better

On Apple M5 and newer GPUs (Metal 4 tensor units), long prompt steps (`rows = 1,024` to `2,048`) are compute-bound in matrix multiplications rather than memory-bandwidth bound on weights. Three hardware effects make 8-bit integer activation products faster than 16-bit bfloat16 products in this regime:

- **Higher tensor-unit math throughput.** Integer `int8 × int8 -> int32` matrix multiply-accumulate runs at roughly double the operations per cycle of `bf16 × bf16 -> fp32` on Metal 4 tensor units. Dequantizing 4-bit or 8-bit weights into `int8` integers instead of `bf16` also skips floating-point scale/bias math inside the inner `K` loop, moving dequantization scales to a single per-row and per-group epilogue multiply after accumulation.
- **Half the activation memory traffic and threadgroup storage.** Each quantized activation takes 1 byte instead of 2 bytes (plus one float32 scale per row, less than 0.2% overhead at `hidden = 2,048`). Staging 1-byte activations through threadgroup memory cuts tile storage and load traffic in half, which lets more threadgroups stay resident per GPU core and hides memory latency better.
- **Why routed experts alone gave only 3 to 6%.** `speed/0011` already runs Qwen4's routed experts on fast 16-bit tensor-unit kernels, and routed experts split 2,048 tokens across 256 experts into smaller per-expert groups (~64 rows per expert). By contrast, dense projections (attention `q/k/v/o`, Gated DeltaNet `qkv/z/out`, and the shared expert `gate/up/down`) multiply all 2,048 rows as tall dense matrices, which stay much more compute-bound and spend a large share of each layer's remaining time.

## MLX's own INT8 products

oiu already carries MLX's INT8 path for dense products ([patch](../../patches/mlx/0003-int8-dense-products.md)). In `Qwen4-35B-A3B-oQ4e`, the dense projections all have 8-bit weights, which this path can read. An experimental build with it reads prompts of 21,000 to 34,000 tokens 5 to 6% faster, and 10 to 12% faster together with the 8-bit experts. It speeds up the large products and slows down the small ones ([performance](../technical/performance.md#int8-prefill-with-mlxs-dense-products)).

## What to report

- The prefill time of prompts of about 21,000 and 31,600 tokens (`comparisons/source-prompt.sh` with 68,000 and 108,000 characters, timed with `comparisons/stream-time.sh`) with INT8 for the chosen products only.
- The drift in teacher forcing over 4,000 prompt and 128 answer tokens, next to the limits of [correctness](../technical/correctness.md), and the changed top tokens.
- The score of uio's evaluation suite (`tools/eval` in `../uio-coding-agent`) with the setting on and off.

## Steps

1. **Time oMLX on the same day.** Run it with `a8_prefill_enabled` on and off on the same prompts.
2. **Choose the products on Qwen4.** `oiu_set_mlx_int8_products` switches the path for the whole process, and MLX reads it when it encodes a product. So the choice needs a flag per product instead. Use the path for `q_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z` and `out_proj`. Leave out `k_proj`, `v_proj`, the indexer, the shared expert and the hyper-connections, because they get slower.
3. **Check the drift on Qwen4.** The largest difference of any top token is above the limit, for the 8-bit experts too, but only at tokens with a probability below one in a million. With the chosen products the indexer reads its input in 16 bits, which may lower the drift.
4. **Try a fused dense `gate + up + SiLU` prefill kernel for Qwen3.8-27B.** `speed/0016` fuses `gate_proj + up_proj` into one product followed by a separate `split` and `swiGLU`. That writes and reads a `[512, 34,816]` tensor again (about 35 MB per layer). A fused kernel computes `silu(gate) * up` in registers before it writes `[512, 17,408]`.
5. **Decide the default.** Run uio's evaluation suite with the setting on and off, on Qwen3.8 and Qwen4. The user decides from the results whether `int8_prefill` is on by default on GPUs with tensor units.
6. **Drop the patches.** Remove `patches/mlx/0003` and `patches/mlx-swift/0001` once mlx-swift moves to an MLX with this path.
