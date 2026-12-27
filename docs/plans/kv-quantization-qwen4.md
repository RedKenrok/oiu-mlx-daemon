# An 8-bit KV cache for Qwen4

`kv_bits = 8` works on Qwen4 ([reference](../reference/configuration.md#8-bit-kv-cache-kv_bits--8)). The kernels read the 8-bit keys and values directly (`speed/0022`, [note](../../patches/mlx-swift-lm/speed/0022-qwen4-8-bit-key-value-cache.md)). The drift, the speed up to 105,265 tokens, the calibrated window and a uio task are in [performance](../technical/performance.md#qwen4-with-an-8-bit-cache). All checks on the Mac mini (M6, 32 GB) are done, and one decision remains.

## Decision

The user decides whether to recommend `kv_bits = 8` for Qwen4. After that, move the drift table to the reference, and remove this plan.

The `simdgroup_matrix` kernel for M1 to M4 has the same 8-bit version and passes its tests on an M6, but its speed is not measured on those GPUs. That needs an older Mac with enough memory for the checkpoint.
