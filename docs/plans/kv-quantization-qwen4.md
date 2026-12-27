# An 8-bit KV cache for Qwen4

`kv_bits = 8` works on Qwen4 ([reference](../reference/configuration.md#8-bit-kv-cache-kv_bits--8)). The kernels read the 8-bit keys and values directly (`speed/0022`, [note](../../patches/mlx-swift-lm/speed/0022-qwen4-8-bit-key-value-cache.md)). The drift, the speed up to 105,265 tokens and the calibrated window are in [performance](../technical/performance.md#qwen4-with-an-8-bit-cache). One check remains.

## Check on the Mac mini (M6, 32 GB)

Run the uio acceptance task (the Go module with two subagents) at both widths. Record whether it passes, the time and the number of compactions. Use a uio build that reserves a twelfth of the window for the next step (uio commit `22f412d` or later). An older build reserves the whole output ceiling. With a window of 32,768 tokens and a ceiling of 16,384, it compacts after about 2,000 tokens and stops at its limit of four compactions, whatever the model does.

## Decision

Report the task results for 8 and 16 bits next to the measured speed and window. The user then decides whether to recommend `kv_bits = 8` for Qwen4. After that, move the drift table to the reference, and remove this plan.

The `simdgroup_matrix` kernel for M1 to M4 has the same 8-bit version and passes its tests on an M6, but its speed is not measured on those GPUs. That needs an older Mac with enough memory for the checkpoint.
