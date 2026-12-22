# Run the Qwen4 prompt hyper-connections as three kernels

Applies after patch 0009.

## Why

Each hyper-connection of a prompt step ran as seven passes: the previous branch's inject, the grouped norm (two passes in MLX), the down projection, the gate, the up projection, which wrote a `[rows, 8,192]` matrix, and the mix. That is about 380 MB of memory traffic per call for 2,048 rows, and 80 calls per step.

## The change

- **The norm.** One kernel applies the previous branch's inject and norms the streams, reading them once.
- **The down projection.** It stays MLX's own quantised product.
- **The up projection with the mix.** On GPUs with tensor units (M5 and later, as MLX decides; see below), a kernel runs the up projection with the mix in its epilogue, so the up matrix is never written. Its K loop is MLX's staged tensor-unit loop (`qmm_t_nax_staged_impl` in MLX 0.32.5), step for step, with only the order of the output columns in a tile changed. oMLX's `hc_prefill_nax.py` copies the older 0.32.2 loop, which this MLX no longer uses for this shape.
- Each kernel repeats MLX's arithmetic, so the outputs are the same bit for bit. The loops are unrolled: without that, the small arrays spill to memory and the prompt took 2.5 s longer.

- **The tensor-unit check copies MLX.** `qwen4ExpArchitectureHasTensorUnits` reads the GPU generation from the architecture name exactly as MLX's `Device` does: the two characters before the last one are the tens and the ones, a character that is not an ASCII digit counts as 0, and a last `p` marks a phone GPU. A cleaner parser, such as the number after `_g`, would disagree with MLX on odd names, and the kernel must run exactly when MLX picks its own tensor-unit matmuls. MLX's own answer (`mlx_metal_is_nax_available` in mlx-c) is not reachable from mlx-swift-lm, because `Cmlx` is not a product of mlx-swift.

## Checks

- `Qwen4ExpTensorUnitsTests` checks a table of architecture names, including odd ones such as `applegpu_g100s` and `applegpu_g2xs`, against MLX's reading.

- All kernels gave the same outputs as the MLX path, bit for bit, in 200 of 200 calls of a real prompt.
- The greedy answers to an 8,175-token and a 1,007-token prompt did not change.

## Results

Per call at 2,039 rows, the norm went from 0.90 to 0.37 ms, and the up projection with the mix from 0.94 to 0.54 ms. Together with patch 0010, 21,077 tokens took 16.47 to 17.18 s and 31,713 tokens 26.16 to 27.15 s, against 18.02 to 18.63 s and 28.32 to 28.35 s before.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
