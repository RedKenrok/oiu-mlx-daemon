# Run Qwen4 prompt experts with fused route sort and 64-row tiled kernels

Applies after `speed/0009`. Lives in its own file `Libraries/MLXLMCommon/Models/Qwen4ExpPromptExperts.swift` and is controlled by `Qwen4PromptKernels.experts` and `Qwen4PromptKernels.expertTiles`.

## Why

On a 2,039-row prompt step, routed experts spent time copying token rows into route order, sorting with two `argSort` calls, writing intermediate gate and up matrices before activation, and running 32-row tiles across output columns with poor expert weight cache locality.

## The change

- **Fused route sort.** One 1,024-thread counting sort orders routes by expert and computes each expert's start offset without copying token activations.
- **Fused gate+up+SiLU and down projection.** On Metal 4 tensor units (M5 and newer), one kernel reads unsorted activations through the route order and outputs `silu(gate) * up`, and a second plain mode runs the down projection (when at least 16 routes and 4 routes per expert match MLX's `gather_qmm_rhs_nax` threshold). On M1 to M4 GPUs without tensor units, a clean-room MIT `BM = 64, BN = 64, BK = 32` `simdgroup_matrix<float, 8, 8>` variant runs for 4-bit and 8-bit affine experts (`group_size = 64`) when `routes / experts >= 64` (such as Qwen4's 2,048-row prompt chunks), while smaller batches stay on MLX `SwitchGLU`.
- **64-row tiles along the x axis (`.expertTiles`).** Places one expert's 64-row tiles side by side so weight tiles stay hot in cache.

## Checks

`Qwen4ExpPromptKernelTests`, `Qwen4ExpPromptAttentionSimdgroupTests`, and `Qwen4ExpTests` pass.

## Results

- On the Mac mini (M6, 32 GB) at 2,048 tokens, gate+up+SiLU dropped from 5.65 ms to 4.62 ms and down projection from 3.03 ms to 2.52 ms, reducing 22,888-token prefill from 15.43–15.93 s to 14.42–14.48 s with byte-identical greedy answers.
- On the MacBook Air (M1, 8 GB) at Qwen4 expert shapes (`hidden = 2,048`, `intermediate = 1,024`, `experts = 128`, `top_k = 8`, 4-bit affine `group_size = 64`, `rows = 2,048`), the `simdgroup_matrix` kernels cut gate+up+SiLU from 144.81 ms to 135.65 ms (-6.3%) and down from 72.40 ms to 65.97 ms (-8.9%), saving 15.6 ms per layer. At 512 rows (`routes / experts = 32`), MLX stays 0.5 to 3.2% faster, so M1 to M4 gates on `routes / experts >= 64`.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
