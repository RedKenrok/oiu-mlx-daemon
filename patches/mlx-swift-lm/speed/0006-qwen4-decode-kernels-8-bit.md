# Let the Qwen4 decode kernels take 8-bit projections

Applies to PR #870 on its own. It changes the fused decode kernels that the PR adds for the MoE block and the hyper-connections.

## Why

The kernels only took plain 4-bit projections. The mixed-precision oQ checkpoints keep some projections at 8 bits. oQ4e keeps the shared experts at 8 bits with group size 128, and the shared expert gate and the hyper-connection projections at 8 bits with group size 64. So these layers took the slower general path.

## The change

The kernels repeat MLX's matrix-vector arithmetic. At 8 bits, MLX reads 8 values per lane from each block of 256 values, where 4-bit reads 16 from each block of 512, and it does not prescale the input. The kernels now do the same, selected by template parameters. The routed experts, the shared expert and the shared expert gate each have their own bits and group size.

## Checks

- The library's kernel tests now also cover 8 bits, a 256-value low rank and the quantisation of oQ4e. The kernels match the MLX operations bit for bit.
- Teacher forcing with the answer read one token at a time passes against the general path (`docs/technical/performance.md`, "Qwen4 on the Mac mini (M6, 32 GB)").

## Answers can change

In the full model, the general path runs compiled, fused operations that round differently from the plain operations. So a greedy answer can change after a few dozen tokens when the kernels run. The PR's own 4-bit kernels do the same on the plain 4-bit checkpoint, after about 25 tokens of a 2,010-token prompt.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
