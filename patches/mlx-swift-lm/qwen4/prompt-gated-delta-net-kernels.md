# Run the steps around the Qwen4 Gated DeltaNet recurrence of a prompt step as two kernels

Two kernels for the Gated DeltaNet layers of a prompt step longer than 16 tokens: one before mlx's recurrence kernel and one after it.

## Why

oMLX read a 21,077-token prompt about 0.70 s faster in its Gated DeltaNet layers. The recurrence was not the cause: mlx's kernel, which oiu uses, is faster than oMLX's with steps of 2,048 tokens. Around the recurrence, a prompt step ran about ten separate passes over the step: joining the conv state to the projections, the depthwise conv, the silu, the q and k norms, their scales, and the casts of q and k to float32. After it, a cast of the output, the gated RMSNorm and the sigmoid gate followed. Each pass reads and writes the whole step.

## The change

- **Before the recurrence.** One simdgroup per (token, conv head) runs the depthwise conv over the token's window and its silu. For q and k, it then runs MLX's RMSNorm without weight (`rms_single_row`, 4 values per lane, without a redundant second `simd_sum`) and the scale. It writes q and k in float32, as the recurrence reads them, and v in the input dtype. The next conv state is the step's last rows, so the step needs no joined copy.
- **After the recurrence.** One simdgroup per (token, value head) rounds the float32 output to the input dtype, as the unfused step casts it. Then it runs MLX's RMSNorm with weight and either the float32 sigmoid gate (`SIGMOID_GATE = true`, Qwen4) or the float32 SiLU gate (`SIGMOID_GATE = false`, Qwen3.5 via `qwen35/shared-gated-delta-net-kernels`).
- The decode kernel of `qwen4/decode-kernels-8-bit` already runs the same arithmetic for steps of up to 16 tokens. These kernels repeat it for longer steps, exported with `package` visibility so `Qwen35` (`qwen35/shared-gated-delta-net-kernels`) shares the same kernels for head layouts that take mlx's fused recurrence kernel.

## Checks

- A benchmark ran the old steps and the kernels on random inputs at Qwen4's shapes, with 512 and 2,048 tokens. q, k, v, the gated output and the whole layer were the same bit for bit.
- With Qwen4-35B-A3B-oQ4e-mtp, the greedy answers to prompts of 1,213, 22,888, 23,108 and 33,093 tokens were the same, byte for byte, as without the patch.
- `PromptCacheCorrectnessTests` gives the same numbers as without the patch.

## Results

At 2,048 tokens, the steps before the recurrence took 0.69 ms instead of 2.42 ms per layer, and one whole layer without its projections took 3.81 ms instead of 5.93 ms. In `oiu serve`, alternating builds twice, 22,888 tokens took 15.43 to 15.93 s instead of 16.22 to 16.32 s, and 33,093 tokens 23.34 to 24.37 s instead of 24.62 to 25.74 s. The threadgroup size (32 to 256 threads) made no difference.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
