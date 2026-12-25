# Remaining work for Muse Glimmer 1.5

Text, reasoning, tools, forced tool calls, structured output and images work (see [performance](../technical/performance.md#muse-glimmer-15-on-the-mac-mini-m6-32-gb)). Both items below use Muse-Glimmer-1.5-30B-oQ4e. Their measurements need a Mac that runs nothing else.

1. **Faster long prompts.** A prompt of 19,101 tokens takes about 20% longer than in oMLX ([performance](../technical/performance.md#muse-glimmer-15-on-the-mac-mini-m6-32-gb)). oMLX 0.8.9 has three prompt optimisations for this model. All are under the Apache License 2.0. How much each one gives in oiu is not measured, so time them one at a time with `comparisons/readme-bench.sh`:
   - **Its own kernel for quantised products** (`omlx/patches/qwen35_q4_mlp.py`). It covers the MLP and the `q`, `gate` and `o` projections of the attention. The comments in oMLX say that these products take about 87% of the prompt time, and that the kernel is 6.4 to 6.9% faster than MLX's.
   - **Attention for the sliding window** (`span_attention.py` in `omlx/patches/mlx_vlm_muse_glimmer_compat/`). Of the 52 layers, 39 only look back 2,048 tokens.
   - **Fused normalisation** (`norm_kernels.py` in the same folder). One kernel does the norm, the addition and the next norm.
2. **A real uio task.** Run the Go module task with two parallel subagents, at `low`, `medium` and `xhigh`. Record the time, the reasoning tokens and whether the task passes. oiu keeps the template's default effort, `xhigh`.

Version 1.0 is not supported for images: it swaps height and width in the position order, and the Swift port always uses the order of version 1.5.
