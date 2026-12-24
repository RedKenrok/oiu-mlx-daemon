# Remaining work for Muse Glimmer 1.5

Text, reasoning, tools, forced tool calls, structured output and images work (see [performance](../technical/performance.md#muse-glimmer-15-on-the-mac-mini-m6-32-gb)). Both checks below use Muse-Glimmer-1.5-30B-oQ4e and need a Mac that runs nothing else.

1. **Speed against oMLX** on the same checkpoint, with `comparisons/readme-bench.sh`. Set `skip_vision_encoder` to true in `OMLX_MODEL_SETTINGS`, because oiu loads the image encoder only for images. Decode is limited by memory bandwidth, so look at prompts of about 19,000 tokens first. If oiu is slower there, compare with oMLX's prompt kernels for this model.
2. **A real uio task.** Run the Go module task with two parallel subagents, at `low`, `medium` and `xhigh`. Record the time, the reasoning tokens and whether the task passes. oiu keeps the template's default effort, `xhigh`.

Version 1.0 is not supported for images: it swaps height and width in the position order, and the Swift port always uses the order of version 1.5.
