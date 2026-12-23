# Remaining work for Muse Glimmer 1.5

Text, reasoning, tools, forced tool calls, structured output and images work on both checkpoints in `~/Code/_models` (see [performance](../technical/performance.md#muse-glimmer-15-on-the-mac-mini-m6-32-gb)). Both checks below need a Mac that runs nothing else.

1. **Speed against oMLX** on the same checkpoints, with `comparisons/readme-bench.sh`. The script reads `OMLX_API_KEY` from `.env`, so the user runs the oMLX part. Decode is limited by memory bandwidth, so look at prompts of about 19,000 tokens first. If oiu is slower there, compare with oMLX's prompt kernels for this model.
2. **A real uio task.** Run the Go module task with two parallel subagents, at `low`, `medium` and `xhigh`. Record the time, the reasoning tokens and whether the task passes, and recommend one of the two checkpoints. oiu keeps the template's default effort, `xhigh`.

Version 1.0 is not supported for images: it swaps height and width in the position order, and the Swift port always uses the order of version 1.5.
