# Remaining work for Muse Glimmer 1.5

Text, reasoning, tools, forced tool calls, structured output and images work on both checkpoints in `~/Code/_models` (see [performance](../technical/performance.md#muse-glimmer-15-on-the-mac-mini-m6-32-gb)). These checks and choices are left.

1. **A real uio task.** Run the Go module task with two parallel subagents, at `low`, `medium` and `xhigh`. Record the time, the reasoning tokens and whether the task passes, and recommend one of the two checkpoints. oiu keeps the template's default effort, `xhigh`.
2. **Image numbers against Python.** The answers to the three test images are right, but no numbers have been compared. `compare_vlm.py score` needs three changes: ask for effort `low` instead of `none`, write this model's frames in `answer_opening`, and use a reference that respects `use_ij_pos_encoding`. mlx-vlm 0.8.5 ignores that setting, and then places the parts of non-square images wrongly.
3. **Memory with a large image.** Measure the peak with one image of 4,096 tokens and a long conversation, and check that the calibrated context window leaves room for the vision encoder (3.8 GB).
4. **Speed against oMLX** on the same checkpoint, with `comparisons/readme-bench.sh`. The script reads `OMLX_API_KEY` from `.env`, so the user runs the oMLX part.
5. **Drafting.** Neither checkpoint has an MTP head. `transformers` has a separate `muse_glimmer_assistant` drafter, and oMLX has code for it, but mlx-swift-lm does not. First check whether an assistant for version 1.5 exists and what oMLX gains from it.

Version 1.0 is not supported for images: it swaps height and width in the position order, and the Swift port always uses the order of version 1.5.
