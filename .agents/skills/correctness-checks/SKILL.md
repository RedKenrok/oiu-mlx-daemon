---
name: correctness-checks
description: Use after a change that can alter the model's output, such as prompt rendering, tokenising, prefill, cache reuse, the disk cache, MTP drafts, tool call parsing, expert streaming or a kernel, and before you claim that answers stay the same.
---

# Running correctness checks

Read `docs/technical/correctness.md` for full details before running checks.

1. Run the local engine, turn-cache, disk-cache, MTP and process-history suites on the generated tiny Qwen3.5, Qwen4, Mistral 5 and Gemma3 checkpoints (no downloaded model needed):
   ```sh
   make test-engine
   ```
   When you also have a downloaded checkpoint, run the teacher-forcing test against it too. List `~/Code/_models` first, and use a folder that exists:
   ```sh
   TEST_RUNNER_OIU_TEST_MODEL=~/Code/_models/MODEL make test
   ```
   After `make build`, run `make smoke` (which also sends a live chat completion against `.build/tiny-checkpoints/tiny-qwen35` or `OIU_SMOKE_MODEL`).
2. For Qwen4 tool-call parsing changes, regenerate `expected.json` with `comparisons/qwen4_tool_calls.py` and run `make test` (`Qwen4ToolCallTests`).
3. For Qwen4 segmented encoder changes, run `comparisons/compare_qwen4_encoder.py` and `Qwen4SegmentTokenTests` with `OIU_TEST_MODEL` and `OIU_QWEN4_OFFICIAL_TOKENS`.
4. Never commit prompt or answer text; write any temporary token dumps under the cache directory or `/private/tmp`.
5. Put the results with their setup (Mac, commits, versions) in the pull request. The documentation only says what a setting changes in the answers, in its section of `docs/reference/configuration.md`. Raw output goes into `comparisons/out/`, which git ignores.
