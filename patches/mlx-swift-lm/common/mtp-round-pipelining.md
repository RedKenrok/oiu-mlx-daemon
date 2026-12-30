# Pipeline MTP drafter commits and batch sampled verification

Changes `Libraries/MLXLMCommon/MTPSpeculativeTokenIterator.swift` and `Tests/MLXLMTests/MTPSpeculativeTokenIteratorTests.swift`.

## Why

In `MTPSpeculativeTokenIterator.speculateRound()`, two GPU idle gaps slowed speculative decode on every Apple Silicon Mac:

1. After `commitDrafterState(...)` updated the stateful drafter's cache and seed token, the lazy MLX graph was not submitted until the next round began. The GPU sat idle while `next()` drained `pendingTokens` and the server streamed SSE chunks over the socket.
2. When sampling at nonzero temperature with a stateful processor that supports draft replay (such as `ThinkingProcessor` or `RepetitionPenaltyProcessor`), `verifyBySpeculativeSampling` and the sampled fallback branch fell back to a per-token `.item()` / `eval()` loop, forcing up to `numDraft + 1` CPU–GPU synchronizations per round.

## The change

- **Asynchronous drafter commit.** Immediately calls `asyncEval(drafterArrays)` right after `statefulDrafter.commitDrafterState(...)` so the GPU evaluates the drafter commit and next-round seed token in parallel with cache reconciliation and host token streaming. Because `commitDrafterState` already happened before `pendingTokens` drained, early stops (`maxTokens`, stop sequences, client cancellation) keep exact rewind and continuation boundaries.
- **One-readback sampled verification.** Extends `verifyBySpeculativeSampling` and the sampled fallback branch to use `processDrafts` when `processor.supportsDraftReplay == true`, evaluating all `numDraft + 1` rows in one GPU readback and calling `processor.didSample` and `recordLogProbabilities` only for the emitted prefix. Non-replayable processors keep the sequential path. When the request asks for the model's own log probabilities, the batched calls pass `keepingInput`, as upstream does (#903), so a processor that writes into its input does not change the reported values.

## Checks

All `MTPSpeculativeTokenIteratorTests` and `Qwen35MTPMetalTests` pass, including new tests verifying batched speculative sampling with a stateful draft-replay processor and early stopping mid-`pendingTokens` after asynchronous drafter commits.

## Results

On the MacBook Air (M1, 8 GB) on top of `qwen35/vlm-verify-rope-and-kv8`, `qwen35/fused-projections` and `qwen35/shared-gated-delta-net-kernels` (`--drafting mtp,copy`):

- `Qwen3.5-0.8B-OptiQ-4bit`: greedy MTP decode rose from 67.5 to 68.5 tok/s (+10.0% over the 62.3 tok/s baseline), and sampled decode (`temperature = 0.7`) rose from 55.0–55.6 to 56.6–59.0 tok/s (+10 to +14.6% over baseline).
- `Qwen3.5-4B-OptiQ-4bit`: greedy MTP decode rose from 18.9 to 19.6 tok/s (+16.0% over the 16.9 tok/s baseline), and sampled decode (`temperature = 0.7`) rose from 18.5–19.9 to 19.8–20.5 tok/s (+15 to +19.9% over baseline).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
