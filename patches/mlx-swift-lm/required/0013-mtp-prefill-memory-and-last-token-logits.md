# MTP chunked prefill memory and last-token logits

Applies after `required/0012`. Fixes three memory spikes during MTP prompt prefill on Qwen3.5 VLM and stateful MTP drafters.

## Why

On the MacBook Air (M1, 8 GB), enabling `mtp = true` cut `Qwen3.5-4B-OptiQ-4bit`'s calibrated context window nearly 4x (from `31,744` tokens down to `8,192` tokens). Inspection showed three causes:

- `MLXVLM.Qwen35.prepareContinuation` called `asyncEval(typedCache)` between chunks without evaluating the newly appended hidden state in `emittedHiddenStates`. Each chunk's lazy hidden-state graph kept references to intermediate activations and pre-update cache tensors across every earlier chunk, causing quadratic memory growth in chunk count.
- `MLXVLM.Qwen35.LanguageModel` and `MLXLLM.Qwen35TextModel` disabled `lastTokenOnly` whenever `emitDrafterState` was true, and `prepareContinuation` did not pass `lastTokenOnly: true`. On the final chunk of a prompt, `lm_head` projected all 512 tokens across the 248,320-token vocabulary (~254 MB) even though `MTPSpeculativeTokenIterator.prepare` only reads the final token's logits.
- `MTPSpeculativeTokenIterator.prepare` sliced `targetBoundaryHidden` with `targetHidden[0..., (-1)..., 0...]` (a contiguous view that pinned the full `[1, promptLength, hiddenSize]` prompt hidden buffer inside `PromptCache.Drafter.boundaries`) and left the full-prompt hidden tensor in `mainState[mtpLastHiddenStatesKey]` after `prepareDrafterState` and `resumeDrafterState` finished.

## The change

- Evaluates each chunk's emitted hidden state alongside `typedCache` inside `MLXVLM.Qwen35.prepareContinuation` and passes `lastTokenOnly: true` for prefill chunks while keeping full `hiddenStates` in `state[mtpLastHiddenStatesKey]`.
- Allows `lastTokenOnly` to trim only the vocabulary projection input (`lm_head`) on `MLXVLM.Qwen35` and `MLXLLM.Qwen35TextModel` even when `emitDrafterState` is true (multi-token verify calls leave `lastTokenOnly` false).
- Copies the single boundary row in `MTPSpeculativeTokenIterator.prepare` via `.take(..., axis: 1)`, evaluates the drafter's prompt state (`cache`, `seedToken`, `seedHidden`, `targetBoundaryHidden`), and replaces `mainState[mtpLastHiddenStatesKey]` with `targetBoundaryHidden` so full-prompt hidden buffers free before decode.

## Checks

Verified with `make vendor`, `make verify-vendor`, `make test-vendor`, `PromptCacheCorrectnessTests`, and `oiu calibrate --dry-run` on `Qwen3.5-4B-OptiQ-4bit` (`mtp = true`).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
