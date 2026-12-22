# Prefetch Qwen4 n-gram rows ahead of prompt steps

Applies after `speed/0003`. Combines lookahead across prompt steps, first-step prefetching, and single-pass CPU row hashing.

## Why

When the 12.8 GB Qwen4 n-gram table stays file-backed (`required/0001`), faulting its pages in during each prompt step left the GPU idle for 60–240 ms per step, and the first step of each segment had no previous step to overlap. Hashing the next step's tokens on the CPU for prefetch and then hashing them again on the GPU during `shardedLookup` also duplicated work.

## The change

- **Bounded background prefetch.** `PagePrefetcher` (in `FileBackedEmbedding.swift`) runs at most 32 reader threads on one serial queue per model, retains the owning `MLXArray` mappings while reads are active, caps queued batches at 2, and exposes `waitForPagePrefetches()` for clean model switches.
- **First-step and next-step overlap.** `prefillStreams` computes the global n-gram rows on the CPU for the first step of each segment (matching EOS padding on empty caches) and for each following step before `asyncEval`, prefetching their pages while the GPU runs.
- **Single-pass hashing.** Prefetched global rows are passed directly to `shardedLookup(globalRows:...)` so the forward pass does not re-hash tokens on the GPU.

## Checks

`PagePrefetcherTests` and `Qwen4ExpTests` pass.

## Results

On the Mac mini (M6, 32 GB), per-step table read latency dropped from 60–240 ms to 7–30 ms, reducing 23,108-token prompt prefill from 15.95–16.65 s to 15.30–15.87 s with byte-identical greedy answers.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
