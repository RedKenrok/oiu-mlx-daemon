# Draft by copying from the context

Needs `common/mamba-speculative-checkpoints`. Works for any MTP drafter and gains the most with a target that can verify wide steps.

## Why

When a model edits a file or repeats earlier text, the next tokens often copy what followed the same words earlier in the context. Proposing from a trigram index costs almost nothing and can verify up to 15 tokens per round.

## The change

- **`ContextCopyProposer` (new).** Indexes 3-token keys into a 64-bit integer (guiding token IDs up to 21 bits with `maximumIndexableToken` checks so out-of-range vocabularies never collide). Proposes up to 7 tokens, or 15 after a full accepted copy, pausing after a rejected first copied token. Negative sentinel keys (image placeholders) preserve boundaries without being indexed.
- **Persistent cross-turn API.** Exposes `copy()`, `resetRoundState()`, and `trim(to:)` so a server can keep one proposer per cache entry and extend it incrementally across turns instead of rebuilding it on every request.
- **Iterator integration.** `MTPSpeculativeTokenIterator.copyProposer` tries the proposer before the drafter on each round (optionally requiring agreement with the drafter's first token via `copiesNeedDrafterAgreement`) and guards upstream `MTPBlockSizer.record(...)` so wide copies never index past `blockSize - 1`.

## Checks

`Qwen4ContextCopyTests.swift` (`testContextCopyProposesWhatFollowedTheMatch`, `testCopiedDraftsWriteTheGreedyTokens`, both in `Qwen4MoETests`) passes.

## Results

On the Mac mini (M6, 32 GB), renaming a variable in a 160-line Swift file decoded at 105.5 tokens per second with copies versus 56.8–57.1 without.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
