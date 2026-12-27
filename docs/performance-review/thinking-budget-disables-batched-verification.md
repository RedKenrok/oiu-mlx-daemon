# A thinking budget makes MTP check its drafts one by one

| | |
| --- | --- |
| Expected impact | Low with a thinking budget, none otherwise |
| Confidence | High on the defect, medium on the size |
| Size of the change | Small to medium |
| Affects | MTP with a thinking budget |

## Problem

The MTP iterator can check all drafts of a round with one read from the GPU. It does this only when every logit processor supports draft replay (`supportsDraftReplay`). `ThinkingBudgetProcessor` does not declare this property, so the default `false` applies. Each draft is then checked on its own, with a wait for the GPU after each one. A copy of 15 tokens needs about 16 waits instead of 1. This lasts for the whole answer, also after the thinking has ended.

## Where

- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/ThinkingBudget.swift:166`: the budget processor.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/MTPSpeculativeTokenIterator.swift`: `verifyBySpeculativeSampling` and the checks of `supportsDraftReplay`.

## Expected impact

With penalties, which had the same problem, checking the drafts together made an edit 3 to 7% faster, and other answers gained nothing that could be measured ([measured](../technical/performance.md#checking-drafts-together-under-a-penalty)). A thinking budget probably behaves the same.

## Possible solution

**Let the budget processor support replay** once the budget is finished, or while it is further away than one round. Its `didSample` reads tokens back from the GPU, so returning `true` alone would only move the waits.

**Risk.** Greedy output should stay the same. With sampling, the distribution stays the same, but a fixed `seed` gives another answer. The checks in [correctness](../technical/correctness.md) apply.

## How to measure

Decode speed of Qwen3.5-4B with MTP, with and without a thinking budget.
