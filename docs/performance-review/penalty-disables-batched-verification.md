# A penalty makes MTP check its drafts one by one

| | |
| --- | --- |
| Expected impact | Medium to high on Qwen3.5 |
| Confidence | High on the defect, medium on the size |
| Size of the change | Small |
| Affects | MTP with a presence, frequency or repetition penalty, or with a thinking budget |

## Problem

The MTP iterator can check all drafts of a round with one read from the GPU. It does this only when the logit processor says that it supports draft replay (`supportsDraftReplay`). All penalty processors do.

The daemon wraps every processor in `WholePromptProcessor`. The wrapper does not forward this property, so the default `false` applies. Each draft is then checked on its own, with a wait for the GPU after each one. A copy of 15 tokens needs about 16 waits instead of 1.

Thinking budgets take the same slow path, because `ThinkingBudgetProcessor` does not declare the property either. This lasts for the whole answer, also after the thinking has ended.

## Where

- `Sources/OIUEngine/EnginePrefill.swift:312-343`: the wrapper has no `supportsDraftReplay`.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/Evaluate.swift:89`: the default is `false`. Lines 753, 789, 820 and 852 return `true` for the penalties.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/MTPSpeculativeTokenIterator.swift:856, 887, 1077`: the fast paths. The loop after line 1112 is the slow one.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/ThinkingBudget.swift:166`: the budget processor.

## Expected impact

Qwen3.5-4B and 9B take the slow path by default, because their `generation_config.json` sets `presence_penalty` to 1.5. Qwen4 and Qwen3.8 set no penalty, so they are affected only by an explicit penalty or budget. The note of `speed/0005` reports 10 to 14.6% faster sampled decode on Qwen3.5-0.8B from that patch as a whole. The loss per extra wait is a guess of 0.2 to 0.5 ms.

## Possible solutions

1. **Forward the property in the wrapper:** `var supportsDraftReplay: Bool { inner.supportsDraftReplay }`. This is one line and needs no patch. It fixes penalties, but not budgets.
2. **Let the budget processor support replay** once the budget is finished, or while it is further away than one round. Its `didSample` reads tokens back from the GPU, so returning `true` alone would only move the waits.

**Risk.** Greedy output should stay the same. With sampling, the distribution stays the same, but a fixed `seed` gives another answer. The checks in [correctness](../technical/correctness.md) apply.

## How to measure

Decode speed of Qwen3.5-4B with MTP at its default sampling, before and after. Repeat with `presence_penalty` 0 to see the upper limit. Add a unit test that the wrapper forwards the property.

## Plans

No plan covers this.
