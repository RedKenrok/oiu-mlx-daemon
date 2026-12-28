# Copying from the conversation works only with an MTP head

| | |
| --- | --- |
| Expected impact | Not measured for edits, none for prose |
| Confidence | High that copies are off, medium on the gain |
| Size of the change | Medium |
| Affects | Checkpoints without a head or draft model, and `mtp = false` |

## Problem

When an agent rewrites a file, most of the new tokens already exist in the conversation. oiu can propose such tokens as drafts (`copy_drafts`), but it attaches the proposer only inside the MTP iterator. Without a head, every copied token costs a full step.

## Where

- `Sources/OIUEngine/EngineSession.swift:824-840`: the `ContextCopyProposer` is attached only in `speculativeIterator`.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/PromptLookupDecoding.swift`: upstream has an iterator that copies without a head. oiu does not use it.

## Expected impact

Edits on Muse Glimmer without its [draft model](../technical/performance.md#muse-glimmer-with-a-draft-model) run at 8.9 tokens per second, the same as its other text (measured). With the draft model, copies already work. On Qwen4, the model accepted 985 of 991 copied tokens.

## Possible solutions

1. **Use `PromptLookupTokenIterator` when there is no head.** It pauses after rejected copies. Its defaults need tuning, because a match of one token is too short here.
2. **Let the MTP iterator run with copies only.** This keeps the copy index that oiu extends on each turn, but it needs a larger patch.

In both cases, no head confirms the first token. A longer match, such as 12 tokens instead of 6, makes up for this.

**Risk.** The model checks every token, but wider steps round differently. The widths of 2 to 16 are [checked](../technical/performance.md#correctness) for Muse Glimmer.

## How to measure

The edit, story and agent session requests on Muse Glimmer, with copies on and off.

## Related work

The rejected "shorter matches without the agreement of the head" was measured on Qwen4, where the head is the alternative.
