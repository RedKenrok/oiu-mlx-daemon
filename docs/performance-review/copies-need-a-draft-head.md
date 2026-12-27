# Copying from the conversation works only with an MTP head

| | |
| --- | --- |
| Expected impact | High for edits on Inkling 2, none for prose |
| Confidence | High that copies are off, medium on the gain |
| Size of the change | Medium |
| Affects | Inkling 2 by default, `mtp = false`, and checkpoints without a head |

## Problem

When an agent rewrites a file, most of the new tokens already exist in the conversation. oiu can propose such tokens as drafts (`copy_drafts`), but it attaches the proposer only inside the MTP iterator. Without a head, every copied token costs a full step.

## Where

- `Sources/OIUEngine/EngineSession.swift:824-840`: the `ContextCopyProposer` is attached only in `speculativeIterator`.
- `docs/reference/configuration.md:118, 120`: `mtp` is off by default for Inkling 2.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/PromptLookupDecoding.swift`: upstream has an iterator that copies without a head. oiu does not use it.

## Expected impact

Edits on Inkling 2 run at 33.2 to 34.0 tokens per second (measured). A step of 2 to 8 tokens costs about twice a step of one token (measured). Eight accepted tokens for the price of two steps give up to 4 times the speed inside a copy (calculated). A whole edit gains less. On Qwen4, the model accepted 985 of 991 copied tokens.

## Possible solutions

1. **Use `PromptLookupTokenIterator` when there is no head.** It pauses after rejected copies. Its defaults need tuning, because a match of one token is too short here.
2. **Let the MTP iterator run with copies only.** This keeps the copy index that oiu extends on each turn, but it needs a larger patch.

In both cases, no head confirms the first token. A longer match, such as 12 tokens instead of 6, makes up for this.

**Risk.** The model checks every token, but wider steps round differently. Check Inkling 2 at widths of 2 to 8, and check its convolution states after a rejected copy.

## How to measure

The edit, story and agent session requests on Inkling 2, with copies on and off.

## Related work

The feature request [Decode kernels for several tokens on Inkling 2](../feature_request.md#decode-kernels-for-several-tokens-on-inkling-2) would increase the gain, but it does not turn copies on. The rejected "shorter matches without the agreement of the head" was measured on Qwen4, where the head is the alternative.
