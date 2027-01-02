# Continue the draft head of Mistral 5 across generations

Uses the public continuation API from `common/public-state-and-mtp-continuation`.

## Why

The checkpoint of Mistral 5 Nano has an MTP head, which guesses the next token. Without `ResumableMTPDrafterModel` conformance, `MTPSpeculativeTokenIterator` stops drafting whenever the main cache already holds a prefix. That happens on every agent turn after the first, and oiu accepts only a head that can continue.

## The change

- `NemoChonkMTPDraftModel` conforms to `ResumableMTPDrafterModel`. `resumeDrafterState` reads the new tokens in prompt steps, and `finalizeDrafterState` cuts the caches of the head back to one token before the target.
- `finalizeShiftedMTPDrafterState` counts the tokens in the caches inside a `CacheList`, because the list itself reports an offset of 0. The head of Mistral 5 keeps its keys and values next to its index keys in such a list.

## Checks

`NemoChonkVisionTests.predictionContinuesAWarmCache` compares a second turn on a warm cache with a run over the whole sequence: the tokens, and both caches of the head. oiu runs its own tests with the head of a small Mistral 5 checkpoint (`make test-engine`).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
