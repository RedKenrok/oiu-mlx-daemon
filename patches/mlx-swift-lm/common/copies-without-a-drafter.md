# Copy from the context without a drafter

Needs `common/mtp-context-copy`, which holds the proposer.

## Why

`MTPSpeculativeTokenIterator` copies from the context, but it needs an MTP head or a draft model. `PromptLookupTokenIterator` needs neither. But its index counts which token follows the last one to four tokens, and it builds that index again for every request.

## The change

- **`copyProposer`.** `PromptLookupTokenIterator` takes a `ContextCopyProposer` in place of its own index. A server can then keep one proposer per conversation, and copies have the same length and pauses as with a drafter.
- **The first token is checked before the wide step.** After an ordinary step, the next token is already being computed. The iterator waits for it, and drops a copy that starts with another token.

Without `copyProposer`, the iterator works as before.

## Checks

In `PromptLookupTokenIteratorTests`:

- `copyProposerDraftsMatchAutoregressive` compares the tokens and the cache with ordinary decoding, for copies that are accepted, partly rejected and stopped early, with and without recurrent state.
- `copyWithAWrongFirstTokenIsNotVerified` checks that such a copy costs no wide step.

## Results

On the Mac mini (M6, 32 GB), tokens per second for a file edit without a head or draft model:

| Model | Without copies | With copies |
|---|---|---|
| Muse-Glimmer-1.5-30B-oQ4e | 8.9 | 23.8 |
| Qwen3.5-9B-OptiQ-4bit | 24.3 | 87.1 |
| Qwen3.8-27B-OptiQ-4bit | 7.9 | 31.7 |
| Qwen4-35B-A3B-oQ4e-mtp | 43.4 | 90.6 |

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
