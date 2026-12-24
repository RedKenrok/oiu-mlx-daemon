# The whole conversation is tokenised again on every turn

| | |
| --- | --- |
| Expected impact | Medium to high on long conversations |
| Confidence | High on the behaviour, medium on the size |
| Size of the change | Medium |
| Affects | Every request, growing with its length |

## Problem

An agent sends the same growing conversation on each turn. The segmented encoder loops over all pieces of the prompt, one after another, and tokenises each one again. It keeps no results. Only the fallback path, which encodes the prompt in one pass, has a cache.

There is a second cost. When a message contains the text of a special token, such as `<think>`, the encoder loads a second full tokenizer without special tokens. It then encodes such a piece twice on every turn. On Qwen4, that load probably takes several seconds the first time.

## Where

- `Sources/OIUPrompt/SegmentedEncoder.swift:89-99`: the loop over the pieces.
- `Sources/OIUPrompt/SegmentedEncoder.swift:106-115`: `encodeData` encodes the text, and then encodes it again with the plain tokenizer.
- `Sources/OIUPrompt/PromptRenderer.swift:61, 452-457`: the cache of the fallback path.

## Expected impact

Preparing 112,915 tokens takes 0.55 to 0.61 s (measured). The share of the tokenizer in this is not known. On the MacBook Air (M1, 8 GB), most of the time goes to the chat template instead (see [the template report](chat-template-is-rendered-repeatedly.md)).

## Possible solutions

1. **A bounded cache in memory from the exact text and kind of a piece to its tokens.** A conversation of 112,000 tokens needs roughly 1.5 MB (calculated). The cache holds prompt text, so it must stay in memory only and be cleared at unload.
2. **Encode the pieces in parallel.** This also helps the first request, but it competes with a generation that is running.
3. **Build the plain tokenizer from data that is already loaded.** This removes the second load.

**Risk.** Low, because no token crosses the border of a piece. The checks in [correctness](../technical/correctness.md) apply, because this is part of prompt rendering.

## How to measure

Time rendering and encoding separately for two turns of the same long conversation.

## Plans

No plan covers this. [Remaining checks](../plans/remaining-checks.md) measures JSON parsing in the same preparation step. Split the time into parsing, rendering and encoding in one measurement.
