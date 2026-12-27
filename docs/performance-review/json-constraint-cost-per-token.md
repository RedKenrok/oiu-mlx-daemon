# JSON constraints do much CPU work per token

| | |
| --- | --- |
| Expected impact | Low to medium |
| Confidence | High on the behaviour, low on the time |
| Size of the change | Medium |
| Affects | `response_format` with JSON, and named tools with typed arguments |

## Problem

Each constrained token waits for the GPU, copies about 248,000 scores to the CPU and scans them for the best 256. The automaton then tries the text of up to 256 tokens.

A cache for the allowed tokens exists, but the fast path never writes to it. Almost every lookup therefore misses, and each lookup hashes the whole schema.

The first such request after a load has an extra cost. It decodes the text of the whole vocabulary, one token at a time, while the GPU waits. The fast path needs at most 256 of these texts.

## Where

- `Sources/OIUEngine/StructuredOutputProcessor.swift:193-262`: `resolveValidTokenIDs`. Only the fallback calls `maskCache.store`.
- `Sources/OIUEngine/StructuredOutputProcessor.swift:34-45`: `ensureSize` decodes the vocabulary.
- `Sources/OIUEngine/ToolArgumentsConstraintProcessor.swift:632-655`: the same pattern.

## Expected impact

Guesses: 1 to 3 ms per token, against about 23 ms per Qwen4 step, and a pause of 0.5 to 1.5 s for the first request.

## Possible solutions

1. **Find the best 256 on the GPU**, and read back only those.
2. **Sample first and check only the chosen token.** Build the full mask only when it is not allowed. With sampling, a refused token must be drawn again from the masked scores to stay exact.
3. **Give each state of the automaton a small number as key**, or skip the lookup. Do not simply store the result of the fast path, because it depends on the scores and not only on the state.
4. **Decode token texts on demand**, or build the table in the background during the prompt.

**Risk.** Solutions 1, 3 and 4 do not change the output. Solution 2 needs care with sampling.

## How to measure

Time `process` and `ensureSize` in a unit test with made-up scores. This needs a tokenizer, but no model.

## Related work

Drafts are on for these requests, and each checked token pays this cost. With drafts, Qwen4 writes 58 to 59 tokens per second under a JSON schema, against 66 in a forced call with free text ([measured](../technical/performance.md#drafts-with-forced-tool-calls-and-json-output)).
