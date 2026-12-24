# The chat template is rendered four to five times per request

| | |
| --- | --- |
| Expected impact | Medium |
| Confidence | High on the repeated work, medium on the gain |
| Size of the change | Small to medium |
| Affects | Every request on the segmented path |

## Problem

One request renders the chat template several times: the full prompt, the prompt without the generation prompt, a copy with markers, the part up to the last user message, and the stable start. The first three each cover the whole conversation.

Two further costs come on top. The render with markers prepares the messages and tool schemas again. The segmenter also builds eight variants of every string, including two JSON encodings, before it tries the first one. The first variant usually matches.

## Where

- `Sources/OIUPrompt/PromptRenderer.swift:185, 187, 201, 365, 381`: the renders.
- `Sources/OIUPrompt/PromptRenderer.swift:479`: the second preparation.
- `Sources/OIUPrompt/PromptSegmenter.swift:248-273`: `dataCandidates` builds all variants at once.

## Expected impact

On the MacBook Air (M1, 8 GB), 117,193 tokens take 1.8 s to prepare, mostly in the chat template (measured). Removing half of the renders could save up to about half of that part (guess).

## Possible solutions

1. **Build the variants one at a time**, with the original text first. The order must stay the same.
2. **Pass the prepared context to the render with markers.** This removes the double conversion.
3. **Derive the other positions from one render with markers.** This gains the most, but every cut position must stay the same.

**Risk.** Low for 1 and 2. A wrong position in 3 changes where the cache is cut, so the checks in [correctness](../technical/correctness.md) apply.

## How to measure

A timer around each render, on a long recorded conversation with many tools.

## Plans

No plan covers this.
