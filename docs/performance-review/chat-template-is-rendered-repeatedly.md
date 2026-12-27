# The chat template is rendered four to five times per request

| | |
| --- | --- |
| Expected impact | Low on an M6, not measured on an M1 |
| Confidence | High on the repeated work, low on the gain |
| Size of the change | Medium |
| Affects | Every request on the segmented path |

## Problem

One request renders the chat template several times: the full prompt, the prompt without the generation prompt, a copy with markers, the part up to the last user message, and the stable start. The first three each cover the whole conversation.

## Where

`Sources/OIUPrompt/PromptRenderer.swift`: every call of `renderPrepared` and `renderText` while one request is prepared.

## Expected impact

All of the preparation takes 0.18 to 0.19 s for 207,555 tokens on the Mac mini (M6, 32 GB) ([measured](../technical/performance.md#turn-cache)). The renders are only a part of this, and that part is not known. The MacBook Air (M1, 8 GB) needs a new measurement.

## Possible solution

**Derive the other positions from one render with markers.** Every cut position must stay the same.

**Risk.** A wrong position changes where the cache is cut, so the checks in [correctness](../technical/correctness.md) apply.

## How to measure

A timer around each render, on a long recorded conversation with many tools.
