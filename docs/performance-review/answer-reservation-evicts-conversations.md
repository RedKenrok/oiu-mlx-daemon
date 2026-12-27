# The longest possible answer is reserved, which pushes other conversations out

| | |
| --- | --- |
| Expected impact | High with a calibrated limit and on Qwen3.8, low on Qwen4 without calibration |
| Confidence | High on the calculation, medium on how often it happens |
| Size of the change | Medium |
| Affects | Clients with a large `max_tokens`, such as uio, with more than one cached conversation |

## Problem

Before each request, the daemon makes room for the prompt plus the longest possible answer. uio sends the full context window as `max_tokens`. Prompt plus answer is then always equal to the window.

The calibrated token limit is only slightly larger than the window. All other conversations together may then hold about 5% of it, so they must leave memory. The write to the SSD happens before the first token of the request. Real answers are usually far shorter than the reserved room.

## Where

- `Sources/OIUServer/RequestCoordinator.swift:273-274`: `min(request.maxTokens ?? model.maxOutputTokens, room)`.
- `Sources/OIUEngine/EngineMemory.swift:358-376`: `plan.newTokens + answerTokens`.
- `Sources/OIUEngine/PromptCache.swift:673-685`: `while held + newTokens > limit`.
- `Sources/OIUEngine/PromptCache.swift:726-735`: `moveOut` writes to the SSD inside the request.
- `Tests/Fixtures/conversations/README.md:42`: uio sends the served window as `max_tokens`.

## Expected impact

- Qwen4 with a calibrated window of 122,880 tokens leaves about 6,500 tokens for all other conversations (calculated).
- Qwen3.8 with a window of 59,392 tokens leaves about 0.3 GB (calculated).
- Each switch between conversations costs one write and one read. For Qwen3.8 at 32,768 tokens, that is about 0.3 s plus 0.4 s (measured).
- A model without the SSD cache loses the conversation (see [the report on Inkling 2](inkling2-has-no-ssd-cache.md)).

## Possible solutions

1. **Reserve a realistic answer.** For example, take the longest recent answer, with a minimum of 4,096 tokens. A longer answer can then reach the GPU limit during decode.
2. **Solution 1 plus a check during decode.** Every few hundred tokens, move old entries out when room runs short. This is safer, but eviction must then work inside a generation.
3. **Write after the response instead of before the prompt.** This shortens the wait, but it does not free memory in time when the need is real.

**Risk.** None for the output. A reservation that is too small can make a long answer fail for lack of memory.

## How to measure

Alternate two conversations of 20,000 tokens, once with `max_tokens` equal to the window and once with 1,000. Compare the time to the first token and count the evictions.

## Plans

No plan covers this. The 8-bit cache for Qwen4 (`kv_bits = 8`) lowers the bytes per token, but the reservation stays. Fix [the branch report](branch-copies-whole-conversation.md) first, because it changes the size of each entry.
