# A conversation that waits for its SSD write cannot be found

| | |
| --- | --- |
| Expected impact | Rare, but high when it happens |
| Confidence | High that the lookup misses, medium on how often |
| Size of the change | Small |
| Affects | Requests in a queue, when one request pushes out two or more conversations |

## Problem

When the memory budget is full, older entries move to a waiting list and are written to the SSD after the response. Until then, an entry is neither in the list that the daemon searches nor on the SSD. A request for that conversation reads its whole prompt again, although the cache is still in memory. One entry is written per turn, so with two or more entries a waiting request can run before the write.

## Where

- `Sources/OIUEngine/PromptCache.swift:599-601`: `pending += dropped`.
- `Sources/OIUEngine/PromptCache.swift:982-1012`: `bestInMemoryMatch` searches only `entries`.
- `Sources/OIUEngine/Engine.swift:259-278`: the write after each turn.

## Expected impact

A miss of 30,000 tokens costs about 19 s on Qwen4 and about 130 s on Qwen3.8 (calculated).

## Possible solutions

1. **Search the waiting list too, and move a match back to the entries.** The entry is complete, so nothing has to be computed again. The review found no reason for another solution.

**Risk.** None for the output.

## How to measure

A unit test: store three entries with a budget that drops two, and then ask for one of the dropped ones before the write.

## Plans

No plan covers this. The reports on [branches](branch-copies-whole-conversation.md) and on [the reserved answer](answer-reservation-evicts-conversations.md) make evictions rarer.
