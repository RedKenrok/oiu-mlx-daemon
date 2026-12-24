# Requests are prepared at background priority

| | |
| --- | --- |
| Expected impact | High |
| Confidence | High on the code path, not measured |
| Size of the change | Small |
| Affects | Every request that arrives while nothing generates |

## Problem

The process has background priority while no generation runs. macOS then prefers the slower efficiency cores and slows disk access. The priority returns to normal only when the scheduler admits the request.

Before that moment, the daemon has already parsed the request, loaded the tokenizer, rendered the chat template and tokenised the prompt. An agent sends one request at a time, so all of this work runs at background priority on almost every turn.

The end has the same problem. The slot is released before the last frames of the response are sent. The cache writes at shutdown also run in the background, although they have a deadline.

## Where

- `Sources/OIUServer/IdleMonitor.swift:79`: `setpriority(PRIO_DARWIN_PROCESS, 0, background ? PRIO_DARWIN_BG : 0)`.
- `Sources/OIUServer/RequestCoordinator.swift:236-270`: parsing, tokenizer load and rendering come before `slot.claim(reservation)`.
- `Sources/OIUServer/RequestCoordinator.swift:57-66`: `claim` restores the priority.
- `Sources/OIUServer/ServerRouting.swift:584`: `response.finish` runs after the release.
- `Sources/OIUServer/Server.swift:509`: `finishStop` writes the caches.

## Expected impact

A guess is that preparation becomes 2 to 3 times faster. This would affect the 0.55 to 0.61 s for a 112,915-token request and the 4.7 s load of the Qwen4 tokenizer.

## Possible solutions

1. **Claim the priority when a generating request arrives, and release it after the last frame.** Keep this claim separate from the idle clock. A refused request then raises the priority for a moment, which does no harm.
2. **Wait a few seconds before returning to background priority.** A loop of tool calls then does not switch on every turn. This combines well with 1.
3. **Stay at normal priority during `finishStop`.** More caches then reach the SSD before the deadline.

**Risk.** None for the model output.

## How to measure

Compare `prepare=` for the same long request with the controller on and off, on a Mac that is otherwise idle.

## Plans

No plan covers this. [Architecture](../technical/architecture.md) describes the background priority as intended, but does not mention this cost.
