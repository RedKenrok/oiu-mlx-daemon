# The SSD cache deletes the stable start after a resume

| | |
| --- | --- |
| Expected impact | Medium, low for uio |
| Confidence | High |
| Size of the change | Small |
| Affects | Qwen4, Qwen3.5 and Qwen3.8 with a long system prompt or many tools |

## Problem

The stable start is the part of a prompt that new conversations share: the system prompt and the tools. The SSD cache keeps a point there, so a new conversation can start from it.

1. After a restart, oiu loads a conversation at its end only. The entry in memory has no snapshot at the stable start.
2. One turn later, the entry is written again and replaces the older record.
3. The older record releases its points. The point at the stable start is deleted when no other conversation uses it.
4. The attention blocks stay, but a model with recurrent layers cannot continue without a point.

A new conversation or subagent then reads the system prompt and the tools again.

## Where

- `Sources/OIUEngine/DiskCache.swift:723`: `load` restores the point at `length` only.
- `Sources/OIUEngine/DiskCache.swift:417-425`: `write` stores only the snapshots that the entry holds.
- `Sources/OIUEngine/DiskCache.swift:577-598`: the older record is removed with its points.
- `Sources/OIUEngine/DiskCacheIndex.swift:270-284`: a point without references is deleted.

## Expected impact

For 15,000 tokens of system prompt and tools, the loss is about 10 s on Qwen4 and about 65 s on Qwen3.8 (calculated from measured prompt speeds). uio has a short system message and one tool, so it loses little.

## Possible solutions

1. **Carry the earlier points over** when a record replaces one that it continues. The files exist already, so this costs only rows in the index.
2. **Load the point at the stable start together with the end.** New conversations can then start from memory too. This costs one more read and the memory of one point.

**Risk.** None for the output. The identifier of a point depends on its tokens.

## How to measure

A unit test without a model: write snapshots at 2 and 10, load at 10, extend to 14, write, and check that 2 can still be resumed.

## Plans

No plan covers this.
