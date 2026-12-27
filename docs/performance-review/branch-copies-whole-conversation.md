# A branch copies the whole conversation instead of the shared start

| | |
| --- | --- |
| Expected impact | High for memory |
| Confidence | High |
| Size of the change | Small |
| Affects | New conversations and subagents that share a start with a cached one, on all models with attention layers |

## Problem

A branch is a new cache entry that continues from the shared start of a cached conversation. It should hold only that start.

1. `branch` copies each layer first and trims it afterwards. The copy is a view with the row count of the long conversation.
2. `trim` lowers only the offset. It does not make the array shorter.
3. The first new tokens fit in the old row count, so the cache writes in place instead of growing.
4. The source entry still owns the memory. MLX therefore copies the full array.
5. The new entry keeps that size for its whole life.

## Where

- `Sources/OIUEngine/PromptCache.swift:368-377`: `let copy = layers[index].copy()`, then `copy.trim(...)`. The drafter does the same at lines 83-88.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/KVCache.swift:501`: `update` allocates only when the new tokens do not fit.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/KVCache.swift:580`: `trim` changes only `offset`.
- `Sources/OIUEngine/PromptCache.swift:940-943`: the memory plan counts only the reused tokens.

## Expected impact

Calculated from the cache sizes in [performance](../technical/performance.md):

| Case | Needed | Allocated |
| --- | --- | --- |
| Qwen4, 1,000 shared tokens, source of 60,000 tokens | 0.02 GB | 1.36 GB |
| Qwen3.8-27B, 1,000 shared tokens, source of 40,000 tokens | 0.07 GB | 2.8 GB |

The budget for older entries on a 32 GB Mac is 2 GB by default, so one branch can push other conversations out. The memory plan does not see the extra size, so a request can pass the check and still exceed the GPU limit.

## Possible solutions

1. **Trim, then copy again.** The second view has exactly the shared length, so the next write takes the growth path and copies only those rows. This needs no vendor patch. The drafter needs the same change.
2. **Add `copy(upTo:)` to the cache types.** This is clearer, but it is one more patch to maintain.

**Risk.** The values do not change. This is cache reuse, so the checks in [correctness](../technical/correctness.md) apply.

## How to measure

A unit test without a model: fill a `KVCacheSimple` with 10,000 rows, branch at 100, append 10 rows, and read the row count. The expected result is 10,000 now and 356 after the fix.

## Plans

No plan covers this. The 8-bit cache for Qwen4 (`kv_bits = 8`) shrinks the waste, but does not remove it.
