# MLX frees all pooled buffers after every prompt chunk

| | |
| --- | --- |
| Expected impact | Low, at most about 2% of prefill |
| Confidence | Medium |
| Size of the change | Small |
| Affects | Long prompts on all models |

## Problem

MLX keeps freed GPU buffers in a pool for reuse. After every prompt chunk, mlx-swift-lm empties this pool. The next chunk needs almost the same sizes and creates the buffers again. Each new or freed buffer also updates the list of memory that must stay resident.

The pool is emptied so that outgrown cache buffers do not pile up. oiu already sets a limit on the size of the pool.

## Where

- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/PrefillParameters.swift:168`: `Memory.clearCache()` in `forEachChunk`.
- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/allocator.cpp` and `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/resident.cpp`: the work per buffer.
- `Sources/OIUEngine/EngineMemory.swift`, `computeBufferCacheLimit`: the limit of oiu.

## Expected impact

Upstream [pull request 5221](https://github.com/ml-explore/mlx/pull/5221) avoids 17,600 allocations on Qwen4 on a Mac mini (M6, 32 GB), and a prompt of 4,096 tokens is 4.1% faster. With that change, 8,511 allocations remain, which would be about 66 ms of 3.3 s (calculated). Only a part of these come from the clearing.

## Possible solutions

1. **Make the clearing optional**, and skip it while the limit of oiu is active. Memory can then rise by up to that limit during a long prompt.
2. **Clear only above a threshold, or every few chunks.** This is safer near the memory limit.
3. **Update the resident list once per clearing** instead of once per buffer. This change belongs in MLX.

**Risk.** None for the output. Calibrated windows must be measured again, because the peak memory can change.

## How to measure

Count the new buffers per chunk. Time the prompts of 21,004 and 31,580 tokens with and without the clearing, and record peak memory.

## Related work

`patches/mlx/reuse-buffers-beside-file-backed-tables` already keeps buffers inside a step. This report is about the time between chunks.
