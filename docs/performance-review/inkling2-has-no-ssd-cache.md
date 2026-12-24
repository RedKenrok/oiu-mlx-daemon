# Inkling 2 loses every conversation that leaves memory

| | |
| --- | --- |
| Expected impact | High for Inkling 2 |
| Confidence | High that it happens, medium on the effort |
| Size of the change | Large |
| Affects | Inkling 2 only |

## Problem

Each layer of Inkling 2 holds attention keys and convolution states in one `CacheList`. The SSD cache stores a layer either in blocks of tokens or whole in a point file. It cannot split one layer over both, so it turns itself off for this model.

An idle unload, a model switch, a memory warning or an eviction then drops the conversation. The next request reads the whole prompt again.

## Where

- `Sources/OIUEngine/DiskCache.swift:263-268`: `supports` refuses a `CacheList` that needs snapshots.
- `Sources/OIUEngine/EngineLoading.swift:479-482`: "the SSD cache cannot store the cache layers of this model, so it is off".
- `Sources/OIUEngine/PromptCache.swift:151-172`: snapshots in memory already split such a layer into its two kinds of parts.

## Expected impact

Calculated at the measured 960 tokens per second: 21,000 tokens take about 22 s and 60,000 tokens take about 62 s. The first request after `model_idle_seconds` (300 by default) always pays this. Qwen4 resumes 7,239 tokens from the SSD in 1.2 s (measured).

## Possible solutions

1. **Store such a layer in both places.** The parts that can be cut go into blocks, and the convolution states go into the point file. The file keys need the index of the part, and the cache format needs a new version.
2. **Store the whole layer in the point file.** This is simpler, but every point then repeats the full attention cache.

**Risk.** Parts that are joined in the wrong way give wrong answers. The SSD cases of `PromptCacheCorrectnessTests` must cover Inkling 2. It is not known whether every convolution cache type can restore itself.

## How to measure

Time to the first token of turn 3 after `oiu unload`, before and after the change.

## Plans

[Architecture](../technical/architecture.md) documents the limit, but no plan or feature request removes it.
