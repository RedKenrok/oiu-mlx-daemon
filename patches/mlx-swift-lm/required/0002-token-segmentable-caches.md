# Mark caches that can be stored in token ranges

Applies after `required/0004`.

## Why

oiu's SSD cache splits attention caches into fixed-size token blocks and joins them on load. It needs a reliable way to tell which cache layers store one row per token on the second-to-last axis, including private caches inside `CacheList` and `QuantizedKVCache`.

## The change

- **`TokenSegmentableKVCache` (new).** Declares `var isTokenSegmentable: Bool { get }` for caches whose `state` arrays align one row per token along axis `-2` and restore from joined slices at any length.
- **Conformances.** `KVCacheSimple` (exact type only), `QuantizedKVCache` (exact type only), `CacheList` (when every child is segmentable), and `Qwen4ExpIndexerKeyCache` (re-pooling blocks on restore) conform to `TokenSegmentableKVCache`.
- **`QuantizedKVCache.restore` offset fix.** Derives `cache.offset = first.dim(2)` when restoring non-empty joined state so joined segments keep their full token length instead of the first block's offset.

## Checks

`TokenSegmentableKVCacheTests` (including `testQuantizedCutAndJoinRestoresTheSameState`) and `Qwen4ExpTests.testTokenSegmentsJoinToTheSameCache` pass.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
