# 8-bit keys and values in a list of caches

## Why

Some attention layers keep a second cache next to their keys and values, in one `CacheList`. Qwen4 keeps the keys of its indexer there. A server that wants 8-bit keys and values must not convert that second cache, and must not name every model that has one.

## The change

`Libraries/MLXLMCommon/EightBitListCaches.swift` (new):

- `FullPrecisionKVCache`: a protocol without members. A cache type adopts it to say that it stays as it is, and that the attention which uses the list can read an 8-bit cache.
- `quantizeListedKeyValueCaches(_:groupSize:)`: gives the empty `KVCacheSimple` of each such list an 8-bit cache. Lists without a `FullPrecisionKVCache` do not change, because their model may not read 8-bit rows.

## Checks

`EightBitListCacheTests` checks which lists change, and that a filled cache stays 16-bit.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
