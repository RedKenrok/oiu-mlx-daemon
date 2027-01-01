# Store the index keys of Mistral 5 Nano in token ranges

## Why

oiu's disk cache cuts attention caches into blocks of tokens. It can only cut a cache that declares `TokenSegmentableKVCache` ([common/token-segmentable-caches](../common/token-segmentable-caches.md)).

## The change

The cache of the index keys, which the sparse attention searches, declares it. It holds one row per token.

## Checks

`NemoChonkExpertStreamingTests` cuts a cache into two ranges, joins them, and compares the next logits.

## Upstream note

The change depends on [mistral/model](model.md).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
