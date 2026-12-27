# The Qwen4 tokenizer cache is read with a slow decoder

| | |
| --- | --- |
| Expected impact | Low, at most about 0.7 s after a load |
| Confidence | High on the mechanism, medium on the size |
| Size of the change | Small |
| Affects | Each load of Qwen4 |

## Problem

oiu stores the converted Qwen4 tokenizer on disk, so it does not have to convert it again. It reads this file with `JSONDecoder` into the `Config` type of swift-transformers.

`Config` tries null, integer, float and boolean before it tries a string. Every wrong attempt throws an error and catches it. The file holds the vocabulary and every merge pair, so this happens for several hundred thousand values. swift-transformers itself reads `tokenizer.json` with yyjson, which is faster.

## Where

- `Sources/OIUPrompt/TiktokenTokenizer.swift:272`: `JSONDecoder().decode(Config.self, from: cachedBytes)`.
- `.build/checkouts/swift-transformers/Sources/Hub/Config.swift:669-714`: the order of the attempts.
- `Sources/OIUEngine/ModelHost.swift:235, 308-329`: the tokenizer is dropped with the model.

## Expected impact

The tokenizer takes about 0.7 s, before a model load of about 9 to 10 s ([measured](../technical/performance.md#loading-and-unloading-qwen4)). How much of this is the decoder is not known.

## Possible solutions

1. **Read the cache with `HubApi.configuration(fileURL:)`**, which uses yyjson. This is a small change.
2. **Store a compact binary file** with the vocabulary and the ranks. This is probably faster still, but the format needs a version number.

**Risk.** The bytes of each vocabulary entry must stay the same. `TiktokenTokenizerTests` compares the tokens.

## How to measure

`TiktokenTokenizerTests` already prints the `cold=` and `cached=` times.

## Related work

The feature request [Loading the tokenizer and the model at the same time](../feature_request.md#loading-the-tokenizer-and-the-model-at-the-same-time) hides this time behind the model load. It does not make the load cheaper. If the load becomes short enough, that request may not be needed.
