# Find the top-k without sorting the vocabulary

## Why

A request that samples with `top_p` and `top_k` sorted all 248,320 scores twice per row: once for top-p, and once for top-k, because MLX runs a partition on the GPU as a full sort. Qwen's own settings use both. Each row of a verify step and each draft paid this, to keep at most 20 tokens.

## The change

`TopPSampler` (`Evaluate.swift`) splits the vocabulary into blocks of 512 tokens and takes the maximum of each. A token among the `top_k` best can only be in one of the `top_k` blocks with the highest maximum, so only those blocks are sorted. `top_p` and `min_p` then apply to the `top_k` tokens that are left. `sample` draws from these tokens only, so a fixed `seed` gives another answer than without the patch.

Without `top_k`, or when it is not smaller than the number of blocks, the sampler works as before.

## Results

One call of the sampler on made-up scores for 248,320 tokens, on the Mac mini (M6, 32 GB) (`oiu-compare sampler`, median of 60):

| Rows | Before | After |
|---|---|---|
| 1 | 1.12 ms | 0.56 ms |
| 2 | 1.39 ms | 0.28 ms |
| 8 | 7.45 ms | 0.50 ms |
| 16 | 16.59 ms | 0.89 ms |

A whole model step with `top_k` takes 8 to 11% less time on Qwen4-35B-A3B, and 5 to 23% less on Qwen3.5-4B. Wide copy steps gain the most.

## Checks

`SampleTests.testTopKOfLargeVocabularyMatchesFullSort` compares the distribution with a sort of every token. It covers several `top_p` and `min_p` values, a vocabulary that is not a multiple of 512, best tokens at both ends, and a row with fewer allowed tokens than `top_k`.

## Upstream note

The change is general, so upstream mlx-swift-lm could take it.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
