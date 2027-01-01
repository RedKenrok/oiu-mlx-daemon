# Draft with DFlash 2 checkpoints

## Why

A DFlash 2 checkpoint is a small model that drafts a whole block of tokens at once for one larger model. Meta ships one for Muse Glimmer 1.5. Without this patch, mlx-swift-lm cannot load it.

## The change

The draft model comes from [mlx-swift-lm#909](https://github.com/ml-explore/mlx-swift-lm/pull/909), which adds DFlash 2 for Nanbeige 4.3. `DFlash2.swift` holds the model and `DFlash2Target.swift` holds the protocol that a target model implements. It differs from the pull request in these points:

- It reads the configuration of Meta's checkpoint: a nested `block_size`, `rope_parameters`, and draft layers with a sliding window.
- A finished state is one row behind the target, like the state of the Qwen drafters. So oiu's prompt cache and disk cache can keep it.
- `DFlash2ContextCache` keeps only the rows that a layer with a sliding window reads, plus a few rows to go back: at least 64 when its buffer is rebuilt. The pull request keeps every row, which costs 20 KB per token with Meta's checkpoint. A copy of the cache holds the window alone.
- The feature rows of rounds that do not draft (rounds with a copied draft) are projected after 64 rows, because they take far more memory than their keys and values.
- `persistentTargetState` leaves out the list of layers that a drafter asks for. That list is part of a request, and a saved cache cannot hold it.
- Copied drafts of `common/mtp-context-copy` work next to the drafts of this model. A copy may fill the whole block, also when the last rounds drafted fewer tokens.

The layers are quantised to 4 bits at load. The target verifies every draft, so this can only change how many drafts are accepted.

## Results

On Muse Glimmer 1.5, prose is 1.4 to 2.4 times as fast as without drafts, and a file edit about 6 times. The whole block of 15 tokens is the best limit, because each step chooses how many of them it checks.

## Checks

`DFlash2Tests` holds the tests of the pull request that need no target: the names of the weights, the configuration, the convolution, the candidate scores, the walk through them and the quantisation. `DFlash2ContextCacheTests` checks that the cache always holds the complete window in order, with a bounded buffer, and covers going back, copying and restoring. `DFlash2MuseGlimmerTests` of `muse-glimmer/dflash2-target` runs this model with a tiny target, in place of the tests with Nanbeige.

## Upstream note

Drop this patch when upstream merges the pull request, and keep only the points above that are still missing.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
