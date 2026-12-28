# Draft with DFlash 2 checkpoints

## Why

A DFlash 2 checkpoint is a small model that drafts a whole block of tokens at once for one larger model. Meta ships one for Muse Glimmer 1.5. Without this patch, mlx-swift-lm cannot load it.

## The change

The draft model comes from [mlx-swift-lm#909](https://github.com/ml-explore/mlx-swift-lm/pull/909), which adds DFlash 2 for Nanbeige 4.3. `DFlash2.swift` holds the model and `DFlash2Target.swift` holds the protocol that a target model implements. It differs from the pull request in these points:

- It reads the configuration of Meta's checkpoint: a nested `block_size`, `rope_parameters`, and draft layers with a sliding window.
- A finished state is one row behind the target, like the state of the Qwen drafters. So oiu's prompt cache and SSD cache keep it without code of their own.
- The feature rows of rounds that do not draft (rounds with a copied draft) are projected after 64 rows, because they take far more memory than their keys and values.
- `persistentTargetState` leaves out the list of layers that a drafter asks for. That list is part of a request, and a saved cache cannot hold it.
- Copied drafts of `common/mtp-context-copy` work next to the drafts of this model.

The layers are quantised to 4 bits at load. The target verifies every draft, so this can only change how many drafts are accepted.

## Results

[Performance](../../../docs/technical/performance.md#muse-glimmer-with-a-draft-model) has the speed on Muse Glimmer.

## Checks

`DFlash2MuseGlimmerTests` of `muse-glimmer/dflash2-target` runs this model with a tiny target.

## Upstream note

Drop this patch when upstream merges the pull request, and keep only the points above that are still missing.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
