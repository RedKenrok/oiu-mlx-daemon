# Public LMOutput.State serialization and MTP continuation API

Applies to `ml-explore/mlx-swift-lm` `main` (`dd9d655b`) on its own. Contains zero model-specific code.

## Why

A server that manages its own turn cache and disk persistence needs public access to `LMOutput.State` array serialization (for VLM M-RoPE `ropeDeltas`), `persistentTargetState(from:)`, `MTPDrafterContinuation`, and an `MTPSpeculativeTokenIterator` initializer that resumes a warm cache and returns the updated drafter continuation when generation finishes.

## The change

- **Public target state helpers.** Makes `LMOutput.State.init(serializedArrays:)`, `serializedArrays()`, `isEmpty`, and `persistentTargetState(from:)` public.
- **Public MTP continuation API.** Makes `MTPDrafterContinuation` public and adds a public `MTPSpeculativeTokenIterator` initializer taking `mainCache`, optional `mainState`, `mtpContinuation`, `blockSizing`, and an `onFinish` callback.

## Checks

`make PATCH_SET=required test` and `MTPSpeculativeTokenIteratorTests` pass.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
