# Load Mistral 5 Nano

## Why

mlx-swift-lm cannot load Mistral 5 Nano (`mistral_large5`, 95 billion parameters) yet.

## The change

This is [mlx-swift-lm#944](https://github.com/ml-explore/mlx-swift-lm/pull/944) at commit `902d0ae`, without changes. It adds the model with its recurrent layers (Gated DeltaProduct), its sparse attention, its experts, its image encoder and its MTP head. The text of the pull request has the details.

## Checks

`NemoChonkTests`, `NemoChonkVisionTests` and `NemoChonkPrecisionRegressionTests` come with the pull request.

## Upstream note

Drop this patch when upstream merges the pull request.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
