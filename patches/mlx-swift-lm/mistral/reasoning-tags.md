# Split the reasoning of Mistral 5 Nano from its answer

## Why

The model writes its reasoning between `[THINK]` and `[/THINK]`. mlx-swift-lm splits it from the answer only when the model declares these tags.

## The change

The text model and the image model declare them in `reasoningConfig`. A tool call also ends the reasoning. Reasoning cannot be turned off, because the template only offers levels of effort.

## Checks

`declaresItsReasoningTags` in `NemoChonkTests`.

## Upstream note

The change depends on [mistral/model](model.md).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
