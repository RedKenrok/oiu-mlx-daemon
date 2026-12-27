# Muse Glimmer: direct image prompt preparation

## Why

oiu renders the chat template itself, so it needs a processor that prepares images for tokens it already has. `MuseGlimmerProcessor` could only do this inside `prepare(input:)`, which renders the template again.

## The change

`MuseGlimmerProcessor` conforms to `ImagePromptPreparing` from `common/vlm-on-demand-optiq-vision-and-image-prompt`. The code that expands each `<|patch|>` moves out of `prepare(input:)` into `prepareImages`, and `prepare(input:)` calls it. The token ranges cover only the `<|patch|>` tokens, not the `<|image_start|>` and `<|image_end|>` around them.

## Checks

`make test-vendor` passes, and oiu's `MuseGlimmerTests` checks that its own size rule plans the same number of tokens.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
