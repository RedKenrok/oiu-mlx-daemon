# Every image is decoded and scaled again on every turn

| | |
| --- | --- |
| Expected impact | Medium with many screenshots, none otherwise |
| Confidence | High on the behaviour, the cost is a guess |
| Size of the change | Medium |
| Affects | Conversations with images |

## Problem

The renderer decodes and scales all images of the conversation, one after another. Later, only the images after the reused start of the prompt go to the model. For the earlier images, the renderer needs just the width and the height.

## Where

- `Sources/OIUPrompt/PromptRenderer.swift:294`: `adapted.images.map { try $0.prepareScaled(using: imageSizeRule) }`.
- `Sources/OIUProtocol/InlineImage.swift:221-262, 325-360`: decoding and scaling.
- `ImagePayloadBuilder.materialize`: uses only the images after the reused start.

## Expected impact

A guess is tens of milliseconds per screenshot and turn, plus the memory of the scaled pixels.

## Possible solutions

1. **Remember the scaled size of each image**, keyed by the hash of its bytes and the size rule. Decode the pixels only when the model needs them.
2. **Decode the images in parallel.** This is simpler, but it uses more memory at once and repeats the work.

**Risk.** A corrupt image must still get a 400 before admission. The remembered size must match the real one.

## How to measure

`prepare=` for a conversation with 1, 5 and 10 screenshots.

## Plans

No plan covers this. The Muse Glimmer image plan adds a family that would use the same path.
