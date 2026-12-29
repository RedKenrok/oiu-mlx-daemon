# Read a prompt of Mistral 5 Nano in one pass

## Why

See [common/states-inside-a-step](../common/states-inside-a-step.md). A new user message in an agent session gives two such places: the end of that message, and the end of the prompt. A first prompt also has the end of the system prompt and the tools.

## The change

The recurrent layers of `NemoChonk` split a step where their cache asks for it. Both the text and the vision version conform to `StatePointModel`. oiu then reads such a prompt in one pass (`Engine.canKeepStatesInsidePart`). A prompt with images still ends a pass at each place.

## Results

An agent session of six requests (`Tests/Fixtures/qwen4-session`) on a Mac mini (M6, 32 GB), with 198 of 512 experts per layer in memory:

- The time to the first token is 22 to 39% shorter in the five requests that needed more than one pass, and the same in the sixth (means of two runs).
- Those five requests read 23 to 38% fewer bytes from the checkpoint.
- Each request reuses as many tokens as without the patch.

## Checks

`keepsTheStateInsideAStep` in `NemoChonkTests` compares the states. `SnapshotsInsidePartTests` in oiu reads a prompt in one pass, and continues it from each snapshot.

## Upstream note

The change depends on [mistral/model](model.md).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
