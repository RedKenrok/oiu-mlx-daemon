# Keep the state of a recurrent layer in the middle of a prompt step

## Why

A recurrent layer cannot go back to an earlier token. So oiu saves its state at places where a later request may continue. Without this patch, the state is only known where a prompt step ends, and each such place needs a step of its own. Every step is a pass through all layers. When the experts of a model are on the SSD, a step of 50 tokens reads about 40% as many of them as a step of 900.

## The change

`MambaCache.keepStates(after:)` takes the numbers of tokens after which the state must be kept. A layer that supports it runs its step through `keepingStates(tokens:step:)`, which splits only this layer at those places. The other layers read all tokens at once. `takeKeptStates()` hands over the copies. Without places, a step runs as it does without this patch.

A model whose recurrent layers all support this conforms to `StatePointModel`.

## Results

See [mistral/states-inside-a-step](../mistral/states-inside-a-step.md), the only model that uses it.

## Checks

`keepsTheStateInsideAStep` in `NemoChonkTests` compares the kept states with those of steps that end at the same places, also when a place lies at the end of a step or in the next one.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
