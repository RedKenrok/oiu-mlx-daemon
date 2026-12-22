# Send the layers of a Qwen4 decode step to the GPU in groups

Applies after patch 0006. It only needs the 16-row decode kernels of patch 0004, for the size of a step.

## Why

A decode or verify step builds its graph on the CPU before the GPU runs it. The n-gram lookup in layer 2 reads its rows back to the CPU, so the GPU then waits about 2 ms per step while the CPU builds the other layers.

## The change

In a step of at most 16 tokens, `Qwen4ExpModel.forward` calls `asyncEval` after every 8 layers. The GPU runs each group while the CPU builds the next one. Prompt steps are larger, and their own GPU work already hides the time it takes to build them. The operations are the same, so the answers do not change.

## Results

On the Mac mini (M6, 32 GB), groups of 6 to 10 layers made decode about 3% faster, and groups of 4 a little less. With groups of 8, a story went from 51.6 to 52.6 tokens per second to 53.8 to 54.4, and a file edit with copies from 117.1 to 119.1 to 119.5 to 121.7. The answers and the draft counts were identical with and without the groups.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
