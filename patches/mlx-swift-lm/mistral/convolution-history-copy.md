# Free the prompt chunk after each recurrent layer of Mistral 5 Nano

## Why

Each of the 32 recurrent layers keeps the last three rows of its input for the next step. The rows were a view of the whole input, so the cache held about 2 MB per token of the last prompt step.

## The change

A prompt step copies the rows with `copyRows` ([common/copy-conv-state-out-of-prompt-chunk](../common/copy-conv-state-out-of-prompt-chunk.md)). The output of the layer depends on that copy. So the copy runs with its own layer, and the input is free before the next layer needs memory.

## Results

A prompt of 19,466 tokens with 8 GB of experts in memory, on a Mac mini (M6, 32 GB):

| Prompt step | Peak footprint before | Peak footprint after |
|---|---|---|
| 512 | 15.5 GB | 14.6 GB |
| 2,048 | 19.5 GB | 15.7 GB |
| 4,096 | 24.5 GB | 17.2 GB |
| 8,192 | out of memory | 17.2 GB |

After the request, the footprint was 14.2 to 21.0 GB before, growing with the step, and is 13.2 GB for every step now.

## Checks

`convolutionHistoryHasItsOwnBuffer` in `NemoChonkTests` fails when the cache holds a view. The other tests of that suite compare the logits with mlx-lm.

## Upstream note

The change depends on [mistral/model](model.md), and would fit in the same pull request.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
