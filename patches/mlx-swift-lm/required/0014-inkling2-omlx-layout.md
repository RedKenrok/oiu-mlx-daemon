# Load Inkling 2 checkpoints in oMLX's layout

Applies after `required/0013`. Adds `Libraries/MLXVLM/Models/Inkling2FusedCheckpoint.swift`, and changes `Inkling2.swift`, `Inkling2Checkpoint.swift` and `Tests/MLXLMTests/Inkling2Tests.swift`.

## Why

mlx-swift-lm reads Inkling 2 in Thinking Machines' original layout and in the converted layout. oMLX's quantizer (oQ) writes a third one. It stacks the projections of a layer into one tensor and uses its own names, such as `model.layers.N.attn.in_proj`, `mlp.experts.w13` and `loop_message.query`. Loading `Inkling-2-Mini-oQ4e-mtp` then failed with `keyNotFound` for `language_model.embed_tokens.weight`. `loadModelContainer` tried the text models next and reported only their `unsupportedModelType`, which hid the cause.

## The change

`Inkling2.prepareCheckpoint` passes the checkpoint through `Inkling2FusedCheckpoint.converting`, which leaves other layouts unchanged:

- **Stacked projections.** Sliding layers hold q, k, v, r, gate and sink in one `in_proj`. Full layers hold q, r, gate and sink in `q_proj`, and k and v each with the convolution taps of their input. The converter splits them by rows. MLX quantizes in groups within a row, so the split loses nothing. Each part gets the quantization setting of the whole.
- **Message gates.** `loop_down` and `loop_gain_forget` hold the gates of the query, key, value and MLP inputs. The converter splits them per gate, and separates the gain from the forget gate.
- **Message queries.** The queries of the 12 loop layers become one stacked `message_input.query`.
- **Names.** The other tensors only change their name. The new names have no `model.` scope, because the loader looks up the quantization of a layer by its module path.

A tensor with a wrong number of rows, or a missing message query, gives an `invalidConfiguration` error that names the tensor. `Inkling2Checkpoint.namespacesBesideHead` also lists oMLX's names, so the DSpark draft reads only the vocabulary head it needs.

## Checks

- The tests in `Inkling2Tests` write a small model in oMLX's layout, load it, and compare its logits with the source model.
- On the Mac mini (M6, 32 GB), `Inkling-2-Mini-oQ4e-mtp` loads in 2.3 to 4.6 s. `comparisons/compare_vlm.py score` compares three image answers with oMLX ([correctness](../../../docs/technical/correctness.md#images)).

## Licence

This patch and this note use the [Apache License, Version 2.0](../../LICENSE-APACHE). The tensor names and row orders follow the Inkling 2 layout of [oMLX](https://github.com/jundot/omlx), Copyright 2025 oMLX contributors, changed for mlx-swift-lm. The new Swift file carries the same attribution.
