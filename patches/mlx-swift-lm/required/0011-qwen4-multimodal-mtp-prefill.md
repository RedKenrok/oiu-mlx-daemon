# Emit MTP target streams on Qwen4 multimodal prompts

Applies after `required/0010`.

## Why

`MLXVLM.Qwen4MoE.prepare` ignored `state?[mtpEmitFlagKey]` whenever `input.image != nil || input.video != nil` and returned `state: nil`. That caused `MTPSpeculativeTokenIterator` to miss full-prompt target streams on image turns and drop MTP drafting into passthrough.

## The change

- Adds optional `embeddings: MLXArray? = nil` and `positions: MLXArray? = nil` parameters to `Qwen4ExpModelInner.prefillStreams` (`MLXLMCommon/Models/Qwen4Exp.swift`), slicing both per chunk and on the final chunk to match `ids`.
- Wires `MLXVLM.Qwen4MoE.prepare` to call `model.prefillStreams` (or `model.forward` when `cache.isEmpty`) when `state?[mtpEmitFlagKey] == true` on image or video inputs, returning `qwen4ExpMTPState(state, streams: streams)` alongside the last-token logits.
- Updates the doc comment on `Qwen4MoEMTPDraftModel` and adds `Qwen4MoETests.testImagePromptEmitsMTPStreamsAndSpeculates`.

## Checks

`Qwen4MoETests.testImagePromptEmitsMTPStreamsAndSpeculates` verifies that unchunked and chunked multimodal prefill emit matching logits and full-prompt streams, and that `MTPSpeculativeTokenIterator` speculates on an image turn without dropping into passthrough while matching greedy `TokenIterator` output.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
