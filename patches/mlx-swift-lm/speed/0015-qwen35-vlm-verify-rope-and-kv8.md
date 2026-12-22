# Qwen3.5 VLM compiled verify, 1D RoPE, grouped submit, and `kv_bits = 8`

Applies after `speed/0014`.

## Why

1. **VLM compiled verification and elementwise decode convolution.** `MLXLLM/Models/Qwen35.swift` already compiled short Multi-Token Prediction (MTP, where a small drafter guesses future tokens and the main model checks them in one pass) verification steps (`verifyStep`, `S <= 8`) and used an elementwise convolution during 1-token decode (`fusedDecode`). `MLXVLM/Models/Qwen35.swift` — which serves OptiQ Qwen3.5 and Qwen3.8 checkpoints — ran `verifyStep` eagerly and ran `conv1d` on every decode token.
2. **Grouped layer submission.** Qwen3.5 and Qwen3.8 decode and verify steps waited until the end of the entire layer stack before submitting work to the GPU. Flushing with `asyncEval` every 8 layers (`layersPerSubmit = 8`, matching Qwen4's `speed/0007`) lets the GPU run early layers while the CPU encodes later layers.
3. **Compiled decode and verify with `kv_bits = 8`.** Both `MLXLLM.Qwen35` and `MLXVLM.Qwen35` rejected `QuantizedKVCache` from `decodeStep` and `verifyStep` even though `attentionCacheStep` already runs outside the compiled segments via `attentionWithCacheUpdate`. Falling back to eager layer execution hurt `kv_bits = 8` decode speed.
4. **1D RoPE on equal M-RoPE axes.** Multimodal Rotary Position Embedding (M-RoPE) splits each head into three coordinate axes for text, height, and width. On text-only cold prefill and every decode or verify step, all three axes hold the exact same token positions. Building 3D `positionIds` and `cos`/`sin` tables on every token wasted CPU and GPU work on non-YaRN checkpoints.

## What

- `Libraries/MLXLLM/Models/Qwen35.swift`:
  - Adds `qwen35SupportsCompiledAttentionCache`, allowing unbounded `QuantizedKVCache` (`kv_bits = 8`) in compiled `decodeStep`, `verifyStep`, and `Qwen35DecoderLayer`.
  - Adds grouped layer submission (`layersPerSubmit = 8`, `groupedSubmitMaximumTokens = 16`) in `forward`, `decodeStep`, and `verifyStep`.
- `Libraries/MLXVLM/Models/Qwen35.swift`:
  - Brings `fusedDecode` elementwise convolution, `linearLayerVerifyBody`, `verifySegments`, and compiled `verifyStep` (`maxCompiledVerifyWidth = 8`, with `applyFinalNorm: true` inside `model`) to `MLXVLM`.
  - Adds `Model.supportsCompiledAttentionCache` for unbounded `QuantizedKVCache` in `decodeStep` and `verifyStep`.
  - Adds grouped layer submission (`layersPerSubmit = 8`, `groupedSubmitMaximumTokens = 16`).
  - Adds `fastRope: RoPE?` on non-YaRN checkpoints and threads `ropeOffset: RoPEOffset?` through `LanguageModel`, `Model`, `DecoderLayer`, and `Attention.attend`, using `.scalar(0)` for cold text prefill and `QwenVL.decodeRopeOffset` for decode and verify steps.
- `Libraries/MLXVLM/Models/Qwen35MTP.swift`:
  - Passes `ropeOffset = .scalar(positionOffset)` to `Qwen35Language.DecoderLayer` when `positionDeltas` is `nil`.
- `Tests/MLXLMTests/Qwen35SpeedPatchTests.swift`:
  - Adds `vlmCompiledVerifyMatchesEagerBitwise`, `quantizedKVCacheCompiledDecodeAndVerifyMatchesEager`, and `vlmFast1DRopeMatches3DMRopeOnEqualAxes`.

## Licence

MIT. See [patches/LICENSE-MIT](../../LICENSE-MIT).
