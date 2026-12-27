# Qwen3.5 shared Gated DeltaNet prompt and decode kernels

Uses the prompt kernels from `common/gated-delta-net-prompt-kernels` and the fused decode kernel from `qwen4/decode-kernels-8-bit`.

## Why

Qwen3.5 and Qwen3.8 use the same Gated DeltaNet architecture as Qwen4, except that their output gate uses SiLU (`z * sigmoid(z)`) instead of sigmoid (`sigmoid(z)`) and their `a_log` parameter stays in float32. Without this patch, every Qwen3.5 and Qwen3.8 Gated DeltaNet layer ran about a dozen separate MLX kernels per decode step and ran the wide-verify recurrence one token slice at a time in a Swift loop to capture rewind checkpoints.

## What

- `Libraries/MLXLMCommon/Models/Qwen4ExpKernels.swift`:
  - Adds a compile-time `SIGMOID_GATE` template parameter (`1` for Qwen4's sigmoid gate, `0` for Qwen3.5/Qwen3.8's SiLU gate) to `gatedDeltaNetSource`.
  - Allows float32 `aLog`, `dtBias`, and `normWeight` via `floatParameters` and casts `dt_bias` and `norm_w` to `T` inside the Metal kernel.
- `Libraries/MLXLMCommon/GatedDeltaNetStep.swift` (new):
  - `supportsGatedDeltaNetStep` and `gatedDeltaNetStep` call that decode kernel under a name that is not tied to Qwen4. The upstream functions keep their names, so that an update of mlx-swift-lm stays easy.
- `Libraries/MLXLLM/Models/Qwen35.swift` and `Libraries/MLXVLM/Models/Qwen35.swift`:
  - Routes unmasked single-sequence decode and wide MTP verify (`S <= 16`) through `gatedDeltaNetStep(..., sigmoidGate: false)`, keeping recurrent state in GPU registers and writing stacked verify checkpoints in one pass.
  - Routes unmasked prompt prefill (`S > 16`, `checkpointAfter == nil`) through the shared `gatedDeltaNetPromptPrework` and `gatedDeltaNetPromptNormGate(..., sigmoidGate: false)` kernels from `common/gated-delta-net-prompt-kernels`.
- `Tests/MLXLMTests/Qwen35GatedDeltaNetKernelTests.swift`:
  - Adds `gatedDeltaNetPromptKernelsMatchUnfusedQwen35` and `fusedSiLUGatedDeltaNetDecodeAndVerifyMatchesUnfused` (checking `S = 1`, `S = 4`, and `S = 8` with stacked checkpoints).

## Licence

MIT. See [patches/LICENSE-MIT](../../LICENSE-MIT).
