# Qwen3.5 shared Gated DeltaNet prompt and decode kernels

Uses the prompt kernels from `qwen4/prompt-gated-delta-net-kernels` and the fused decode kernel from `qwen4/decode-kernels-8-bit`.

## Why

Qwen3.5 and Qwen3.8 use the same Gated DeltaNet architecture as Qwen4, except that their output gate uses SiLU (`z * sigmoid(z)`) instead of sigmoid (`sigmoid(z)`) and their `a_log` parameter stays in float32. Without this patch, every Qwen3.5 and Qwen3.8 Gated DeltaNet layer ran about a dozen separate MLX kernels per decode step and ran the wide-verify recurrence one token slice at a time in a Swift loop to capture rewind checkpoints.

## What

- `Libraries/MLXLMCommon/Models/Qwen4ExpKernels.swift`:
  - Adds a compile-time `SIGMOID_GATE` template parameter (`1` for Qwen4's sigmoid gate, `0` for Qwen3.5/Qwen3.8's SiLU gate) to `gatedDeltaNetSource`.
  - Allows float32 `aLog`, `dtBias`, and `normWeight` via `floatParameters` and casts `dt_bias` and `norm_w` to `T` inside the Metal kernel.
  - Exports `qwen4ExpSupportsGatedDeltaNet` and `qwen4ExpGatedDeltaNet` with `package` visibility.
- `Libraries/MLXLLM/Models/Qwen35.swift` and `Libraries/MLXVLM/Models/Qwen35.swift`:
  - Routes unmasked single-sequence decode and wide MTP verify (`S <= 16`) through `qwen4ExpGatedDeltaNet(..., sigmoidGate: false)`, keeping recurrent state in GPU registers and writing stacked verify checkpoints in one pass.
  - Routes unmasked prompt prefill (`S > 16`, `checkpointAfter == nil`) through the shared `qwen4ExpGatedDeltaNetPrework` and `qwen4ExpGatedDeltaNetNormGate(..., sigmoidGate: false)` kernels from `qwen4/prompt-gated-delta-net-kernels`.
- `Tests/MLXLMTests/Qwen35GatedDeltaNetKernelTests.swift`:
  - Adds `gatedDeltaNetPromptKernelsMatchUnfusedQwen35` and `fusedSiLUGatedDeltaNetDecodeAndVerifyMatchesUnfused` (checking `S = 1`, `S = 4`, and `S = 8` with stacked checkpoints).

## Licence

MIT. See [patches/LICENSE-MIT](../../LICENSE-MIT).
