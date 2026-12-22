# Qwen3.5 fused MLP and attention projections

Applies after `speed/0015`.

## Why

Upstream `mlx-swift-lm` already fused the shared-input projections of Qwen3.5's Gated DeltaNet layers (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`) using `FusedQuantizedLinearProjectionCache`. The same model still ran separate quantized matrix multiplications on identical inputs for:

- `gate_proj` and `up_proj` in dense MLPs and MoE shared experts (`Qwen3NextMLP` and `Qwen35Language.MLP`).
- `q_proj`, `k_proj`, and `v_proj` in full-attention layers (`Qwen35Attention` and `Qwen35Language.Attention`).

Each separate call repeats activation loads and kernel launch overhead.

## What

- `Libraries/MLXLLM/Models/Qwen3Next.swift`:
  - Adds `FusedQuantizedLinearProjectionCache` (`gate_proj + up_proj`) with storage-sharing views and automatic weight-update invalidation to `Qwen3NextMLP`.
- `Libraries/MLXLLM/Models/Qwen35.swift`:
  - Adds `FusedQuantizedLinearProjectionCache` (`q_proj + k_proj + v_proj`) to `Qwen35Attention`.
  - Exposes `fusedProjectionTraceState` and `prepareFusedProjection()` on `Qwen35SparseMoeBlock`, `Qwen35DecoderLayer`, and `Qwen35TextModel.prepare()`, and registers all fused projections in compiled trace state.
- `Libraries/MLXVLM/Models/Qwen35.swift`:
  - Adds `FusedQuantizedLinearProjectionCache` (`q_proj + k_proj + v_proj` and `gate_proj + up_proj`) with `CompiledTraceInvalidating` trace registration to `Qwen35Language.Attention`, `Qwen35Language.MLP`, `Qwen35Language.SparseMoeBlock`, `Qwen35Language.DecoderLayer`, and `Qwen35Language.LanguageModel.prepare()`.
- `Tests/MLXLMTests/Qwen35SpeedPatchTests.swift`:
  - Adds `fusedMLPAndAttentionProjectionsAreBitIdenticalAndInvalidate`, checking bit-identical outputs, preserved parameter keys, and cache invalidation on weight updates.

## What it leaves out

The MTP drafters keep their separate projections. Fusing them gave the same drafts and answers but no speed on the Mac mini (M6, 32 GB) with Qwen3.5-4B, Qwen3.5-9B and Qwen3.8-27B ([performance](../../../docs/technical/performance.md#fused-projections-in-the-qwen35-drafter)).

## Licence

MIT. See [patches/LICENSE-MIT](../../LICENSE-MIT).
