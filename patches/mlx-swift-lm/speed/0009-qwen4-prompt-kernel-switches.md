# Runtime switches and Metal 4 helpers for Qwen4 prompt kernels

Applies after `speed/0006`.

## Why

Keeping each fused Qwen4 prompt kernel in its own file and switchable at run time lets users and tests isolate correctness or speed regressions without rebuilding the binary.

## The change

- **`Qwen4PromptKernels` (`OptionSet`).** Defines independent runtime flags `.hyperConnections`, `.experts`, `.expertTiles`, `.gatedDeltaNet`, and `.attention` (all enabled by default), stored behind an `NSLock` via `Qwen4PromptKernels.enabled`.
- **Shared device helpers.** Provides `qwen4ExpTensorUnits` (checking `MTLGPUFamily.metal4` once per process) and `qwen4NAXMMAHeader` for Metal 4 tensor-unit (`tensor_ops`) prompt kernels in `Libraries/MLXLMCommon/Models/Qwen4ExpPromptKernels.swift`.

## Checks

`Qwen4ExpTensorUnitsTests` passes.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
