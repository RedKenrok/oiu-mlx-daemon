# Use the Gated DeltaNet prompt kernels for Qwen4

## Why

The kernels of `common/gated-delta-net-prompt-kernels` replace about ten passes over a prompt step in each Gated DeltaNet layer.

## The change

`Qwen4ExpGatedDeltaNet` in `Qwen4Exp.swift` runs them for a prompt step of one sequence without a mask, when `Qwen4PromptKernels.gatedDeltaNet` is on.

## Checks

- With Qwen4-35B-A3B-oQ4e-mtp, the greedy answers to prompts of 1,213, 22,888, 23,108 and 33,093 tokens were the same, byte for byte, as without the patch.
- `PromptCacheCorrectnessTests` gives the same numbers as without the patch.

## Results

`common/gated-delta-net-prompt-kernels` holds the measurements.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
