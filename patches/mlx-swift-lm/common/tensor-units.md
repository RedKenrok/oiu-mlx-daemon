# One check for the tensor units of a GPU

## Why

Several kernels and settings need the tensor units of M5 and newer GPUs. They must all give the same answer as MLX, which picks its own kernels by the same rule.

## The change

`Libraries/MLXLMCommon/TensorUnits.swift` (new) holds `TensorUnits.isAvailable`. It reads the architecture name of the GPU as `metal::is_nax_available` in MLX does, and it is public, so a server can check whether a setting such as INT8 prefill can run.

## Checks

`TensorUnitsTests` checks a table of architecture names, including odd ones such as `applegpu_g100s` and `applegpu_g2xs`, against MLX's reading.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
