# Map tables at any offset in the checkpoint

## Why

mlx-swift-lm keeps a lookup table in the checkpoint file only when its bytes start at a multiple of the element size. It copies every other table into a temporary file during the load. The safetensors format does not ask for such offsets. In the oQ4e checkpoint of Qwen4, the header lengths of two files are not padded, so 7.5 GB of the 13.3 GB n-gram table was copied on every load. That cost time, SSD writes and free disk space.

## The change

- `InputOnlyEmbeddingsProviding.looksUpTablesOnCPUOnly` (`FileBackedEmbedding.swift`, `false` by default): a model declares that it reads these tables only through their lookups, which run on the CPU. Apple's CPUs read a value at any address. The GPU does not, so other models keep the copy. The two Qwen4 models declare it.
- `fileBackedArray(like:mapping:offset:)` maps a table that starts between two elements as bytes and views them as the element type. MLX makes that view on the CPU without a copy.
- `FileBackedQuantizedEmbedding.dequantizedRows` reads with `loadUnaligned`.
- `prepareEmbeddingStorage` with the `resident` policy copies such a table to an aligned address, because the GPU reads it from then on.

## Results

Qwen4-35B-A3B oQ4e on a Mac mini (M6, 32 GB), 27 December 2026, four daemon starts with one unload each:

| | Copied | Mapped |
|---|---|---|
| Read from the SSD per load | 28.7 GB | 21.0 GB |
| Written to the SSD per load | 7.5 GB | nothing |
| Weights loaded in | 7.8 to 10.9 s | 4.3 to 4.8 s |
| First answer | 10.2 to 13.9 s | 6.6 to 7.1 s |

The six greedy answers of an agent session were the same in three starts of each build, at the same speed.

## Checks

`Qwen4MoETests.testShardsAtAnyCheckpointOffsetMatchResidentShards` loads 4-bit and 8-bit tables at three offsets that are not a multiple of 4. It checks that they stay in the checkpoint file, and that rows and logits match resident tables bit for bit. `FileBackedEmbeddingTests` checks that other models still copy.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
