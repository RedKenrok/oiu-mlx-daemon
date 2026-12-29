# Prepare the attention of the Qwen vision encoder in one kernel

## Why

Each of the 27 blocks computed the same cosine and sine tables twice, rotated the queries and keys with separate operations, transposed them, and padded each head from 72 to 80. On a GPU with tensor units (M5 and newer), MLX then padded again from 80 to 96 and cropped the result, for 16-bit types and images of at least 512 patches.

## The change

- `RotaryTables` holds the cosines and sines, once per encoder call.
- `attentionInputs` splits, rotates, transposes and pads in one Metal kernel. The CPU does the same with operations.
- `attentionWidth` picks a width that MLX has a fused kernel for: 64, 96 or 128 with tensor units, and also 72 and 80 without them.

The encoder is shared by Qwen3-VL, Qwen3.5, Qwen3.8 and Qwen4.

## Checks

- `testVisionAttentionInputsMatchTheOperations` compares the kernel with the operations.
- `testVisionTowerOnTheGPUMatchesPythonReference` compares the whole encoder with the reference of the Python code. The difference is the same as without the patch.
- `testVisionTowerEncodesEachImageAndFrameSeparately` compares an image and a video encoded together with separate calls.
- `testVisionAttentionWidths` checks the widths.

## Results

Qwen4-35B-A3B-oQ4e on the Mac mini (M6, 32 GB), one image per request:

| Image tokens | Encoder, before | Encoder, after | First token, before | First token, after |
|---|---|---|---|---|
| 256 | 0.108 s | 0.088 s | 0.45 s | 0.42 to 0.43 s |
| 1,024 | 0.568 s | 0.497 s | 1.23 to 1.24 s | 1.15 to 1.16 s |
| 1,225 | 0.752 s | 0.672 s | 1.50 to 1.51 s | 1.42 s |

It is not measured on a GPU without tensor units.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
