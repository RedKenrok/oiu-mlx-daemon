# Pass the causal mask of Qwen3.5 and Qwen3.8 by name

## Why

The vision versions of Qwen3.5 and Qwen3.8 build the causal mask of a prompt step as an array, with one value for every query and every cached token. MLX's attention kernel then reads that array. The kernel can also derive the mask from the position of a token, which is faster.

## The change

`Qwen35Language` in `Libraries/MLXVLM/Models/Qwen35.swift` and its MTP drafter pass the `ScaledDotProductAttentionMaskMode` that the cache asks for. That is `.causal` for a normal cache. A cache that needs an array, such as one with padding, still gets it. The text version in `MLXLLM` already does this.

## Results

Mac mini (M6, 32 GB), one prompt of 20,291 tokens of source code, with MTP:

| Model | `int8_prefill` | Array mask | Named mask |
|---|---|---|---|
| Qwen3.8-27B | off | 74.6 s | 71.1 s |
| Qwen3.8-27B | on | 57.1 s | 56.4 s |
| Qwen3.5-9B | off | 23.2 s | 22.5 s |
| Qwen3.5-9B | on | 17.1 s | 16.4 s |

## Checks

Teacher forcing on Qwen3.5-9B (4,000 and 24,000 tokens) and Qwen3.8-27B (4,000 tokens), with prompt steps of 512 and 2,048 and answer steps of 1 and 2 tokens, gives exactly the same numbers as the array mask.

`Qwen35SpeedPatchTests.symbolicCausalMaskMatchesArrayMask` compares both kinds of mask for a short and a long step on top of cached tokens.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
