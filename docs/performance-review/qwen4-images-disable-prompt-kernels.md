# One image turns off the Qwen4 prompt kernels for the rest of the conversation

| | |
| --- | --- |
| Expected impact | Medium for conversations with images |
| Confidence | High on the path, medium on the size |
| Size of the change | Medium |
| Affects | Qwen4 with an image in the conversation |

## Problem

An image makes the text positions differ from the positions in the cache. Later text then uses the position kind `.shifted`. The fast prompt kernels accept only `.cacheOffset`. The kernels for the norms and the rotary, the block scores, the top-k and the block attention are therefore all skipped.

The slower path also writes a score matrix in 32-bit floats. At 100,000 tokens, that is about 0.8 GB per layer (calculated).

## Where

- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/Models/Qwen4Exp.swift:821, 1056, 1075, 1110, 1139, 1160`: all six checks require `case .cacheOffset = position`.
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/Models/Qwen4Exp.swift:2834`: text after an image returns `.shifted`.

## Expected impact

Without the attention kernels, a text prompt of 21,004 tokens takes 15.0 instead of 13.3 s, and one of 31,580 tokens takes 22.4 instead of 20.4 s (measured, `qwen4/prompt-attention-nax`). That these 10 to 13% also apply to conversations with images is an inference.

## Possible solutions

1. **Give the kernels a separate offset for the rotary.** It is the cache offset plus the shift. The index offset stays the cache offset. Read the shift from the GPU once per request, not once per layer.
2. **For the chunk that contains the image**, keep the rotary of MLX and use the other kernels. This is a second, smaller step.

**Risk.** Medium. Mixing up the two offsets gives wrong answers without an error. Test with a shift other than zero against the slower path.

## How to measure

One small image plus 20,000 to 30,000 text tokens, against the same text without the image. Record time and peak memory.

## Related work

The notes of `qwen4/prompt-attention-kernels`, `qwen4/prompt-attention-simdgroup` and `qwen4/prompt-attention-nax` do not mention the limit. The 8-bit cache patch for Qwen4 (`qwen4/8-bit-key-value-cache`) changes the same kernels, so build this work on top of it.
