# 8-bit activations for the Qwen4 expert products, based on oMLX

Adds `Libraries/MLXLMCommon/Models/Qwen4ExpPromptInt8.swift` and `Tests/MLXLMTests/Qwen4ExpPromptInt8Tests.swift`, and changes `Qwen4Exp.swift` and `Qwen4ExpPromptKernels.swift`. `Qwen4PromptKernels.int8Experts` controls it, and it is not part of `Qwen4PromptKernels.all`.

## Why

oMLX reads Qwen4 prompts 10 to 15% faster with its INT8 prefill. It rounds each token row of the activations to 8-bit integers and multiplies them with the 4-bit weights on the integer path of the tensor units of M5 and newer GPUs.

## The change

On GPUs with tensor units, for a prompt step of at least 128 tokens with 4-bit or 8-bit affine experts in groups of 64, the routed experts run two kernels after the route sort of `qwen4/prompt-expert-kernels`:

- **Rounding.** One threadgroup per token row writes the 8-bit codes (`round(x * 127 / max|x|)`), the row's scale, and the code sum of each group of 64. With `int8GroupScales`, each group of 64 gets its own scale. For 4-bit weights, the codes of each 16-code run are stored in the order in which the product reads the weight nibbles.
- **Expert product.** A threadgroup computes one tile of 32 or 64 routes of one expert. The weight codes go straight into the integer operand of the tensor unit, which gives exact int32 sums per group of 64. Each group then adds `scale * sum + bias * code_sum` in float. The gate and up products run as one paired kernel with the SwiGLU on the accumulators, as in oMLX. The down product runs the same kernel unpaired, on the rounded sorted routes, which oMLX leaves in 16 bits.

The MTP head keeps 16 bits, as in oMLX. The shared expert of Qwen4-35B-A3B-oQ4e is 8-bit in groups of 128, which the kernel does not read, so it stays 16-bit too.

## Checks

`Qwen4ExpPromptInt8Tests` checks that the rounding gives the same codes, scales and sums as MLX, and that both products match a float32 product of the same rounded activations within 2% (gate and up) and 1% (down) of the largest output, for 4-bit and 8-bit experts, with and without staged scales, and with both scale modes. With `QWEN4_INT8_BENCHMARK=1` it times the products at Qwen4's shapes. In oiu, Qwen4-35B-A3B teacher forcing over 4,000 prompt and 128 answer tokens gave a largest answer-token difference of 0.76 against a limit of 1.14, and no top-token changes.

## Results

On the Mac mini (M6, 32 GB), one layer at 2,048 tokens: gate and up 3.25 ms against 4.69 ms in 16 bits, down 2.47 ms against 2.57 ms. A 21,004-token prompt took 12.63 to 12.91 s against 13.27 to 13.35 s, and a 31,580-token prompt 19.33 to 19.44 s against 20.38 to 20.43 s. That is 3 to 6%. It is opt-in (`prefill_bits = 8`), and works together with MLX's own [path for large dense products](../../mlx/int8-large-products-only.md).

## Licence

This patch and this note use the [Apache License, Version 2.0](../../LICENSE-APACHE). They adapt the Metal source of `oq_a8.metal` and `m5_gather_qmm_a8.py` from [oMLX](https://github.com/jundot/omlx), Copyright 2025 oMLX contributors, changed for mlx-swift-lm. The new Swift file carries the same copyright and licence notice and states that it is a modified version, and the test file carries the same attribution for the oMLX tests it follows.
