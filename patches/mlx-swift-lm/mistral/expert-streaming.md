# Stream the experts of Mistral 5 Nano

## Why

At 4 bits, the language model takes 53 GB, and 48 GB of that are routed experts. A Mac with 32 GB can only run it with some of them in memory.

## The change

- The language model lists its 28 expert layers (`ExpertStreamingModel`). The MTP head is a model of its own, and [mistral/mtp-expert-streaming](mtp-expert-streaming.md) lists its layer.
- A few tokens go through `ExpertSlots.outputsByRow`, and a prompt chunk through `ExpertSlots.outputsByExpert`, as for [Qwen4](../qwen4/expert-streaming.md). The layers of this model are not compiled as one trace, so no trace has to end at the router.
- With all experts in memory, the code runs as before.

## Checks

`NemoChonkExpertStreamingTests` writes a small checkpoint and compares the logits of prompt chunks, single tokens and short steps with 4, 7, 15 and all 16 experts in memory, also after a change of that number. They are the same bit for bit, in bfloat16 with MXFP4 experts and in float32.

The expert matrices of the test are 64 wide. MLX's product for sorted routes with MXFP4 weights (`fp_gather_qmm_rhs_nax`, for GPUs with neural accelerators) reads one scale past the end of a matrix whose width is not a multiple of 64. What lies there can turn the output into NaN, with or without streaming. The matrices of Mistral 5 Nano are 768 and 4,096 wide, so the model does not meet this error. MLX's `main` branch no longer has it.

## Upstream note

The change depends on [mistral/model](model.md) and [common/expert-streaming](../common/expert-streaming.md).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
