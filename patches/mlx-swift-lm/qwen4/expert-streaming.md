# Stream the experts of Qwen4

## Why

[common/expert-streaming](../common/expert-streaming.md) keeps only some experts of a model in memory. The model must tell where its experts are, and wait for the router before it uses them.

## The change

- `Qwen4ExpModel` and `Qwen4MoE` list their expert layers (`ExpertStreamingModel`). The MTP head is a model of its own, and [qwen4/mtp-expert-streaming](mtp-expert-streaming.md) lists its layers.
- **Decode and verify steps.** A layer runs as one compiled trace, and a trace cannot wait. With streamed experts, the trace ends after the router. The CPU then reads the picks and the missing experts, and passes slot numbers to the same decode kernel (`qwen4ExpMoEDecode`), which only sees a smaller tensor. Layers no longer go to the GPU in groups of 8, because each one waits.
- **Prompt chunks.** The CPU sorts the routes by group and slot. Each group of experts runs in the same prompt kernels as a whole chunk, and the outputs are put together before the combine step. The number of routes and experts of the whole chunk chooses the kernels, so a group never runs in another one.

With all experts in memory, nothing changes: the traces and the kernels are the same. The traces are built again when the last expert comes into memory or the first one leaves (`fusionState`).

## Results

With half of the experts in memory, the footprint is about 8 GB smaller. Decode is about a third slower, and long prompts take 1.3 to 1.4 times as long. With the MTP head, one draft per step (`mtp_drafts = 1`) is still the best, because a rejected draft also reads experts.

## Checks

`ExpertStreamingTests`, as described in [common/expert-streaming](../common/expert-streaming.md). On the full model, the logits with a quarter of the experts in memory are the same bit for bit as with all of them.

## Upstream note

The change depends on the Qwen4 kernels of the patches above it.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
