# Keep only some experts in memory

## Why

A mixture-of-experts model uses a few of its experts for each token, but all of them take memory. In Qwen4-35B-A3B, the routed experts are 18.1 GB of about 22 GB. A model whose experts do not fit cannot run at all.

## The change

`ModelConfiguration.expertMemoryBytes` limits the memory for the routed experts. The other experts stay in the checkpoint file, and a step that needs one waits until it is read.

- **Loading** (`ExpertCheckpoint` in `ExpertStreaming.swift`). The loader leaves the expert tensors unread. After the model has prepared its checkpoint, each expert weight that is still an unread tensor gets a small tensor with room for the same number of experts in every layer (the slots). As for the lookup tables, tensors are matched by identity, so a model can rename its checkpoint in any way. When preparation changed an expert tensor, all experts load into memory, and the log says why.
- **Slots** (`ExpertSlots`). A table maps an expert to its slot. The expert that was used the longest ago leaves. Reads run on several threads, because an SSD is much slower with one read at a time.
- **Safety.** The CPU writes into memory that the GPU reads. So the outputs that use the slots are remembered, together with their slots, and a slot changes only after the GPU has finished the outputs that read it. This matters for the last layer of a prompt chunk: the next chunk does not depend on its output.
- **More experts than slots.** A step can use more experts than fit. `rowRuns` splits a few tokens into runs, and `expertGroups` splits the experts of a prompt chunk into groups, first the ones that are already in memory. `outputsByRow` and `outputsByExpert` run a step that way for any model. When some must be read, a group takes half of the slots. The CPU then reads the next group into the other half while the GPU works.
- **Another size.** `ExpertStreaming.resize(slotsPerLayer:)` changes the slots of all layers between steps, one layer at a time. It copies the most recently used experts to a new tensor and puts that into the array that the module holds.
- **All experts in memory.** With a slot for every expert, each expert is read into the slot with its own number (`ExpertSlots.isComplete`). The model then needs no slots and runs as if it did not stream, and it can still shrink later.
- **Same bits.** MLX has two quantized kernels for sorted routes, which round differently, and it chooses by the number of routes per expert. `SwitchLinear.sortedProduct` makes a group follow the choice of the whole step.
- **Errors.** A failed read calls `ExpertStreaming.onReadFailure`. Without a handler, the process ends, because the output would be wrong. After an MLX error, the caller uses `discardPending`, so that the next step does not run what the failed one left behind.

A model takes part with `ExpertStreamingModel`, and each of its expert layers with `ExpertStreamingLayer`. Models without them load all experts and log a warning. [qwen4/expert-streaming](../qwen4/expert-streaming.md) does this for Qwen4, and [mistral/expert-streaming](../mistral/expert-streaming.md) for Mistral 5 Nano. [common/mtp-expert-streaming](mtp-expert-streaming.md) adds the MTP heads of both.

## Results

[Expert streaming](../../../docs/reference/configuration.md#expert-streaming-expert_memory) says what a user gains and pays. Three results shaped the design:

- **The wait for the router costs more than the reads.** Decode of Qwen4 loses about a third as soon as experts are streamed, also when 96% of the used experts are in memory.
- **Longer prompt steps read less.** A step of 2,048 tokens uses almost every expert of a layer, so a prompt of 21,000 tokens takes about half the time with steps of 16,384 tokens.
- **A larger pool of freed buffers gains no speed,** and raises the peak by up to 10 GB. So oiu keeps it at 1 GB.

## Checks

`ExpertStreamingTests` writes a small Qwen4 checkpoint and compares the logits of prompt chunks, single tokens and verify steps with 4, 7, 15 and all 16 experts in memory, also when the number changes between steps. They are the same bit for bit in bfloat16 and float32, with and without the prompt kernels, and with the 8-bit ones. Other tests cover chunks that are queued without waiting, outputs that are discarded after an error, the counts of used experts, the size of the slots, and a checkpoint file that became shorter.

## Upstream note

The change is general, so upstream mlx-swift-lm could take it. The new parameters have defaults, so existing callers do not change.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
