# Can oiu run models whose experts do not fit in memory?

A mixture-of-experts model splits part of each layer into many small networks, called experts. A router picks a few of them for each token. Expert streaming keeps only some experts in memory and reads the others from the SSD when the router picks them. [Magnitude](https://magnitude.dev) and oMLX both do this.

This investigation collects the measurements that a design for oiu needs. Streaming can become an opt-in setting: it does not have to help every model or every Mac to be useful.

- **The goal is Mistral 5 Nano (95B).** At 4 bits it needs 53 GB without its image encoder, so it cannot fit on the Mac mini (M6, 32 GB).
- **Qwen4-35B-A3B is the test model.** It fits in memory, so every streamed run can be compared with a normal run on the same Mac. oiu also already has its kernels, sessions and correctness checks. It does not need streaming for itself, but streaming could free up to several gigabytes for longer contexts or other programs.

## What is known

oMLX 0.8.9, which is installed on the Mac mini (M6, 32 GB), already streams experts for both models (`omlx/patches/moe_expert_offload.py`, Apache 2.0). So comparing the two models needs no code in oiu.

### The checkpoints

The sizes come from the tensor headers of the oQ4e checkpoints. "All missed" is the amount to read from the SSD for one token if none of its experts are in memory.

| | Qwen4-35B-A3B-oQ4e-mtp | NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp (Mistral 5 Nano) |
| --- | --- | --- |
| Layers with experts | 40 | 28 |
| Experts per layer, picked per token | 256, 8 | 512, 10 |
| Size of one expert | 1.77 MB | 3.34 MB |
| All routed experts, without the MTP head | 18.1 GB | 47.9 GB |
| Language model without routed experts | About 4 GB, plus the n-gram table on the SSD | About 5.4 GB |
| Read per token, all missed | 566 MB | 936 MB |
| Expert format | 4-bit affine, groups of 64 | MXFP4, groups of 32 |
| Support in mlx-swift-lm | Yes | Open pull request [#944](https://github.com/ml-explore/mlx-swift-lm/pull/944) |

The GPU working set of the Mac mini (M6, 32 GB) is 26.8 GB. oMLX plans with 97% of it and keeps 4.3 GB free for prompts, so about 13.6 GB is left for Mistral's experts. That is about 28% of them, without the MTP head and the image encoder. This is a calculation from oMLX's rules on a Mac that runs nothing else. Every open program lowers it.

### Speeds reported by others

| Engine | Model | Mac | Decode (tokens/s) | Prefill (tokens/s) |
| --- | --- | --- | --- | --- |
| [Magnitude 0.3.40](https://magnitude.dev/benchmarks) | Mistral 5 Nano, 2-bit, 30 GB | M2 Pro, 32 GB | 20 | 307 |
| Magnitude 0.3.40 | Mistral 5 Nano, 2-bit, 30 GB | M5 Pro, 48 GB | 54 | 1,063 |
| mlx-swift-lm #944, no streaming | Mistral 5 Nano, oQ4e | M5 Max, 128 GB | 52 to 75 | About 1,000 to 1,600 |

Magnitude used a 4,096-token prompt and draft tokens. Its 2-bit file is about half the size of oQ4e, so it streams much less. Its speeds are therefore not a forecast for oQ4e.

### Expected difficulties

- **Prefill.** A chunk of 2,048 tokens probably uses most experts of every layer. Memory for a third of them then helps little, and each chunk reads most of the model from the SSD again. Larger chunks need fewer passes but more memory.
- **Waiting for the router.** The CPU must know which experts a layer picked before it can read the missing ones. Decode now sends layers to the GPU in groups (`speed/0007`), and a wait in every layer breaks those groups.
- **Draft tokens.** A verify step of several tokens picks more experts than a step of one token. oMLX streams Qwen4 with its MTP head, but refuses the MTP head for Mistral 5 Nano while streaming.
- **Memory.** Mapping the checkpoint file, as for the n-gram table, is probably not enough: the GPU reads experts directly, and Metal may keep a whole mapped tensor in memory. oMLX uses a fixed number of slots per layer and its own file reads instead.
- **Kernels.** The fused Qwen4 kernels expect all experts of a layer in one tensor. With slots, they need slot numbers in place of expert numbers.

## Before each run

- Only one program may hold a model. Check with `pgrep -fl 'oiud|omlx|oiu-compare'` and wait until the other program has exited.
- Record swap (`sysctl vm.swapusage`), the footprint and the SSD reads. When swap grows during a run, compare its numbers with another run before using them.
- Separate a cold file cache from a warm one. macOS keeps recently read experts in free memory, which can make a small expert cache look faster than it is.
- Use only the made-up session in `Tests/Fixtures/qwen4-session/`. Raw output goes into `comparisons/out/expert-streaming/`.

## Steps

### 1. Give Mistral and Qwen4 the same uio task

The speed of both models with streamed experts is in [performance](../technical/performance.md#expert-streaming-with-omlx). What Mistral's answers are worth is still open. A slower model is only useful if it solves tasks that Qwen4 does not.

Run the uio acceptance task (the Go module with two subagents) on both models with oMLX. Two problems can stop the task before it says anything about the model:

- oMLX could not parse a tool call of Mistral, whose arguments held a long shell command. Keep the raw tool call to see whether the model or the parser is wrong.
- oMLX ran out of GPU memory (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) on Qwen4 with the MTP head and the n-gram table on the SSD.

Use a uio build that reserves a twelfth of the window for the next step (uio commit `22f412d` or later). An older build compacts after about 2,000 tokens with this task's settings.

### 2. Record which experts Qwen4 picks

Add a `routes` command to `oiu-compare`. It runs a session on the resident model and writes the picked experts per layer and step. This needs a temporary hook in `Qwen4ExpSparseMoeBlock`, which does not become a patch. A second command replays the file against a simulated cache, without a model. Report:

- The hit rate at 12.5%, 25%, 35% and 50%, for the least recently used rule and for oMLX's rule (a use count that fades).
- The hit rate for steps of 1, 2, 4 and 8 tokens. This shows what draft tokens cost.
- The share of experts that one prompt chunk uses, for chunks of 512, 2,048 and 8,192 tokens.
- How well a layer's experts can be guessed from the previous token or from the layer before. This shows what reading ahead can gain.
- Whether the most used experts stay the same between sessions. If so, a saved list can fill the cache at load.

Compare the simulated hit rate with the measured one. If they differ much, find out why before using the simulation.

### 3. Try a Metal shared event

A wait after every layer costs about 0.1 ms per step. A Metal shared event lets the GPU wait without ending the command buffer. Add it to the `gpu-wait` command of `oiu-compare`, and report the extra time per step. Then update the estimate in [performance](../technical/performance.md#expert-streaming-with-omlx).

### 4. Choose the form

Report the estimated speed of oiu next to the measured speed of oMLX, and what oiu's turn cache would save in a session. The user then chooses between an opt-in setting for the share of experts in memory, and leaving such models to oMLX for now. In the second case, the idea and its numbers move to [feature requests](../feature_request.md).

An implementation plan would first add slots to Qwen4, where a resident run can prove that the output is the same. The expert layer must match bit for bit at the same kernel and chunk size, and the full model must pass the checks in [correctness](../technical/correctness.md). Mistral 5 Nano follows after that. It also needs #944 or its successor, a model family for its template and tool calls, and turn cache support for its recurrent layers.

## Done when

- The steps have results, or the user has chosen without them.
- The numbers and their setup are in [performance](../technical/performance.md).
- The decision and its reason are recorded, either in an implementation plan or in [feature requests](../feature_request.md).
- The temporary hook is gone, and this file is removed.
