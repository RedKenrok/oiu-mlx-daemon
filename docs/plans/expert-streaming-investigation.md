# Can oiu run models whose experts do not fit in memory?

A mixture-of-experts model splits part of each layer into many small networks, called experts. A router picks a few of them for each token. Expert streaming keeps only some experts in memory and reads the others from the SSD when the router picks them. [Magnitude](https://magnitude.dev) and oMLX both do this.

This investigation ends in measurements and a decision. It does not add the feature to oiu.

- **The goal is Mistral 5 Nano (95B).** At 4 bits it needs 53 GB without its image encoder, so it cannot fit on the Mac mini (M6, 32 GB).
- **Qwen4-35B-A3B is the test model.** It fits in memory, so every streamed run can be compared with a normal run on the same Mac. oiu also already has its kernels, sessions and correctness checks. It does not need streaming for itself, but streaming could free up to several gigabytes for longer contexts or other programs.

## What is known

oMLX 0.8.9, which is installed on the Mac mini (M6, 32 GB), already streams experts for both models (`omlx/patches/moe_expert_offload.py`, Apache 2.0). So the first two steps need no code in oiu.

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
- Record swap (`sysctl vm.swapusage`), the footprint and the SSD reads. A run in which swap grows does not count.
- Separate a cold file cache from a warm one. macOS keeps recently read experts in free memory, which can make a small expert cache look faster than it is.
- Use only the made-up session in `Tests/Fixtures/qwen4-session/`. Raw output goes into `comparisons/out/expert-streaming/`.

## Steps

### 1. Stream Qwen4 with oMLX

Send the six requests of `Tests/Fixtures/qwen4-session/` in order with `comparisons/stream-time.sh`, and one cold prompt of about 21,000 tokens from `comparisons/source-prompt.sh`. For decode, prefill, the second turn and the footprint, `OMLX_MODEL_SETTINGS='{"moe_expert_offload_enabled": true, "moe_expert_offload_resident_fraction": 0.35}' comparisons/readme-bench.sh Qwen4-35B-A3B-oQ4e-mtp omlx` does a whole run. Set `qwen4_ple_ssd_offload` to true in every run: otherwise oMLX moves the n-gram table into memory when enough experts are gone, and the runs differ in more than one way. Set `mtp_enabled` for the runs with and without the MTP head. Use these settings:

| Run | `moe_expert_offload_enabled` | `moe_expert_offload_resident_fraction` |
| --- | --- | --- |
| Baseline | false | |
| Cost of the mechanism alone | true | 1.0 |
| Streaming | true | 0.5, 0.35, 0.25, 0.125 |

Do all runs without the MTP head first, then repeat the baseline and the fractions 0.5 and 0.35 with it. Record decode, prefill, time to first token per turn, footprint and SSD reads. oMLX writes the hit rate and the bytes read of every request to its log, and `SERVER_LOG_FILE` keeps those lines.

**This shows** how speed falls as memory shrinks, with everything else equal. The fraction 0.25 is the closest to Mistral's situation.

### 2. Stream Mistral 5 Nano with oMLX

The checkpoint (58.4 GB) is in `~/Code/_models/`. Run `comparisons/readme-bench.sh NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp omlx 1` with these `OMLX_MODEL_SETTINGS`, for the fractions 0.28, 0.20, 0.12 and at last 0.35, which leaves the least room for prompts:

```json
{"mtp_enabled": false, "skip_vision_encoder": true, "moe_expert_offload_enabled": true, "moe_expert_offload_resident_fraction": 0.28}
```

Set both `mtp_enabled` and `skip_vision_encoder`. oMLX turns the MTP head on by default for this model, and then refuses to stream. The image encoder takes 3.3 GB.

Then give Mistral and Qwen4 the same real uio tasks, and compare the results. A slower model is only useful if it solves tasks that Qwen4 does not. Magnitude with its 2-bit file (30 GB) is an optional second run. It shows whether fewer bits are a better trade than more streaming.

### 3. First decision

Stop here if Mistral misses any of these limits with oMLX, unless steps 1 and 2 show a clear cause that oiu can avoid:

| Measure | Limit |
| --- | --- |
| Decode | At least 15 tokens per second |
| First token of a cold 21,000-token prompt | At most 120 s |
| First token of a later turn in the session | At most 10 s |
| Answers | Better than Qwen4 on at least some of the uio tasks |
| Swap | Does not grow |

The limits are fixed before step 1, so that the results do not shape them.

### 4. Record which experts Qwen4 picks

Add a `routes` command to `oiu-compare`. It runs a session on the resident model and writes the picked experts per layer and step. This needs a temporary hook in `Qwen4ExpSparseMoeBlock`, which does not become a patch. A second command replays the file against a simulated cache, without a model. Report:

- The hit rate at 12.5%, 25%, 35% and 50%, for the least recently used rule and for oMLX's rule (a use count that fades).
- The hit rate for steps of 1, 2, 4 and 8 tokens. This shows what draft tokens cost.
- The share of experts that one prompt chunk uses, for chunks of 512, 2,048 and 8,192 tokens.
- How well a layer's experts can be guessed from the previous token or from the layer before. This shows what reading ahead can gain.
- Whether the most used experts stay the same between sessions. If so, a saved list can fill the cache at load.

Compare the simulated hit rate with step 1. If they differ much, find out why before using the simulation.

### 5. Measure the two basic costs

Both are small `oiu-compare` commands that need no model, `ssd-read --file FILE --block-kb 1770` and `gpu-wait`:

- **SSD reads.** Read random blocks of 1.77 MB and 3.34 MB from a checkpoint, with 1 to 12 reads at once and with the file cache off (`F_NOCACHE`). Report GB per second and the time per block.
- **Waiting for the GPU.** Run 28 and 40 small GPU steps, with and without a read-back after each. Report the extra time per step. Also try a Metal shared event, which lets the GPU wait without ending the command buffer.

With these numbers, estimate the decode time per token and compare it with steps 1 and 2:

```text
time per token = GPU time + layers x wait per layer + (picked experts x miss rate x expert size) / SSD speed
```

The formula ignores reads that overlap with GPU work, so it gives the slow end.

### 6. Final decision

| Result | Next step |
| --- | --- |
| oMLX meets the limits, and the estimate for oiu is not clearly faster | Do not build it. Tell users to run such models with oMLX. |
| The estimate for oiu is at least 25% faster than oMLX, or oiu's turn cache makes a clear difference in sessions | Write an implementation plan. |
| Prefill alone misses the limit | Do not build it for agents. Record the reason. |

An implementation plan would first add slots to Qwen4, where a resident run can prove that the output is the same. The expert layer must match bit for bit at the same kernel and chunk size, and the full model must pass the checks in [correctness](../technical/correctness.md). Mistral 5 Nano follows after that. It also needs #944 or its successor, a model family for its template and tool calls, and turn cache support for its recurrent layers.

## Done when

- Steps 1 to 3 have measured results, and steps 4 to 6 too if the first decision is to go on.
- The numbers and their setup are in [performance](../technical/performance.md).
- The decision and its reason are recorded, either in an implementation plan or in [feature requests](../feature_request.md).
- The temporary hook is gone, and this file is removed.
