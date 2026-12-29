# Performance

This page says how fast oiu is, how much memory it takes, and which settings suit which model. [Correctness checks](correctness.md) describes how a change is checked. Raw output stays local in the git-ignored `comparisons/out/`.

## Current numbers at a glance

| Metric | Model and Mac | Result | Details |
| --- | --- | --- | --- |
| Qwen4 decode | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | 55 to 130 tok/s, level with or faster than oMLX | [Qwen4](#qwen4-on-the-mac-mini-m6-32-gb) |
| Qwen4 long prompts (21,000 to 32,000 tokens) | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | 1,547 to 1,584 tok/s, 2 to 5% behind oMLX without INT8 prefill | [Prompts](#tensor-unit-attention-based-on-omlx) |
| Qwen3.8 INT8 prefill (opt-in) | Qwen3.8-27B-OptiQ-4bit, Mac mini (M6, 32 GB) | Prompts 19 to 21% faster | [INT8 dense products](#int8-prefill-with-mlxs-dense-products) |
| Muse Glimmer INT8 prefill (opt-in) | Muse-Glimmer-1.5-30B-oQ4e, Mac mini (M6, 32 GB) | Prompts 20 to 25% faster | [INT8 prefill](#int8-prefill-on-muse-glimmer) |
| Qwen4 INT8 prefill (opt-in) | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | Long prompts 10 to 13% faster | [INT8 prefill](#int8-prefill-on-qwen4) |
| Qwen4 longest prompt | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | 97,877 to 107,636 tokens, 27% more than oMLX | [Maximum context](#maximum-usable-context-against-omlx) |
| Qwen4 with 25% of its experts in memory (opt-in) | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | 9.5 instead of 22 GB, 25 to 65 tok/s | [Expert streaming](#expert-streaming-on-qwen4) |
| Qwen4 resume from the SSD | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | 1.2 s, against 8.1 s for a fresh read of 7,239 tokens | [SSD cache](#ssd-cache) |
| Qwen3.8 decode, `mtp_drafts` 3 | Qwen3.8-27B-OptiQ-4bit, Mac mini (M6, 32 GB) | 14.3 to 27.7 tok/s, about 7.9 without drafts | [Drafts per step](#choosing-the-number-of-drafts-per-step) |
| Muse Glimmer decode without drafts | Muse-Glimmer-1.5-30B-oQ4e, Mac mini (M6, 32 GB) | 9.0 to 9.3 tok/s, level with oMLX, and 24 on file edits. Prompts of 4,169 to 19,000 tokens take 28 to 37% less time | [Muse Glimmer](#muse-glimmer-15-on-the-mac-mini-m6-32-gb) |
| Muse Glimmer decode with Meta's draft model | Muse-Glimmer-1.5-30B-oQ4e, Mac mini (M6, 32 GB) | 13 to 22 tok/s on prose, 54 to 56 on file edits, about 9 without drafts | [Draft model](#muse-glimmer-with-a-draft-model) |
| Mistral 5 Nano (95 billion parameters) | NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp, Mac mini (M6, 32 GB) | 15.2 to 16.7 tok/s, with 53 GB of weights partly on the SSD | [Mistral 5 Nano](#mistral-5-nano-on-the-mac-mini-m6-32-gb) |
| Qwen3.5 decode with MTP | 0.8B / 4B, MacBook Air (M1, 8 GB) | 81 / 22 tok/s | [Qwen3.5](#qwen35-on-the-macbook-air-m1-8-gb) |
| 8-bit KV cache | Qwen3.5-4B, MacBook Air (M1, 8 GB) | 46.9% smaller, context window 76,800 instead of 31,744 tokens | [8-bit caches](#long-contexts-with-16-bit-and-8-bit-caches) |
| Qwen4 8-bit KV cache | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | Context window 210,944 instead of 122,880 tokens, and long prompts 5 to 13% faster | [Qwen4 with an 8-bit cache](#qwen4-with-an-8-bit-cache) |
| Idle memory under launchd | Any model | About 0 MB, against about 415 MB for oMLX in headless mode | [Start on demand](#start-on-demand) |

## Setup

Unless a section says otherwise, every number on this page uses this setup. The measurements are from December 2026.

| Item | Value |
|---|---|
| MacBook Air (M1, 8 GB) | Apple M1, 8 GB of memory, macOS 27.2.1. It has no fan, so long runs can slow down from heat. |
| Mac mini (M6, 32 GB) | Apple M6 with a 12-core GPU, 32 GB of memory, macOS 27.2.1. The GPU working set is 26.8 GB with the macOS default (`iogpu.wired_limit_mb` 0). |
| mlx-swift-lm | `4ad9076` or the pinned `0566fdf`, with the patches in `patches/`, mlx-swift 0.33.1 and MLX `cfc675e` (0.32.5). |
| mlx-lm | 0.32.2 with MLX 0.32.5 (Homebrew) on the MacBook Air (M1, 8 GB), 0.32.3.dev8 (from oMLX) on the Mac mini (M6, 32 GB) |
| oMLX | 0.8.9, without INT8 prefill. In the first table for Qwen4, only the edit is from 0.8.9. The rest of that table, the prompt times of Qwen4 and the longest prompts are from 0.8.6rc1. |

The requests run at temperature 0 (`comparisons/requests/`), and only one program holds a model at a time:

- **Story:** an answer of 400 tokens.
- **Paragraph:** an answer to a prompt of about 4,000 tokens with repeated text.
- **Edit:** four changes in a Swift file of 154 lines. The model writes the whole file, without reasoning.
- **Copy:** a rename of a variable that the shown file of 160 lines does not contain. The model repeats the file until the limit of 1,200 tokens.
- **Agent session:** six turns of a made-up uio conversation (`Tests/Fixtures/qwen4-session/`).

A range covers the runs of a measurement.

## Qwen4 on the Mac mini (M6, 32 GB)

Qwen4-35B-A3B-oQ4e-mtp with the default settings:

| Request | oiu (tok/s) | oMLX (tok/s) |
|---|---|---|
| Story | 55.3 | 53.5 to 57.1 |
| Paragraph | 61.0 | 45.1 to 52.5 |
| Edit | 109.5 to 109.7 | 100.2 to 103.2 |
| Copy | 129.8 | 118.8 to 119.0 |
| Turns of the agent session | 48 to 99 | 57 to 105 |

- **Memory.** The model takes 20 GB, and 23 to 24 GB at the peak with prompts of up to 32,000 tokens. The 13.3 GB n-gram table stays in the checkpoint file.
- **Memory bandwidth limits decode.** A step of one token reads about 2.9 GB of weights, and a step of 8 tokens about 6.9 GB, both at about 113 GB/s. So a step gets cheaper only when it reads fewer bytes, which needs another checkpoint.
- **Text after an image is read about as fast as other text.** A small image and 20,300 tokens of text take 13.5 to 13.9 s, and the text alone 13.1 to 13.9 s.
- **An image costs about 0.3 to 0.6 ms per token to encode, and more per token when it is larger.** A request with one image of 1,024 tokens waits 1.2 s for its first token, of which the encoder takes 0.5 s.

These parts give the most speed:

| Part | Effect |
|---|---|
| Leaving the file-backed table out of MLX's memory limit | Decode at 43 instead of 24 tok/s, because the GPU does not wait for memory that is never used |
| The MTP head with one draft | Decode about a third faster |
| Copies from the conversation | Repeating a file twice as fast |
| Building MLX with `NDEBUG`, and keeping its pool of freed buffers | 8 to 11% faster decode |
| Sending decode layers to the GPU in groups of 8 (`qwen4/decode-layer-groups`) | 2 to 5% faster decode |

### Qwen4 decode hot path

`qwen4/decode-hot-path` reads the n-gram rows of a decode step directly on the CPU, instead of through about 40 MLX operations. Copies are about 2.5% faster, because a wide copy step reads 256 rows. Other requests keep their speed. The predictions are the same bit for bit.

### Tensor-unit attention based on oMLX

Time to the first token of a cold prompt, with `iogpu.wired_limit_mb` at 28,672:

| Program | 21,000 tokens | 31,600 tokens |
|---|---|---|
| oiu | 13.26 to 13.33 s | 20.37 to 20.41 s |
| oMLX | 12.70 to 12.86 s | 19.80 to 20.09 s |
| oMLX with INT8 prefill | 11.41 s | 17.91 to 17.99 s |

What each part saves on prompts of 21,000 to 33,000 tokens:

| Part | Effect |
|---|---|
| Prompt steps of 2,048 tokens instead of 512 | About 1,120 instead of 840 tok/s |
| Reading n-gram rows one step ahead (`qwen4/ple-lookahead`) | The rows take 7 to 30 ms per step instead of 60 to 240 ms |
| Kernels for the hyper-connections | About 1.1 s per 21,000 tokens |
| Fused expert kernels (`qwen4/prompt-expert-kernels`) | About 1.5 s per 21,000 tokens |
| Gated DeltaNet kernels (`common/gated-delta-net-prompt-kernels`) | 3 to 6% of a long prompt |
| Attention and indexer kernels (`qwen4/prompt-attention-nax`) | About 1.7 s per 21,000 tokens |
| Feeding the MTP head in groups of prompt steps | About 1.5 s per 21,000 tokens |

- **The block attention is limited by its memory reads.** Each call reads about 8.6 GB of gathered keys and values.
- **The first prompt after a load is as fast as the next ones.** Wide MTP steps compile only after the engine has been idle for 1 s.

### INT8 prefill on Qwen4

`int8_prefill` runs the routed experts (`qwen4/int8-prefill-experts`, based on oMLX) and the [large dense products](#int8-prefill-with-mlxs-dense-products) with 8-bit activations. Each row covers three prompts:

| Prompt tokens | 16-bit prefill | `int8_prefill` | Change |
|---|---|---|---|
| 3,791 to 4,282 | 2.26 to 2.91 s | 2.03 to 2.49 s | -8 to -10%, and -23% in one run |
| 22,068 to 24,336 | 13.81 to 15.44 s | 12.37 to 13.60 s | -10 to -12% |
| 34,048 to 39,161 | 22.60 to 25.94 s | 19.73 to 23.10 s | -11 to -13% |

The change in the numbers of the model, by teacher forcing over 4,000 prompt and 128 answer tokens ([correctness](correctness.md)):

| Measure | Difference | Limit |
|---|---|---|
| Mean of the answer tokens | 0.026 | 0.064 |
| Largest of the answer tokens | 0.39 | 1.12 |
| Largest of any top token | 2.44 | 2.50 |

No top token with a clear lead changes, so Qwen4 passes the check. The last measure is only just below its limit.

### INT8 prefill with MLX's dense products

MLX has its own INT8 path for dense products, which oiu adds to the pinned MLX with a [patch](../../patches/mlx/int8-dense-products.md). `int8_prefill` turns it on for Qwen3.5, Qwen3.8, [Muse Glimmer](#int8-prefill-on-muse-glimmer) and [Qwen4](#int8-prefill-on-qwen4). Decode stays 16-bit. With the [default step](#prompt-steps-of-large-dense-models) of each model:

| Model | Prompt tokens | 16-bit prefill | `int8_prefill` | Change |
|---|---|---|---|---|
| Qwen3.8-27B-OptiQ-4bit | 1,362 to 1,444 | 4.73 to 4.83 s | 3.77 to 3.84 s | -20 to -21% |
| Qwen3.8-27B-OptiQ-4bit | 4,377 to 5,369 | 13.92 to 17.13 s | 11.03 to 13.58 s | -21% |
| Qwen3.8-27B-OptiQ-4bit | 21,133 | 71.95 s | 58.44 s | -19% |
| Qwen3.5-9B-OptiQ-4bit | 1,362 to 1,444 | 1.29 to 1.36 s | 1.04 to 1.08 s | -19 to -21% |
| Qwen3.5-9B-OptiQ-4bit | 4,377 to 5,369 | 3.87 to 4.80 s | 3.03 to 3.74 s | -22% |
| Qwen3.5-9B-OptiQ-4bit | 21,133 | 20.46 s | 16.48 s | -19% |

The change in the numbers of the model, by teacher forcing over 4,000 prompt and 128 answer tokens. The limits come from the difference between chunks of 512 and 2,048 tokens:

| Model | Prompt chunk | Mean difference of the answer tokens (limit) | Largest difference of the answer tokens (limit) | Largest difference of any top token (limit) |
|---|---|---|---|---|
| Qwen3.8-27B-OptiQ-4bit | 2,048 | 0.010 (0.014) | 0.13 (0.16) | 1.12 (1.37) |
| Qwen3.8-27B-OptiQ-4bit | 512 | 0.012 (0.014) | 0.12 (0.16) | 0.81 (1.37) |
| Qwen3.5-9B-OptiQ-4bit | 2,048 | 0.008 (0.015) | 0.14 (0.24) | 0.81 (0.50) |
| Qwen3.5-9B-OptiQ-4bit | 512 | 0.012 (0.015) | 0.11 (0.24) | 0.75 (0.50) |
| Qwen3.5-4B-OptiQ-4bit | 2,048 | 0.013 (0.024) | 0.17 (0.18) | 0.749 (0.749) |

- **Qwen3.8-27B and Qwen3.5-4B pass the full check** in [correctness](correctness.md). Qwen3.5-4B is only just within its limits.
- **Qwen3.5-9B misses one limit.** Its answer tokens stay within their limits. Every difference above the limit for any top token belongs to a token with a probability below 0.1%.
- **No top token with a clear lead changes** on any of the three.

The path helps large products and slows down small ones, so oiu uses it only for weights of at least 4,194,304 values ([patch](../../patches/mlx/int8-large-products-only.md)). The limit follows from the dense products of Qwen4, Qwen3.8-27B, Qwen3.5-9B and Qwen3.5-4B, with 512 and 2,048 rows:

| Values in the weight | Time with the INT8 path |
|---|---|
| Up to 2.6 million | 4% less to 42% more |
| 4.2 to 5.2 million | 0 to 10% less |
| 8.4 million and more | 13 to 52% less |

### Qwen4 prompt attention on Apple M1 to M4

These GPUs have no tensor units, so `qwen4/prompt-attention-simdgroup` uses `simdgroup_matrix` kernels. They are 1.43 times as fast as MLX. Milliseconds per call at Qwen4's shapes on the MacBook Air (M1, 8 GB), with 2,048 rows and 20,000 cached tokens:

| Part | MLX | `qwen4/prompt-attention-simdgroup` |
|---|---|---|
| Norms and rotary | 4.33 | 2.07 |
| Indexer (scores and top-k) | 47.61 | 22.62 |
| Attention, picks as in a real prompt | 96.34 | 82.65 |
| Total | 154.23 | 107.78 |

The fused expert kernels (`qwen4/prompt-expert-kernels`) are 6 to 9% faster than MLX at 2,048 rows and slower at 512, so they only run from 64 routes per expert.

### Maximum usable context against oMLX

The longest prompts that fit with up to 512 answer tokens, on a fresh server:

| | oiu | oMLX |
|---|---|---|
| Longest prompt | 97,877 to 107,636 tokens | 76,634 to 86,506 tokens |
| Decode at that length | 49.1 to 54.3 tok/s (66,000 to 108,000 tokens) | 32.5 to 44.2 tok/s (66,000 to 87,000 tokens) |
| Prefill at that length | 906 to 1,058 tok/s | 1,076 to 1,239 tok/s |

Both stop at the GPU working set, not at the system memory. A prompt above the limit gets 503 `insufficient_memory`, and the next request runs normally. [Calibration](#calibration) finds the limit.

### Alternating Qwen4 conversations

Two conversations of about 23,000 tokens stay in memory together with the default prompt cache of 2 GB, because the n-gram table does not count as GPU memory. With `cache_memory_mb` 8192 and four conversations of 35,000 to 37,000 tokens, three stay in memory, and the fourth waits on the SSD, because a new long prompt needs [room for its peak](architecture.md#the-gpu-working-set). A next turn takes 0.23 s from memory and 0.4 to 0.9 s from the SSD.

### Room for the answer

oiu makes [room for the longest recent answer](architecture.md#the-gpu-working-set), and not for the whole `max_tokens`, which clients such as uio set to the context window. Time to the first token of a later turn, when two conversations of about 21,000 tokens take turns (`comparisons/alternate-conversations.sh`):

| Model | SSD cache | Room for `max_tokens` | Room for the longest recent answer |
|---|---|---|---|
| Qwen4-35B-A3B, limit of 48,012 tokens | on | 0.23 to 0.40 s | 0.21 to 0.23 s |
| Qwen4-35B-A3B, limit of 48,012 tokens | off | 0.21 to 0.23 s for one conversation, 13.0 to 13.1 s for the other | 0.21 to 0.22 s |
| Qwen3.8-27B, no calibration | on | 0.78 to 1.50 s, three moves to the SSD | 0.74 to 1.14 s, no moves |

The SSD cache hides most of the cost of a full reservation. Without it, a conversation that left memory must be read again.

### Expert streaming on Qwen4

`expert_memory_gb` keeps a part of the experts in memory and reads the others from the SSD. All experts are 18.1 GB. Each number is the mean of two runs, and the peak is the largest footprint of a run.

macOS keeps recently read parts of the checkpoint in free memory (the file cache), so many reads do not reach the SSD. The rows without file cache show the speed when other programs use the rest of the memory.

| MTP head | Experts in memory | File cache | Story / paragraph / edit (tok/s) | First token, second turn of the agent session | First token, 21,060 tokens | Footprint, peak |
|---|---|---|---|---|---|---|
| off | all, no streaming |  | 43.8 / 42.6 / 43.3 | 0.8 s | 12.9 s | 21 GB, 23 GB |
| off | 50% (9.07 GB) | yes | 30.4 / 28.5 / 28.3 | 2.1 s | 17.3 s | 13 GB, 18 GB |
| off | 50% (9.07 GB) | no | 28.3 / 26.4 / 23.2 | 2.6 s | 18.5 s | 13 GB, 19 GB |
| off | 35% (6.38 GB) | yes | 30.4 / 28.8 / 27.5 | 2.3 s | 18.1 s | 10 GB, 16 GB |
| off | 35% (6.38 GB) | no | 24.9 / 23.8 / 18.2 | 3.1 s | 19.9 s | 10 GB, 16 GB |
| off | 25% (4.54 GB) | yes | 28.6 / 28.1 / 26.5 | 2.4 s | 18.9 s | 8.7 GB, 14 GB |
| off | 25% (4.54 GB) | no | 20.5 / 20.3 / 15.1 | 3.5 s | 20.9 s | 8.7 GB, 14 GB |
| on | all, no streaming |  | 56.9 / 59.5 / 108.5 | 0.8 s | 13.5 s | 22 GB, 24 GB |
| on | 50% (9.07 GB) | yes | 39.2 / 39.7 / 69.3 | 2.3 s | 18.1 s | 13 GB, 19 GB |
| on | 50% (9.07 GB) | no | 36.5 / 35.0 / 49.7 | 2.6 s | 18.4 s | 13 GB, 19 GB |
| on | 35% (6.38 GB) | yes | 39.1 / 38.8 / 67.0 | 2.5 s | 18.9 s | 11 GB, 17 GB |
| on | 35% (6.38 GB) | no | 31.6 / 31.2 / 36.2 | 3.1 s | 20.5 s | 11 GB, 17 GB |
| on | 25% (4.54 GB) | yes | 38.0 / 39.1 / 65.2 | 2.6 s | 19.5 s | 9.5 GB, 15 GB |
| on | 25% (4.54 GB) | no | 24.9 / 25.2 / 27.2 | 3.6 s | 21.2 s | 9.3 GB, 15 GB |

- **Streaming itself costs the most while memory is free.** Every layer waits for the router, and the layers do not go to the GPU in groups. With half of the experts in memory, decode loses 31 to 35% without the MTP head, although 96% of the used experts are there already.
- **The share in memory matters when no memory is free.** In the story request, 87% of the used experts are in memory at a share of 25%, 93% at 35% and 96% at 50%.
- **Long prompts take 1.3 to 1.6 times as long.** A prompt step uses almost every expert of a layer, so a longer step reads less in total. oiu chooses the step from the free memory.
- **Against [oMLX](#expert-streaming-with-omlx)** with the same shares and the file cache in use, the long prompt takes 10 to 12% less time. Decode is level to 12% faster without the MTP head. With it, the story and the paragraph are 6 to 17% faster.
- **`mtp_drafts = 1` is the best setting here too.** Up to 2 drafts per step changes the speed by -6 to +4%. Up to 5 makes the story and the paragraph 3 to 14% slower, because a rejected draft also reads experts that no answer token needs.
- **The number of experts in memory does not change a bit** of the output, for prompt steps and answer steps of every tested length, with and without INT8 prefill. Longer prompt steps change the rounding, and stay within the noise.
- **`"auto"` costs no speed while all experts fit.**
- **A change of the size** takes 0.3 to 1.1 s when experts leave, because the others are copied. During an answer, the pause is as long. Growing back to all experts takes 3 to 7 s, because the missing ones are read from the SSD.
- **With `"auto"`, a prompt of 202,288 tokens fits,** because the experts make room for it. With all experts in memory, the [context window](#calibration) is 122,880 tokens.

The length of the prompt step and the pool of freed buffers decide the peak. The long prompt with 25% of the experts in memory, without the MTP head and the file cache:

| Prompt step | First token | Read from the SSD | Peak, pool of 1 GB | Peak, pool up to the GPU working set |
|---|---|---|---|---|
| 2,048 | 37.4 s | 137 GB | 11 GB | 13 GB |
| 4,096 | 27.0 s | 79 GB | 12 GB | 16 GB |
| 8,192 | 20.8 s | 43 GB | 14 GB | 24 GB |
| 16,384 | 19.0 s | 30 GB | 19 GB | 24 GB |

A larger pool gains no speed, so oiu keeps it at 1 GB with streamed experts.

When a prompt fills the memory, more room for experts means less room for a long prompt step. A cold prompt and then its answer, with the MTP head:

| Experts per layer | First token, 202,288 tokens | Read from the SSD | Answer (tok/s) | First token, 22,268 tokens | Answer (tok/s) |
|---|---|---|---|---|---|
| 105 (7.5 GB) | 222 s | 264 GB | 29.2 | 24.6 s | 32.0 |
| 173 (12.3 GB) | 258 s | 458 GB | 32.1 | 24.8 s | 36.2 |

So oiu gives room to the long step only for prompts with at least 65,536 new tokens. This value lies between the two lengths in the table.

## Qwen3.8-27B on the Mac mini (M6, 32 GB)

- **Memory.** The model loads in 5.0 to 6.2 s and holds 17 GB. After a prompt of 21,066 tokens it holds 20 GB, or 21 to 22 GB with the MTP head.
- **Prefill.** About 260 tokens per second on long prompts, about 5% slower than oMLX.
- **Decode without drafts.** 7.5 to 7.9 tokens per second, level with oMLX. Each token reads about 19 GB of weights, so memory bandwidth is the limit. oMLX cannot use the MTP head of this checkpoint, because it does not read `optiq/mtp.safetensors`.

### Choosing the number of drafts per step

Tokens per second, with the accepted share of the drafts. oiu chooses the number of drafts for each step with upstream's `MTPBlockSizer`, which compares the measured time of each step width with the share of accepted drafts:

| `mtp_drafts` | Story | Paragraph | Copy | Story, temperature 0.7 |
|---|---|---|---|---|
| off | about 7.9 | about 7.9 | about 7.9 | about 7.9 |
| 1 | 12.3 (68%) | 13.9 (73%) | 18.0 (83%) | 12.9 (75%) |
| up to 3, chosen per step | 14.3 (41%) | 16.9 (54%) | 27.7 (73%) | 16.4 (55%) |
| up to 7, chosen per step | 14.6 (32%) | 16.6 | 23.6 (55%) | 15.7 (36%) |

- **`mtp_drafts` 3 is the best setting for Qwen3.8.** It is 16 to 54% faster than the default of 1. The default stays 1, because Qwen4 does not gain from more drafts.
- **The same request can give another text.** The step widths follow measured times, and bfloat16 rounding differs per width. So two runs can part where two tokens are almost equally likely. For the same reason, `seed` does not reproduce an answer with `mtp_drafts` above 1.

## Muse Glimmer 1.5 on the Mac mini (M6, 32 GB)

A dense 30B model, so every token reads all the weights:

| | Muse-Glimmer-1.5-30B-MLX-4bit | Muse-Glimmer-1.5-30B-oQ4e |
|---|---|---|
| Load | 3.6 s | 3.5 s |
| Weights without / with the vision encoder | 15.7 / 19.5 GB | 16.7 / 20.6 GB |
| Decode | 6.5 to 9.6 tok/s | 6.8 to 9.3 tok/s |
| Next turn, 14,114 of 14,130 tokens reused | 0.60 s | 0.62 s |

- **The effort decides the waiting time.** A small riddle takes about 25 s at `low`, and 75 to 107 s at `xhigh`, the default.
- **A large image and a long text fit together.** A prompt of 32,852 tokens, of which 4,096 are one image, peaks at 24 GB with oQ4e.
- **oiu loads the vision encoder only for images,** so a text prompt of 19,101 tokens peaks at 19 GB with oQ4e.

Against oMLX on Muse-Glimmer-1.5-30B-oQ4e, without drafts and without oMLX's image encoder:

| Request | oiu | oMLX |
|---|---|---|
| Story | 9.2 to 9.3 tok/s | 8.9 to 9.0 tok/s |
| Paragraph | 9.1 tok/s | 8.9 tok/s |
| Copy | 9.0 tok/s | 8.7 to 8.8 tok/s |
| Time to the first token, prompt of 4,169 tokens | 11.9 to 12.3 s | 17.2 to 18.8 s |
| Time to the first token, prompt of about 19,000 tokens | 61.2 to 62.0 s | 85.8 to 87.9 s |
| Time to the first token, second turn of the agent session | 4.3 to 4.4 s | 4.4 to 4.5 s |
| Footprint after the long prompt | 17 GB | 17 GB |

- **Decode is level.** Memory bandwidth limits both programs.
- **Long prompts are faster in oiu.** The speed of both programs varies between days, and their rows come from different days.
- **The second turn is level.**

### Prompt steps of large dense models

oiu reads the prompts of dense models with a hidden size of at least 5,120 in steps of 512 tokens, also on Macs where the default is 2,048. A set `prefill_step_size` always wins. Seconds per prompt on the Mac mini (M6, 32 GB), without drafts. The rows of the dense models are one run each of oiu `4039a28` with `mlx/large-products-in-row-passes`, and without `muse-glimmer/norm-kernel`, which makes steps of 512 tokens on Muse Glimmer 2 to 7% faster:

| Model (hidden size) | Prompt tokens | `int8_prefill` | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|
| Muse-Glimmer-1.5-30B-oQ4e (6,656) | 4,946 | off | 15.4 | 14.7 | 14.7 |
| Muse-Glimmer-1.5-30B-oQ4e (6,656) | 18,976 | off | 60.6 | 60.0 | 60.6 |
| Muse-Glimmer-1.5-30B-oQ4e (6,656) | 4,946 | on | 12.0 | 12.3 | 12.0 |
| Muse-Glimmer-1.5-30B-oQ4e (6,656) | 18,976 | on | 47.2 | 51.0 | 50.9 |
| Qwen3.8-27B-OptiQ-4bit (5,120) | 5,369 | off | 17.1 | 17.3 | 16.6 |
| Qwen3.8-27B-OptiQ-4bit (5,120) | 21,133 | off | 72.0 | 72.9 | 71.3 |
| Qwen3.8-27B-OptiQ-4bit (5,120) | 5,369 | on | 13.6 | 13.2 | 13.4 |
| Qwen3.8-27B-OptiQ-4bit (5,120) | 21,133 | on | 58.4 | 57.5 | 58.9 |
| Qwen3.5-9B-OptiQ-4bit (4,096) | 21,133 | off | | | 20.5 |
| Qwen3.5-9B-OptiQ-4bit (4,096) | 21,133 | on | | | 16.5 |
| Qwen4-35B-A3B-oQ4e-mtp (2,048, with experts) | 25,672 | off | 21.1 | 17.1 | 16.9 |
| Qwen4-35B-A3B-oQ4e-mtp (2,048, with experts) | 25,672 | on | 19.6 | 15.5 | 15.0 |

- **On M5 and newer, the step matters little for dense models.** oiu runs a large product in [passes of rows](../../patches/mlx/large-products-in-row-passes.md) whose input fits in the cache of the GPU, so a long step does not read its input from memory again for every tile. Only long prompts of Muse Glimmer with INT8 are 8% slower with longer steps.
- **On M1 to M4, a product still runs in one pass.** The step of 512 tokens keeps its input small there too. Its gain on those Macs is not measured.
- **Experts need long steps.** Each expert gets only a few rows of a short step, so Qwen4 needs 25 to 31% more time with 512 than with 2,048.
- **The step size can change an answer,** because it changes the rounding, as another chunk size does in the [correctness](correctness.md) checks.

### Muse Glimmer with a draft model

Muse-Glimmer-1.5-30B-oQ4e with Meta's draft model `Muse-Glimmer-1.5-30B-assistant`, which both programs quantise to 4 bits. The first four rows are complete answers at low effort, of 960 to 2,770 tokens. Two values are two server starts:

| | oiu, no drafts | oiu, up to 3 | oiu, up to 7 | oiu, up to 15 (default) | oMLX, no drafts | oMLX with drafts |
|---|---|---|---|---|---|---|
| Story, tok/s | 8.9 | 14.7, 14.5 | 21.4, 21.2 | 15.4, 21.6 | 9.1 | 12.2, 12.1 |
| Paragraph, tok/s | 8.9 | 12.5, 12.8 | 12.6, 12.8 | 13.0, 12.8 | 8.9 | 14.2, 13.5 |
| Edit, tok/s | 8.9 | 24.1, 24.4 | 39.6, 40.1 | 54.1, 55.7 | 8.9 | 54.0, 55.7 |
| Copy, tok/s | 8.8 | 27.1, 27.0 | 46.6, 46.7 | 82.4, 81.0 | 8.9 | 81.5, 80.4 |
| Footprint after the long prompt | 17 GB | 20 GB | 20 GB | 20 GB | 17 GB | 20 GB |

- **The gain depends on the text.** Prose is 1.4 to 2.4 times as fast as without drafts, and a changed file 6 times.
- **The whole block is the best limit.** Each step chooses how many of the 15 drafts it checks. A lower `mtp_drafts` makes edits and copies slower, and does not make prose clearly faster.
- **The speed and the text vary between runs,** because the choice follows measured times ([why](#choosing-the-number-of-drafts-per-step)).
- **Prompts take as long as without drafts,** and the draft model takes about 3 GB. After a prompt of 45,924 tokens, oiu holds 20 GB.

### Copies without a draft model

oiu also copies from the conversation when a model has no MTP head or draft model, or when `mtp` is off. That costs no memory for a second model. Tokens per second with `copy_drafts` off and on, for complete answers on the Mac mini (M6, 32 GB):

| Model | Story, off | on | Paragraph, off | on | Edit, off | on |
|---|---|---|---|---|---|---|
| Muse-Glimmer-1.5-30B-oQ4e | 9.2 | 9.2 | 9.0 | 10.5 | 8.9 | 23.8 |
| Qwen3.5-9B-OptiQ-4bit | 24.7 | 24.9 | 24.0 | 26.2 | 24.3 | 87.1 |
| Qwen3.8-27B-OptiQ-4bit | 7.9 | 8.1 | 7.8 | 8.7 | 7.9 | 31.7 |
| Qwen4-35B-A3B-oQ4e-mtp, `mtp = false` | 43.2 | 43.0 | 42.2 | 44.0 | 43.4 | 90.6 |

- **Only repeated text gains.** New prose keeps its speed.
- **A head or a draft model is still faster** where one exists, because it also drafts new text.

### INT8 prefill on Muse Glimmer

`int8_prefill` runs the [large dense products](#int8-prefill-with-mlxs-dense-products) of Muse Glimmer with 8-bit activations. MLX's kernel does not read 5-bit weights, so 98 products of the oQ4e checkpoint stay 16-bit. Each row covers one or two prompts:

| Prompt tokens | 16-bit prefill | `int8_prefill` | Change |
|---|---|---|---|
| 1,400 to 1,430 | 3.94 to 3.98 s | 3.15 to 3.18 s | -20% |
| 4,115 to 4,946 | 11.95 to 14.76 s | 9.15 to 11.13 s | -23 to -25% |
| 18,976 | 58.08 s | 44.48 s | -23% |

The change in the numbers of the model, by teacher forcing over 4,000 prompt and 128 answer tokens:

| Text | Prompt chunk | Mean difference of the answer tokens (limit) | Largest difference of the answer tokens (limit) | Largest difference of any top token (limit) |
|---|---|---|---|---|
| C++ sources | 512 | 0.055 (0.171) | 4.64 (16.31) | 4.64 (16.31) |
| C++ sources | 2,048 | 0.045 (0.171) | 3.18 (16.31) | 3.18 (16.31) |
| C++ headers | 512 | 0.010 (0.022) | 0.32 (1.32) | 4.25 (6.75) |
| C++ headers | 2,048 | 0.020 (0.022) | 1.19 (1.32) | 4.97 (6.75) |

No top token with a clear lead changes, so both texts pass. The high limits of the first text come from one token, for which the 16-bit model itself is not stable: its log-probability lies between -1.7 and -13.1, depending on the chunk size.

### Muse Glimmer in uio

The uio acceptance task passes at every effort: a Go module with two parallel subagents, on Muse-Glimmer-1.5-30B-oQ4e without drafts (uio 0.1.1-rc.4, one run each). The totals cover the main agent and the subagents:

| Effort | Passed | Time | Requests | Generated tokens | Of which reasoning | Prefill in total |
|---|---|---|---|---|---|---|
| `low` | yes | 571 s | 14 | 4,543 | 76 | 49 s |
| `medium` | yes | 985 s | 24 | 7,866 | 870 | 80 s |
| `xhigh` (default) | yes | 1,391 s | 21 | 11,406 | 4,448 | 78 s |

Decode takes 90 to 94% of the time. `low` is enough for this task.

## Mistral 5 Nano on the Mac mini (M6, 32 GB)

The language model of NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp takes 53 GB, and 47.9 GB of that are routed experts. So oiu [streams its experts](../reference/configuration.md#expert-streaming-expert_memory_gb), also with the default settings. It runs without the MTP head. Each answer has at most 400 tokens, and each cell covers two runs with the file cache in use:

| `expert_memory_gb` | Experts in memory | Story / paragraph / edit / copy (tok/s) | First token, about 19,450 tokens | First token, second turn of the agent session | Footprint after the long prompt |
|---|---|---|---|---|---|
| default or `"auto"` | 39% after the load | 16.7 / 15.4 / 15.2 / 15.2 | 39.0 to 39.3 s | 6.0 to 6.1 s | 17 GB |
| 5.75 | 12% | 16.2 / 15.1 / 14.4 / 14.3 | 40.1 to 42.8 s | 9.1 to 9.3 s | 11 GB |
| 9.6 | 20% | 16.1 / 14.7 / 14.0 / 14.0 | 40.0 to 40.7 s | 8.2 to 8.3 s | 14 GB |
| 13.4 | 28% | 16.5 / 14.9 / 14.3 / 14.5 | 38.0 to 38.5 s | 7.1 to 7.3 s | 18 GB |
| 16.8 | 35% | 16.7 / 15.8 / 14.9 / 15.1 | 43.7 to 43.9 s | 6.3 s | 21 GB |

- **Leave the setting at its default.** It has the shortest second turn, and it follows the free memory. A smaller number costs little speed and leaves more memory for other programs, but macOS then uses that memory for the file cache.
- **Against [oMLX](#expert-streaming-with-omlx)** with the same shares, the long prompt takes 24 to 36% less time. The story and the paragraph are 1 to 14% faster, and the copy is 1 to 6% slower.
- **The second turn takes 1.4 to 1.6 times as long as in oMLX.** oiu stops at several points of a prompt to keep the state for later turns, and every part of a prompt reads many experts again.
- **Long prompts fit.** A prompt of 46,681 tokens takes 105 s with the default settings, and the footprint peaks at 26 GB. The cache takes about 10 KB per token.
- **Longer prompt steps save the most time.** With 8 GB of experts, a prompt of 19,466 tokens takes 151 s in steps of 512 tokens, 63 s in steps of 2,048, 47 s in steps of 4,096 and 38 s in steps of 8,192. oiu chooses the step from the free memory.
- **The number of experts in memory does not change an answer.** The [cache checks](correctness.md#expert-streaming) pass on the full model, also when experts leave during an answer. Reads through the turn cache and the SSD cache stay within the noise limit.

## Expert streaming with oMLX

oMLX also streams experts, for Qwen4 and for Mistral 5 Nano. The hit rate is the share of picked experts that are in memory during the story request.

Qwen4-35B-A3B-oQ4e-mtp, with the n-gram table on the SSD:

| MTP head | Experts in memory | Story / paragraph / copy (tok/s) | First token, 21,004 tokens | Hit rate | Footprint |
|---|---|---|---|---|---|
| off | all, no streaming | 45.8 / 43.3 / 43.5 | 12.4 s | | 22 GB |
| off | 100% | 31.1 / 30.9 / 31.4 | 18.5 s | 99.2% | 22 GB |
| off | 50% | 29.4 / 28.4 / 27.2 | 19.7 s | 96.2% | 13 GB |
| off | 35% | 28.1 / 26.6 / 25.4 | 20.6 s | 92.8% | 11 GB |
| off | 25% | 26.5 / 25.5 / 23.6 | 21.4 s | 87.7% | 9.4 GB |
| off | 12.5% | 22.9 / 22.4 / 20.6 | 22.2 s | 74.4% | 7.2 GB |
| on | all, no streaming | 57.1 / 57.1 / 61.6 | 13.2 s | | 23 GB |
| on | 50% | 36.9 / 35.3 / 70.4 | 20.1 s | 95.6% | 14 GB |
| on | 35% | 34.6 / 33.3 / 58.4 | 21.2 s | 91.3% | 12 GB |

Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp), without its MTP head and image encoder, and with at most 400 answer tokens:

| Experts in memory | Story / paragraph / copy (tok/s) | First token, 19,365 tokens | Read from the SSD for that prompt | First token, second turn of the agent session | Hit rate | Footprint |
|---|---|---|---|---|---|---|
| 12% | 14.2 / 14.1 / 14.5 | 64.8 s | 330 GB | 5.7 s | 69.2% | 11 GB |
| 20% | 14.6 / 13.9 / 14.8 | 60.2 s | 293 GB | 5.3 s | 79.6% | 16 GB |
| 28% | 15.7 / 14.7 / 15.3 | 55.8 s | 257 GB | 4.9 s | 86.3% | 19 GB |
| 35% | 15.7 / 15.1 / 15.8 | 57.7 s | 263 GB | 4.5 s | 89.1% | 22 GB |

- **The mechanism costs more than the SSD reads.** With every expert of Qwen4 in memory, streaming alone lowers decode from 45.8 to 31.1 tokens per second.
- **More memory helps Mistral little.** From 12 to 35% in memory, decode gains 1.0 to 1.5 tokens per second. At 35%, a long prompt is slower than at 28%, because oMLX must give back expert memory for it.
- **Mistral writes some invalid tool calls,** in which the list of commands has no closing bracket, as in `{"commands": ["go test", "timeout_seconds": 60}`. This happened in 4 of 30 answers of the uio acceptance task, which it still passed.

### The cost of a wait and of a read

Two costs decide the speed of expert streaming, measured with `oiu-compare`:

| Cost | Result |
|---|---|
| Random reads of 1.8 MB, file cache off | 4.9 GB/s with one read at a time, 8.9 GB/s with four |
| Random reads of 3.3 MB, file cache off | 6.3 GB/s with one read at a time, 8.7 GB/s with four |
| A command buffer per step, and a wait until it ends | 0.11 to 0.15 ms extra per step |
| One command buffer with Metal shared events, and the CPU sleeps until the signal | 0.12 ms extra per step |
| One command buffer with Metal shared events, and the CPU checks the event in a loop | 0.04 to 0.07 ms extra per step |

A shared event lets the GPU pause halfway through a command buffer until the CPU has answered. It saves almost nothing by itself, because the time goes to waking the CPU thread. A loop avoids that, but keeps one CPU core busy during the answer.

### Which experts Qwen4 picks

The picks of all 40 layers for an agent session, code and prose, 43,000 tokens together. `comparisons/expert-cache.swift` replays them against a simulated memory that keeps the same number of experts per layer:

| Experts in memory | Hit rate | Experts to read per token | Layers of 40 with a read | Share of all experts to read per prompt chunk of 2,048 tokens |
|---|---|---|---|---|
| 12.5% | 71 to 74% | 82 to 93 | 32 to 33 | |
| 25% | 85 to 86% | 44 to 50 | 23 | 60 to 69% |
| 35% | 90 to 92% | 25 to 31 | 15 to 18 | 50 to 60% |
| 50% | 95 to 97% | 10 to 15 | 7 to 11 | 35 to 44% |
| 75% | 99% | 1 to 3 | 1 to 3 | |

- **Dropping the least recently used expert is good enough.** It is at most 1 point worse than a use count that fades, from 25% in memory up.
- **A better rule could at most halve the reads.** That is what a rule that knows the future would reach.
- **One pool for all layers** changes the hit rate by at most 1 point from 25% up.
- **A fixed list of popular experts helps little.** The 64 experts that the other texts use most hold 40 to 50% of the picks.
- **Almost every token needs a read.** Up to 50% in memory, fewer than 1% of the tokens find all their experts.
- **Reading ahead can work.** The experts that often follow the picks of the layer before hold 63 to 76% of the picks in the best 32 guesses, and 82 to 90% in the best 64.
- **Accepted drafts save reads.** A step of 8 tokens reads 12 to 18% fewer experts per token than 8 single steps. The simulation does not contain rejected drafts, which add reads.
- **A prompt chunk of 2,048 tokens uses 85 to 95% of the experts,** so larger chunks read less in total.

## Qwen3.5 on the MacBook Air (M1, 8 GB)

| Model | Mode | Decode (tok/s) |
|---|---|---|
| Qwen3.5-0.8B | MTP, temperature 0 | 81.0 to 81.3 |
| Qwen3.5-0.8B | MTP, temperature 0.7 | 58.1 to 62.1 |
| Qwen3.5-0.8B | 8-bit KV cache, no MTP | 76.5 to 76.6 |
| Qwen3.5-4B | no MTP | 16.4 to 17.0 |
| Qwen3.5-4B | MTP, temperature 0 | 21.9 to 22.6 |
| Qwen3.5-4B | MTP, temperature 0.7 | 20.7 to 21.5 |

The 4B model reads prompts at about 143 tokens per second here, and the 0.8B model at about 800. On the Mac mini (M6, 32 GB), the 4B model reads 1,000 tokens at 1,887 tokens per second and decodes at 40 without drafts and 65 to 164 with them.

A long run can become much slower when macOS swaps. With 16,000 tokens, the 4B model normally reads 136 to 140 tokens per second at a peak memory of 4,822 MiB.

### Against mlx-lm

- **The 0.8B model is level with mlx-lm.** oiu decodes at 70.0 to 72.3 tokens per second through its HTTP server, and mlx-lm at 71.4 to 73.6 in its own loop.
- **The 4B model on the Mac mini (M6, 32 GB) is 1 to 4% behind in decode** and 3 to 4.5% in prefill. Its peak memory is 65 to 155 MiB lower.

### Checking drafts together under a penalty

`generation_config.json` of Qwen3.5-4B sets a presence penalty of 1.5. With the MTP head, oiu checks all drafts of a step with one read from the GPU, also under a penalty. Copies are 3 to 7% faster than with one read per draft, because their steps hold many tokens. The answers are the same.

### Drafts with forced tool calls and JSON output

Requests with a forced tool call or `response_format` also use drafts. The model's scores are limited to the allowed tokens before a draft is accepted, so the output keeps to the schema. Finding the allowed tokens takes about 3% of the decode time with Qwen3.5-4B. Decode in tokens per second on the Mac mini (M6, 32 GB), without reasoning:

| Request | Qwen4-35B-A3B without drafts | With drafts | Qwen3.8-27B without drafts | With drafts | Qwen3.5-4B without drafts | With drafts |
|---|---|---|---|---|---|---|
| `tool_choice` `required`, writes a file | 41.8 to 44.0 | 65.8 to 66.6 | 7.8 to 7.9 | 14.2 to 14.4 | 42.1 | 76.3 to 79.6 |
| Named tool, writes a file | 42.5 to 43.3 | 66.2 | 7.7 to 7.8 | 14.0 to 14.4 | 41.9 to 42.0 | 77.8 to 78.4 |
| Named tool with a list of objects | 41.0 to 42.3 | 65.1 to 67.2 | 7.7 to 7.8 | 16.1 | 40.8 to 41.2 | 96.4 to 99.8 |
| JSON schema with 15 objects | 41.1 to 42.0 | 58.3 to 59.4 | 7.7 to 7.8 | 14.3 | 41.4 | 69.2 to 73.3 |

A forced call is as fast as the same call with `tool_choice` `auto`. An answer can differ from the one without drafts where two tokens are almost equally likely.

### Sampling with top-k

Requests that sample with `top_k` sort only a few blocks of the vocabulary (`common/top-k-from-best-blocks`), and not all 248,320 scores. Median time per model step at temperature 1, `top_p` 0.95 and `top_k` 20 on the Mac mini (M6, 32 GB):

| Model | Request | Full sort | Blocks |
|---|---|---|---|
| Qwen4-35B-A3B | Story | 31.8 ms | 29.3 ms |
| Qwen4-35B-A3B | Copy | 126.3 ms | 113.0 ms |
| Qwen3.5-4B | Story | 29.8 ms | 28.3 ms |
| Qwen3.5-4B | Copy | 49.5 ms | 38.2 ms |

### Fused projections in the Qwen3.5 drafter

The drafters of Qwen3.5 and Qwen3.8 keep separate projections. Fusing them, as `qwen35/fused-projections` does for the target model, gives no gain on the Mac mini (M6, 32 GB).

## What the speed patches gain

A build with only the required patches (`make PATCH_SET=required build`) against the normal build, on the Mac mini (M6, 32 GB). The long prompts are 22,358 tokens on Qwen4 and 21,133 on Qwen3.8, both in steps of 2,048 tokens. The normal build of Qwen3.8 uses 3 drafts per step:

| Model | Build | Story | Paragraph | Copy | Story, temperature 0.7 | Long prompt |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | required only | 55.5 | 53.7 | 62.6 | 50.8 | 1,186 tok/s |
| Qwen4-35B-A3B | all patches | 55.3 | 61.0 | 129.8 | 50.8 | 1,589 tok/s |
| Qwen3.8-27B | required only | 12.1 | 12.2 | 12.9 | 11.8 | 281 tok/s |
| Qwen3.8-27B | all patches | 14.7 | 17.0 | 15.3 | 18.0 | 296 tok/s |

On Qwen4, long prompts are 34% faster and a copy decodes twice as fast. On Qwen3.8, decoding is 18 to 53% faster, mostly because more drafts per step work, and long prompts are 5% faster.

## Long contexts with 16-bit and 8-bit caches

One prompt of source code per row, without drafts, on the Mac mini (M6, 32 GB), with oiu `4039a28` plus the patches `common/tensor-unit-attention-over-quantized-cache` and `common/decode-attention-over-quantized-cache`. Qwen3.5-9B reads in steps of 2,048 tokens and Qwen3.8-27B in steps of 512:

| Model | Prompt tokens | `kv_bits` | Prefill | Decode (tok/s) | Footprint after |
|---|---|---|---|---|---|
| Qwen3.5-9B | 46,265 | 16 | 60.2 s | 19.6 | 9.0 GB |
| Qwen3.5-9B | 46,265 | 8 | 60.1 s | 19.7 | 8.2 GB |
| Qwen3.5-9B | 60,569 | 16 | 83.0 s | 18.1 | 9.5 GB |
| Qwen3.5-9B | 60,569 | 8 | 83.0 s | 18.7 | 8.5 GB |
| Qwen3.8-27B | 36,704 | 16 | 137.8 s | 6.7 | 23 GB |
| Qwen3.8-27B | 36,704 | 8 | 143.4 s | 6.8 | 21 GB |

- **On the Mac mini (M6, 32 GB), the 8-bit cache costs almost no speed.** Qwen3.5-9B is level with 16 bits. Qwen3.8-27B reads prompts 4% slower, because it converts the cache to 16 bits in every step of 512 tokens, and decodes at the same speed.
- **A follow-up message in a long conversation is read about as fast with both caches.** On M5 and newer, steps of 64 tokens and more use MLX's fused attention (`common/fused-attention-for-short-prompt-steps`). About 390 new tokens on 50,000 cached ones take 0.86 s with 16 bits and 0.90 s with 8 bits on Qwen3.5-9B.
- **M1 to M4 read prompts in blocks of 64 rows,** because MLX has no fused attention for a head size of 256 there. The speed there has not been compared with 16 bits.
- **The answers stay close.** [Configuration](../reference/configuration.md#8-bit-kv-cache-kv_bits--8) has the drift per model.

### Qwen4 with an 8-bit cache

Qwen4-35B-A3B-oQ4e-mtp reads the 8-bit rows directly in its kernels (`qwen4/8-bit-key-value-cache`), also for prompts. With the MTP head, two prompts of source code per row:

| Prompt tokens | Time to the first token, 16 / 8 bits | Decode, 16 / 8 bits (tok/s) | Footprint after, 16 / 8 bits |
|---|---|---|---|
| 1,211 to 1,410 | 1.00 to 1.14 / 0.95 to 1.06 s | 52.0 to 53.3 / 54.3 to 59.8 | 20 to 21 / 20 GB |
| 4,143 to 4,801 | 3.08 to 3.24 / 2.91 to 2.98 s | 53.1 to 56.6 / 55.1 to 57.4 | 21 / 21 GB |
| 21,135 to 21,804 | 13.35 to 13.61 / 12.60 to 12.91 s | 55.2 to 56.1 / 55.8 to 57.3 | 21 to 22 / 21 GB |
| 61,993 to 65,284 | 44.20 to 45.93 / 39.61 to 41.71 s | 52.6 to 53.4 / 53.3 to 56.8 | 23 to 24 / 22 to 23 GB |
| 94,084 to 105,265 | 69.05 to 77.98 / 60.85 to 67.68 s | 50.7 to 52.5 / 52.1 to 53.4 | 24 / 23 GB |

- **Long prompts are faster in 8 bits:** 5 to 6% at 21,000 tokens, and 12 to 13% at 94,000 to 105,000. Attention on long prompts waits for memory, and the 8-bit rows are about half as large.
- **Decode is about level.**
- **The context window grows by 72%,** from 122,880 to 210,944 tokens ([calibration](#calibration)).

The change in the numbers of the model, by teacher forcing over 128 answer tokens. No top token with a clear lead changes in any row:

| Comparison | Prompt tokens | Mean difference of the answer tokens (limit) | Largest difference of the answer tokens (limit) | Largest difference of any top token (limit) |
|---|---|---|---|---|
| 8 against 16 bits | 4,000 | 0.024 (0.064) | 0.37 (1.12) | 1.94 (2.50) |
| 8 against 16 bits, steps of two tokens | 4,000 | 0.020 (0.064) | 0.33 (1.12) | 1.86 (2.50) |
| 8 against 16 bits | 24,000 | 0.007 (0.016) | 0.23 (0.41) | 2.56 (5.12) |
| 8 against 16 bits, steps of two tokens | 24,000 | 0.009 (0.016) | 0.18 (0.41) | 3.00 (5.12) |
| 8 bits, kernels against plain MLX | 4,000 | 0.020 (0.046) | 0.17 (0.69) | 3.25 (4.00) |

The uio acceptance task passes with both widths.

## Calibration

The context window that `oiu calibrate --dry-run` finds, on the MacBook Air (M1, 8 GB) for Qwen3.5-4B and on the Mac mini (M6, 32 GB) for the other models. The Qwen3.8 rows use prompt steps of 2,048 tokens, except where the row names the default of 512:

| Model | MTP | `kv_bits` | Context window | Time |
|---|---|---|---|---|
| Qwen3.5-4B-OptiQ-4bit | on | 16 | 26,624 | 540 s |
| Qwen3.5-4B-OptiQ-4bit | off | 16 | 31,744 | 957 s |
| Qwen3.5-4B-OptiQ-4bit | off | 8 | 76,800 | 2,115 s |
| Qwen4-35B-A3B-oQ4e-mtp | on | 16 | 122,880 | 155 s |
| Qwen4-35B-A3B-oQ4e-mtp | on | 8 | 210,944 | 204 s |
| Qwen4-35B-A3B-oQ4e-mtp | off | 16 | 169,984 | 188 s |
| Qwen4-35B-A3B-oQ4e-mtp, 25% of the experts in memory | on | 16 | 560,128 | 2,262 s |
| Qwen3.8-27B-OptiQ-4bit | on | 16 | 59,392 | 354 s |
| Qwen3.8-27B-OptiQ-4bit | off | 16 | 67,584 | 389 s |
| Qwen3.8-27B-OptiQ-4bit | on | 8 | 96,256 | 605 s |
| Qwen3.8-27B-OptiQ-4bit, prompt steps of 512 | on | 8 | 154,624 | 2,168 s |

- **`--thorough` finds a little more, but takes longer.** On Qwen4 it finds 128,000 tokens in 1,192 s.
- **[Expert streaming](#expert-streaming-on-qwen4) makes the window 4.6 times as large,** with `expert_memory_gb = 4.54` and `memory_guard = "aggressive"`. A prompt that fills it takes about 18 minutes.
- **Two patches enlarge the windows on the MacBook Air (M1, 8 GB).** Without `common/mtp-prefill-memory-and-last-token-logits`, the window with MTP is 8,192 instead of 26,624 tokens. Without `common/tiled-quantized-prefill-attention`, the 8-bit window is 32,768 instead of 76,800.

## Comparison table for the README

The [README](../../README.md#performance) compares oiu, oiu with only the required patches (`PATCH_SET=required`) and oMLX on two models. `comparisons/readme-bench.sh` measures every row with two server starts:

- **Programs.** oiu from commit `4f09433` for Qwen4 and from `b1a71d6` for Qwen3.8, the baseline from `1faffb7`, and oMLX 0.8.9 with INT8 prefill off, on the Mac mini (M6, 32 GB). The edits and the agent turns use oiu from commit `b1a71d6`.
- **Prompt steps.** All oiu rows of Qwen3.8 use [steps of 512 tokens](#prompt-steps-of-large-dense-models), also the baseline, so the difference shows only the patches. To repeat them with the named commits, set `prefill_step_size = 512`, because their default is 2,048.
- **Prompts.** The long prompt has 20,075 to 25,716 tokens, depending on the model and the run. The agent turn is the time to the first token of the second turn of the agent session. Memory is the footprint after the long prompt. When an answer stops inside a tool call, no text shows when the first token was ready. The time then comes from the log of the server.

What the speed patches add:

| Model | Edit | Long prompt | Agent turn |
|---|---|---|---|
| Qwen4 | 62 to 110 tok/s | 17.7 to 13.0 s | 1.09 to 0.82 s |
| Qwen3.8 | 13.4 to 44 tok/s | about level | about level |

## Start-up and memory

### Loading and unloading Qwen4

With a prompt of 1,027 tokens and an answer of 4 tokens on the Mac mini (M6, 32 GB):

| Moment | Time to the answer | Footprint |
|---|---|---|
| Before the first request | | 15 MB |
| First request after a start | 5.6 to 6.0 s | 20 GB |
| Straight after, with the prompt cached | 0.13 s | 20 GB |
| After an unload | | 65 to 250 MB |
| First request after an unload | 6.0 to 6.2 s | 20 GB |

| Part of a first request | Time |
|---|---|
| Preparing the prompt, almost all of it for the tokenizer | 0.2 s |
| Loading the model: weights 3.8 to 4.4 s, draft head 0.3 s, warm-up 0.4 s | 4.5 to 5.1 s |
| Reading the prompt | 0.8 to 1.0 s |

The load reads 21.0 GB from the SSD: all weights except the n-gram table, which is used where it is in the checkpoint file (`common/map-unaligned-tables`). Reading the same bytes without any other work takes 3.1 s. The default `model_idle_seconds` of 300 avoids this wait between two questions. After an unload, only about 21 MB is still in use. The rest is freed memory that macOS keeps ready for the process, until the daemon exits. `comparisons/load-bench.sh` measures the first table.

### Start on demand

launchd starts the daemon at the first request, and no request is lost while the daemon starts or exits. With the 0.8B model on the MacBook Air (M1, 8 GB), a request that starts the daemon gets its answer within about 1.2 s. After the idle exit no oiu process is left.

The `oiu` command-line program is 27 MB and starts in 0.01 s with 13.6 MiB of memory. The daemon `oiud` is 68 MB.

### Without a login session

A LaunchDaemon in launchd's system domain can run oiu as a normal user:

- **It gets the GPU with nobody logged in.** A request at the login window that starts the daemon gets its answer in 8.8 to 8.9 s.
- **launchd hands the socket to the user** with `SockPathOwner` and `SockPathGroup`.
- **The Mac sleeps at the login window.** A Mac that serves with nobody logged in needs a system-wide setting, such as `sudo pmset -c sleep 0`.
- **FileVault blocks a start after a restart** until a user logs in. `sudo fdesetup authrestart` unlocks the volume once, for the next restart.

### The first request after a start

oiu sets MLX's wired limit before a load, because macOS does not compress wired pages. Without the limit, macOS compresses the weights during the load, and the first request takes 3.7 to 7.7 s for 4 new tokens on the Mac mini (M6, 32 GB). The limit is not enough alone: a request 15 s after the load takes 0.62 to 7.6 s unless the [GPU stays awake](#keeping-the-gpu-awake).

### Keeping the GPU awake

Apple silicon parks the GPU after about a second without work. macOS then unwires the model's buffers, about 23.6 GB for Qwen4, and may compress them. A kernel of one element every 0.5 s keeps the GPU awake for `keep_warm_seconds` after a load or a request. The first request then takes 0.22 to 0.24 s. Decode speed is the same.

### A cold file cache

A prompt of 21,077 tokens takes 22.7 s with its n-gram rows on the SSD and 22.3 s with them in the file cache.

## Turn cache

A uio conversation of 12 steps, up to 4,725 tokens, takes 96 s of prefill with the turn cache and 408 s without it (Qwen3.5-4B, MacBook Air (M1, 8 GB)). In a conversation of up to 10,070 tokens, most steps take 1.0 to 4.5 s, while a fresh read of the last prompt alone takes 75 to 78 s.

- **A new user message costs more on Qwen3.5.** Its template renders earlier turns differently after one, so the cache goes back to the end of the previous user message. Such a step takes 12 to 35 s in this conversation. Qwen4's template does not do this.
- **A snapshot costs memory, not time.** One is about 48 MiB for Qwen3.5-4B.
- **A cancelled prompt keeps its work** up to its last snapshot.
- **Request preparation is quick.** With the Qwen4 tokenizer and template on the Mac mini (M6, 32 GB), a conversation of 185,600 tokens in about 200 messages takes 0.15 s when all its text is new. One message of 135,922 tokens with 12,000 lines takes 0.08 to 0.09 s. Both are whole `count_tokens` requests, without a loaded model.
- **The next turn only prepares what is new.** The same conversation then takes 0.03 s, also with Qwen3.5-4B, which needs 0.24 s when all text is new. Decoding and scaling a screenshot of 2560 by 1440 pixels takes about 0.035 s. It happens when the image is new, and again only when the model must read it once more. A request with ten images takes 0.03 s to prepare when they are known.

## SSD cache

Time to read the prompt of a turn of the Qwen4 agent session, when a new daemon continues from the SSD, on the Mac mini (M6, 32 GB):

| Turn | Prompt tokens | Reused | Prefill from the SSD | Prefill from memory | Fresh prefill |
|---|---|---|---|---|---|
| Test | 2,216 | 1,023 | 1.45 to 1.57 s | 1.29 to 1.37 s | |
| Explanation | 3,873 | 2,212 | 2.19 to 2.21 s | 1.79 to 1.90 s | |
| Build fix | 5,330 | 3,869 | 2.04 to 2.10 s | 1.74 to 1.81 s | |
| Rewrite | 6,307 | 5,326 | 1.46 to 1.48 s | 1.23 to 1.27 s | 6.75 s |
| Summary | 7,239 | 6,303 | 1.19 to 1.24 s | 1.05 to 1.07 s | 8.08 s |

- **Writes are short.** A write at an idle exit takes 0.0 to 0.1 s.
- **Restoring reads at close to the speed of the SSD:** 5.2 to 5.9 GB/s, where a plain read of the same files stops at 7.1 GB/s. With the files in the file cache, a restore takes 0.05 to 0.29 s.
- **Space.** A Qwen4 conversation of 27,000 tokens takes about 0.7 GB, plus 0.3 to 0.4 GB for the points it can resume from. About four of them fit in the default budget of 5 GB.
- **A very long conversation resumes too.** After a restart, the next turn of a conversation of 111,810 tokens needs the model load and 0.8 s of prefill, against 82.9 s for a fresh read.

The time of `DiskCache.load` and of a write, with files outside the file cache:

| Cache shape | Tokens | Files | Restore from the SSD | Write | Of which `fsync` |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | 32,768 | 0.74 GB | 0.14 s | 0.12 to 0.14 s | 0.02 s |
| Qwen4-35B-A3B | 65,536 | 1.41 GB | 0.26 to 0.27 s | 0.23 to 0.24 s | 0.03 s |
| Qwen3.8-27B | 32,768 | 2.30 GB | 0.39 s | 0.31 to 0.33 s | 0.02 to 0.03 s |
| Qwen3.8-27B | 65,536 | 4.45 GB | 0.75 to 0.76 s | 0.79 to 0.86 s | 0.07 s |

The caches in this table hold random numbers in the attention shapes of the two models, plus one point file with recurrent states, without the Qwen4 indexer and the MTP head.

### Memory or SSD

When both hold a part of the conversation, oiu picks the one with the shorter predicted time:

| Model and Mac | The SSD holds more by | Chosen | Time | The other way |
|---|---|---|---|---|
| Qwen4, Mac mini (M6, 32 GB) | 169 tokens | SSD | 0.55 s | 0.55 s |
| Qwen4, Mac mini (M6, 32 GB) | 9,741 tokens | SSD | 0.59 s | 6.53 s |
| Qwen3.5-4B, MacBook Air (M1, 8 GB) | 13 tokens | memory | 0.65 s | 0.99 s |
| Qwen3.5-4B, MacBook Air (M1, 8 GB) | 94 tokens | SSD | 0.78 s | 1.02 s |
| Qwen3.5-4B, MacBook Air (M1, 8 GB) | 7,934 tokens | SSD | 0.57 s | 55.16 s |

## Real uio runs

### uio with Qwen4 on the Mac mini (M6, 32 GB)

uio writes a small Go module with checks in 193 s and 11 turns: two packages by two parallel subagents, and then a `main.go`. Decode runs at 50 to 85 tokens per second, and nearly every request reuses the cache. A subagent waits at most 18 s for the model.

- **Smaller models are weaker agents.** Qwen3.5-9B writes the same module, but with broken tool calls. The Go code of Qwen3.5-4B does not compile.
- **Set uio's `tools.timeout_seconds` high.** uio stops a Bash command after 60 s by default, and a queued subagent is a Bash command.

### uio's evaluation tasks

`tools/eval` in uio runs 10 small tasks, one attempt each, with a context window of 40,960 tokens:

| Model | `kv_bits` | Passed |
|---|---|---|
| Qwen4-35B-A3B-oQ4e-mtp | 16 | 10 of 10 |
| Qwen3.8-27B-OptiQ-4bit | 16 | 8 of 10 |
| Qwen3.8-27B-OptiQ-4bit | 8 | 8 of 10 |
| Qwen3.5-9B-OptiQ-4bit | 16 | 7 of 10 |
| Qwen3.5-9B-OptiQ-4bit | 8 | 6 of 10 |

One attempt per task cannot separate two settings that differ by one task. The task `patch-numbered-edit` fails for most models, because its own script calls `printf '--- %s ---\n'`, which `sh` on macOS refuses.

## Correctness

[Correctness checks](correctness.md) explains the method: a difference may be up to twice the noise.

`PromptCacheCorrectnessTests` on real models on the Mac mini (M6, 32 GB). Each cell holds the largest difference and the noise:

| Model | Memory and SSD hit | Branch | Image hit | Other image | MTP |
|---|---|---|---|---|---|
| Qwen3.5-4B-OptiQ-4bit | 0.25 / 0.25 | 0.23 / 0.35 | 0.24 / 0.24 | 0.25 / 0.37 | 0.13 / 0.19 |
| Qwen3.5-9B-OptiQ-4bit | 0.25 / 0.56 | 0.12 / 0.50 | 0.25 / 0.31 | 0.21 / 0.51 | 0.37 / 0.25 |
| Qwen3.8-27B-OptiQ-4bit | 0.25 / 0.31 | 0.43 / 0.67 | 0.25 / 0.47 | 0.25 / 0.37 | 0.19 / 0.13 |
| Qwen4-35B-A3B-oQ4e-mtp | 1.90 / 1.44 | 1.36 / 2.35 | 1.47 / 2.49 | 2.33 / 2.87 | 2.56 / 2.44 |
| Muse-Glimmer-1.5-30B-MLX-4bit | 0.25 / 0.27 | 0.13 / 0.16 | 0.20 / 0.25 | 0.24 / 0.30 | no head |
| Muse-Glimmer-1.5-30B-oQ4e, with Meta's draft model | 0.19 / 0.41 | 0.12 / 0.30 | 0.38 / 0.20 | 0.33 / 0.22 | 0.22 / 0.32 |

The cache of Muse Glimmer is exact: a fresh read that splits the prompt at the same positions gives the same numbers bit for bit, so its differences are only the rounding of other chunk sizes.

Teacher forcing against mlx-lm, with 256 answer tokens and prompt chunks of 512 tokens:

| Model and conversation | Largest difference (limit) | Changed top tokens |
|---|---|---|
| Qwen3.5-0.8B, conv03 | 0.50 (0.97) | 0 |
| Qwen3.5-0.8B, conv08 | 0.65 (1.25) | 0 |
| Qwen3.5-4B, conv03 | 2.00 (3.25) | 0 |
| Muse-Glimmer-1.5-30B-MLX-4bit, conv06 (7,154 tokens, 64 answer tokens) | 0.92 (2.27) | 0 |

- **Qwen3.8 passes too,** on conv03 and conv08, with answer steps of 1 and 2 tokens.
- **Qwen4 is checked against itself,** because mlx-lm cannot load it in 32 GB. With its prompt kernels, the largest difference from a run without them is 3.13 over 4,000 prompt tokens (limit 3.75), and no top token changes. Decode steps of 8 and 16 tokens also pass.
- **The final norms and rotary of the Qwen4 attention pass narrowly.** The largest difference for the fixed answer is 0.622 with prompt chunks of 2,048 tokens. The limit is 1.19 with the noise that [correctness](correctness.md) asks for (chunks of 512 and 4,096 tokens), but 0.575 with the noise between chunks of 512 and 2,048.
- **Muse Glimmer checks up to 16 tokens in one step** with its [draft model](#muse-glimmer-with-a-draft-model). Steps of 2, 4, 8 and 16 tokens change no top token. With steps of 16, one answer token differs by 1.87, just above its limit of 1.84. All other differences stay within their limits.
- **A greedy text with MTP can differ from one without it.** Every place where they part is a tie, or a lead of one bfloat16 step.
- **Copies without a head can change a greedy text too.** A file edit is the same with and without copies on Muse Glimmer and Qwen3.8. On Qwen3.5-9B, the texts part at a tie. On Qwen4, they part where the first token leads by 0.375, which is below the noise in the first table.

### Chat templates

oiu's rendering gives the same text and the same tokens as Python `transformers` for all conversations in `Tests/Fixtures/conversations/` that both can render. Qwen's template refuses the one with a `system` message in the middle, so oiu turns that message into a user message. mlx-swift-lm's own path differs in every conversation with tools, because swift-jinja sorts the keys of plain Swift dictionaries.

For Qwen4, the tokens equal those of the checkpoint's own encoder for all six session turns and four effort requests.

### Checkpoints without tokenizer.json

Qwen4-35B-A3B-oQ4e-mtp ships only `tiktoken.model`. With the tokenizer that oiu derives from it, and the template from `oiu models template`, the greedy answers are byte-identical to those with a separate `tokenizer.json`.

### Image answers against oMLX

oiu's greedy answers to three images, scored by oMLX on the same weights (0.8.9 for Muse Glimmer, 0.8.8 for the others). Both engines expand every image to the same number of tokens:

| Model | Mean difference | Largest difference (limit), screenshot / diagram / photo |
|---|---|---|
| Qwen4-35B-A3B-oQ4e-mtp | 0.027 to 0.036 | 0.45 (0.88) / 0.92 (3.14) / 0.81 (1.13) |
| Qwen3.8-27B-OptiQ-4bit | 0.006 to 0.014 | 0.38 (0.25) / 0.12 (0.21) / 0.09 (0.28) |
| Muse-Glimmer-1.5-30B-oQ4e | 0.0002 or less | 0.003 (0.001) / 0.001 (0.001) / 0.006 (0.001) |
| Muse-Glimmer-1.5-30B-MLX-4bit | 0.005 to 0.010 | 0.25 (0.07) / 0.08 (0.03) / 0.16 (0.02) |

Some answers miss the strict check at a few positions. The mean differences are small, and the one changed top token has a lead of only 0.25, so nothing points to an error in the image path. Qwen4, Qwen3.8 and Muse Glimmer describe all three images correctly, except for one letter.

### Completing in the middle of code

Each model fills the same 10 gaps in oiu's own Swift, shell and Markdown files through `suffix` in `/v1/completions`, with at most 160 tokens. "Same text" ignores spaces and line breaks at the ends. A different text can still be right, so the last column says more about the use in an editor.

| Model | Same text | Ended by itself | What the other answers look like |
|---|---|---|---|
| Qwen3.8-27B-OptiQ-4bit | 4 | 10 | Fit in the place, with other names or words |
| Qwen3.5-9B-OptiQ-4bit | 0 | 7 | Mostly fit in the place, with wrong details |
| Qwen3.5-4B-OptiQ-4bit | 0 | 4 | Often repeat the text after the gap |
| Qwen4-35B-A3B-oQ4e-mtp | 1 | 6 | Repeat the start of the line, and write on past the gap |

oiu does not offer `suffix` for Qwen4 for this reason. Its model card does not describe the order of the tokens.

### Embeddings

`/v1/embeddings` against `mlx_embeddings` 0.1.0 on the Mac mini (M6, 32 GB). All three models pass:

| Model | Largest difference (limit) | Lowest cosine similarity (limit) |
|---|---|---|
| Qwen3-Embedding-0.6B-4bit-DWQ | 0.0032 (0.0051) | 0.99983 (0.99962) |
| Qwen3-Embedding-4B-4bit-DWQ | 0.0019 (0.0051) | 0.99979 (0.99954) |
| Qwen3-Embedding-8B-4bit-DWQ | 0.0040 (0.0069) | 0.99988 (0.99979) |

A request with many inputs, on the same Mac:

| Inputs | 0.6B model | 4B model |
|---|---|---|
| 100 texts of 28 tokens | 0.20 s | 1.3 s |
| 100 texts of 183 tokens | 1.2 s | 7.9 s |
| 99 texts of 183 tokens and one of 7,400 | 2.0 s | 13 s |

The peak footprint is 1.5 GB for the 0.6B model and 3.5 GB for the 4B model. oiu runs the inputs in groups of similar length with at most 1,024 tokens, and a longer input alone. Larger groups are slower: with 4,096 tokens, the 4B model needs 10 to 45% more time.

## Decision

oiu is built on mlx-swift-lm because its templates and answers are correct and because it uses less memory. On the MacBook Air (M1, 8 GB), it reads 16,000 tokens with the 4B model, where oMLX runs out of memory at 8,000. Speed is not the reason: the decode speeds of the engines are within about 10% of each other.

## Slower alternatives

oiu avoids these designs and settings, because they are slower or fail. Decode on Qwen4:

- **More than one draft.** A second draft is accepted 58 to 60% of the time and a round then takes 39.5 instead of 31.9 ms, so it only breaks even.
- **Drafting over the whole vocabulary.** It accepts the same drafts as the 65,536 most common tokens and is 3 to 9% slower.
- **Shorter matches for copies without the head's agreement.** They gain 2.5% on the agent session and lose 4 to 6% on prose.
- **A GPU lookup in the file-backed n-gram table.** Metal makes every buffer it binds resident, so each step reads whole 80 MB shards. The lookup runs on the CPU, and its read-back costs about 1.4 ms per round.
- **Larger command buffers and a higher memory limit.** Both are level or slower.

Prompts on Qwen4:

- **Other layouts of the block attention.** Two queries per tile, fewer exchanges between simdgroups, and scoring all head dimensions in each simdgroup are slower. One large tensor operation does not compile.
- **The portable attention kernels (`qwen4/prompt-attention-kernels`).** They are slower than MLX on the Mac mini (M6, 32 GB) and no faster on the MacBook Air (M1, 8 GB), so `qwen4/prompt-attention-simdgroup` and `qwen4/prompt-attention-nax` take their place.
- **Tensor-unit kernels on M1.** They fail the numerical checks there.
- **Hyper-connection kernels on M1.** They are 4 to 6% slower than MLX, so these kernels run only on M5 and newer.
- **`madvise` for the n-gram rows.** It is about 6% slower than the reading threads at 21,000 tokens.

Memory and loading:

- **Reading the checkpoint past the file cache (`F_NOCACHE`).** The load takes 24 to 26 s instead of 9 to 10 s.
- **Reading the SSD cache files ahead of MLX.** Reading them with 4 or 8 threads, or asking the kernel with `F_RDADVISE`, makes a restore 6 to 35% slower, because the data then passes through memory twice. MLX's own four threads already keep the SSD busy.
- **Turning off MLX's graph compilation.** Both Swift and Python are 5 to 6% slower without it.
