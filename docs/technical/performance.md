# Performance

This page holds the current speed, memory and correctness results of `oiu`, compared with Python `mlx-lm` and oMLX. It also lists the [slower alternatives](#slower-alternatives) that oiu avoids. [Correctness checks](correctness.md) describes the tools. Raw output stays local in the git-ignored `comparisons/out/`. An oiu commit that is not in this repository belongs to its private history.

## Current numbers at a glance

| Metric | Model and Mac | Result | Details |
| --- | --- | --- | --- |
| Qwen4 decode | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | 55 to 130 tok/s, level with or faster than oMLX | [Qwen4](#qwen4-on-the-mac-mini-m6-32-gb) |
| Qwen4 long prompts (21,000 to 32,000 tokens) | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | 1,547 to 1,584 tok/s, 2 to 5% behind oMLX without INT8 prefill | [Prompt attention](#tensor-unit-attention-based-on-omlx) |
| Qwen3.8 INT8 prefill (opt-in) | Qwen3.8-27B-OptiQ-4bit, Mac mini (M6, 32 GB) | Prompts 20 to 25% faster | [INT8 dense products](#int8-prefill-with-mlxs-dense-products) |
| Muse Glimmer INT8 prefill (opt-in) | Muse-Glimmer-1.5-30B-oQ4e, Mac mini (M6, 32 GB) | Prompts 17 to 24% faster | [INT8 prefill](#int8-prefill-on-muse-glimmer) |
| Qwen4 INT8 prefill (opt-in) | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | Long prompts 10 to 13% faster | [INT8 prefill](#int8-prefill-on-qwen4) |
| Qwen4 longest prompt | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | 97,877 to 107,636 tokens, 27% more than oMLX | [Maximum context](#maximum-usable-context-against-omlx) |
| Qwen4 with 25% of its experts in memory (opt-in) | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | 9.5 instead of 22 GB, 25 to 65 tok/s | [Expert streaming](#expert-streaming-on-qwen4) |
| Qwen4 resume from the SSD | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | 1.2 s, against 8.1 s for a fresh read of 7,239 tokens | [SSD cache](#ssd-cache) |
| Qwen3.8 decode, `mtp_drafts` 3 | Qwen3.8-27B-OptiQ-4bit, Mac mini (M6, 32 GB) | 14.3 to 27.7 tok/s, about 7.9 without drafts | [Drafts per step](#choosing-the-number-of-drafts-per-step) |
| Muse Glimmer decode without drafts | Muse-Glimmer-1.5-30B-oQ4e, Mac mini (M6, 32 GB) | 8.7 to 9.1 tok/s, level with oMLX. A long prompt took 16 to 24% less time than in oMLX on the same day, and oMLX varies by about as much between days | [Muse Glimmer](#muse-glimmer-15-on-the-mac-mini-m6-32-gb) |
| Muse Glimmer decode with Meta's draft model | Muse-Glimmer-1.5-30B-oQ4e, Mac mini (M6, 32 GB) | 13 to 22 tok/s on prose, 54 to 56 on file edits, about 9 without drafts | [Draft model](#muse-glimmer-with-a-draft-model) |
| Qwen3.5 decode with MTP | 0.8B / 4B, MacBook Air (M1, 8 GB) | 81 / 22 tok/s | [Qwen3.5](#qwen35-on-the-macbook-air-m1-8-gb) |
| 8-bit KV cache | Qwen3.5-4B, MacBook Air (M1, 8 GB) | 46.9% smaller, context window 76,800 instead of 31,744 tokens | [8-bit caches](#long-contexts-with-16-bit-and-8-bit-caches) |
| Qwen4 8-bit KV cache | Qwen4-35B-A3B-oQ4e-mtp, Mac mini (M6, 32 GB) | Context window 210,944 instead of 122,880 tokens, and long prompts 5 to 13% faster | [Qwen4 with an 8-bit cache](#qwen4-with-an-8-bit-cache) |
| Idle memory under launchd | Any model | About 0 MB, against about 415 MB for oMLX in headless mode | [Start on demand](#start-on-demand) |

## Setup

| Item | Value |
|---|---|
| MacBook Air (M1, 8 GB) | Apple M1, 8 GB of memory, macOS 27.2.1. It has no fan, so long runs can slow down from heat. |
| Mac mini (M6, 32 GB) | Apple M6 with a 12-core GPU, 32 GB of memory, macOS 27.2.1. The GPU working set is 26.8 GB with the macOS default (`iogpu.wired_limit_mb` 0). |
| mlx-swift-lm | `4ad9076` with the patches in `patches/`, mlx-swift 0.33.1, MLX `cfc675e` (0.32.5). Sections that used another commit say so. The project pins `0566fdf`, which performs the same within the noise. |
| mlx-lm | 0.32.2 with MLX 0.32.5 (Homebrew) on the MacBook Air (M1, 8 GB), 0.32.3.dev8 (from oMLX) on the Mac mini (M6, 32 GB) |
| oMLX | 0.8.6rc1 for speed, 0.8.8 for image and embedding answers, 0.8.9 for expert streaming |

Most runs use these requests at temperature 0 (`comparisons/requests/`): a 400-token **story**, a **paragraph** answer to a prompt of about 4,000 tokens with repeated text, an **edit** that makes four changes in a 154-line Swift file without reasoning and writes the whole file, and a **copy**, which asks to rename a variable that the shown 160-line file does not contain, so the model repeats the file until the limit of 1,200 tokens. The **agent session** is six turns of a made-up uio conversation (`Tests/Fixtures/qwen4-session/`). Only one program held a model at a time. Unless a section says otherwise, the numbers are from December 2026.

## Qwen4 on the Mac mini (M6, 32 GB)

Qwen4-35B-A3B-oQ4e-mtp, 22 December 2026, default settings with `mtp_drafts` 1. The oMLX numbers use the same requests and the same Mac, on another day and with version 0.8.6rc1. The edit row is from 28 December 2026 for both programs, with oMLX 0.8.9:

| Request | oiu (tok/s) | oMLX (tok/s) |
|---|---|---|
| Story | 55.3 | 53.5 to 57.1 |
| Paragraph | 61.0 | 45.1 to 52.5 |
| Edit | 109.5 to 109.7 | 100.2 to 103.2 |
| Copy | 129.8 | 118.8 to 119.0 |

oMLX 0.8.9 ends the copy after 291 tokens, at 60.2 to 61.1 tok/s.

- **It fits.** The model loads in 5.0 to 5.5 s, after about 0.7 s for the tokenizer ([details](#loading-and-unloading-qwen4)), and takes 20 GB. The peak is 23 to 24 GB with prompts of up to 32,000 tokens. The 13.3 GB n-gram table stays in the checkpoint file. Without the file-backed table, the footprint reaches 31 GB within 5 seconds.
- **Agent turns are level with oMLX on most turns.** With the same prompts, the session decoded at 48 to 99 tokens per second in oiu and at 57 to 105 in oMLX. oMLX is 13% faster on the change turn and 2 to 5% on the rewrite.
- **Memory bandwidth limits decode.** A step of one token reads about 2.9 GB of weights at about 113 GB/s, and a step of 8 tokens reads about 6.9 GB at the same rate. So a step gets cheaper only when it reads fewer bytes, which needs another checkpoint. A round with one draft takes about 31 ms, of which about 28.5 ms is the verify step. The GPU is busy for 92% of the time.
- **The MTP head drafts as well as oMLX's head.** On the same 384 positions, oiu's first draft was right 331 times and oMLX's 329 times.
- **Copies carry the edits.** A step can check up to 15 tokens copied from the conversation. The model accepted 985 of 991 copied tokens in the copy request. A copy runs only when the head's guess is its first token, which removes most rejected copies.

These parts give the most speed:

| Part | Effect |
|---|---|
| Leaving the file-backed table out of MLX's memory limit | Decode at 43 instead of 24 tok/s, because the GPU does not wait for memory that is never used |
| The MTP head with one draft | Decode about a third faster |
| Copies from the conversation | Repeating a file twice as fast |
| Building MLX with `NDEBUG`, and keeping its pool of freed buffers | 8 to 11% faster decode |
| Sending decode layers to the GPU in groups of 8 (`qwen4/decode-layer-groups`) | 2 to 5% faster decode |

### Qwen4 decode hot path

`qwen4/decode-hot-path` reads the n-gram rows of a decode step directly on the CPU, instead of through about 40 MLX operations (21 December 2026, three runs per cell):

| MTP head | Request | Patch off (tok/s) | Patch on (tok/s) |
|---|---|---|---|
| on | Story | 53.2 to 55.3 | 54.9 to 55.7 |
| on | Paragraph | 59.3 to 60.1 | 56.2 to 60.5 |
| on | Copy | 126.8 to 127.2 | 128.9 to 130.2 |
| on | After 33,891 tokens | 55.4 to 55.8 | 55.9 to 56.1 |
| off | Story | 43.1 to 43.2 | 43.0 to 43.1 |
| off | After 33,891 tokens | 40.6 to 40.7 | 40.6 to 40.8 |

Repeating a file gains about 2.5%, because a wide copy step reads 256 rows. The rest moves within the noise. The predictions are the same bit for bit.

### Tensor-unit attention based on oMLX

Time to the first token of a cold prompt, 20 December 2026, with `iogpu.wired_limit_mb` at 28,672 (`qwen4/prompt-attention-nax`):

| Build | 21,004 tokens | 31,580 tokens |
|---|---|---|
| Without the attention kernel | 15.0 s | 22.4 s |
| With it (the default) | 13.26 to 13.33 s | 20.37 to 20.41 s |

oMLX read almost the same prompts (21,001 and 31,618 tokens) in 12.70 to 12.86 s and 19.80 to 20.09 s without INT8 prefill, and in 11.41 s and 17.91 to 17.99 s with it. So oMLX is 2 to 5% faster without INT8 prefill and 14 to 17% faster with it. At 1,125 tokens, oiu took 0.83 s and oMLX 0.61 to 0.81 s.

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

- **The block attention is limited by its memory reads.** Each call reads about 8.6 GB of gathered keys and values. Other kernel layouts are slower ([slower alternatives](#slower-alternatives)).
- **The first prompt after a load is as fast as the next ones.** Wide MTP steps compile only after the engine has been idle for 1 s. Four prompts of about 1,400 tokens took 0.82 to 0.88 s each.
- **More prefetch threads do not help.** 1 to 32 threads for the n-gram rows give the same times, even with a cold file cache.

### INT8 prefill on Qwen4

On Qwen4, `int8_prefill` runs the routed experts (`qwen4/int8-prefill-experts`, based on oMLX) and the [large dense products](#int8-prefill-with-mlxs-dense-products) with 8-bit activations. One build with the setting off and on, on the Mac mini (M6, 32 GB) (27 December 2026). Each row is one prompt:

| Prompt tokens | 16-bit prefill | `int8_prefill` | Change |
|---|---|---|---|
| 3,791 | 2.26 s | 2.03 s | -10% |
| 4,189 | 2.91 s | 2.25 s | -23% |
| 4,282 | 2.70 s | 2.49 s | -8% |
| 22,068 | 13.81 s | 12.37 s | -10% |
| 22,517 | 14.54 s | 13.12 s | -10% |
| 24,336 | 15.44 s | 13.60 s | -12% |
| 34,048 | 22.60 s | 19.73 s | -13% |
| 36,800 | 24.50 s | 21.63 s | -12% |
| 39,161 | 25.94 s | 23.10 s | -11% |

The row of 4,189 tokens is an outlier: its 16-bit time comes from the first run of the series, and the other short prompts gain 8 to 10%. The experts alone save 5 to 8% of the same prompts above 20,000 tokens. In oMLX, INT8 prefill saves 10 to 15%.

Teacher forcing over 4,000 prompt and 128 answer tokens, against 16-bit prefill. The limits come from the difference between chunks of 512 and 2,048 tokens:

| Measure | Difference | Limit |
|---|---|---|
| Mean of the answer tokens | 0.026 | 0.064 |
| Largest of the answer tokens | 0.39 | 1.12 |
| Largest of any top token | 2.44 | 2.50 |

No top token with a clear lead changed, so Qwen4 passes the full check in [correctness](correctness.md). The last measure is only just below its limit.

### INT8 prefill with MLX's dense products

MLX has its own INT8 path for dense products, which oiu adds to the pinned MLX with a [patch](../../patches/mlx/int8-dense-products.md). `int8_prefill` turns it on for Qwen3.5, Qwen3.8 and [Qwen4](#int8-prefill-on-qwen4). One build with the setting off and on, on the Mac mini (M6, 32 GB) (27 December 2026). Each row is one prompt, read with the [default step](#prompt-steps-of-large-dense-models) of the model (512 tokens for Qwen3.8, 2,048 for Qwen3.5):

| Model | Prompt tokens | 16-bit prefill | `int8_prefill` | Change |
|---|---|---|---|---|
| Qwen3.8-27B-OptiQ-4bit | 1,232 | 4.34 s | 3.39 s | -22% |
| Qwen3.8-27B-OptiQ-4bit | 1,495 | 5.02 s | 3.92 s | -22% |
| Qwen3.8-27B-OptiQ-4bit | 4,162 | 14.20 s | 10.85 s | -24% |
| Qwen3.8-27B-OptiQ-4bit | 4,165 | 14.45 s | 10.85 s | -25% |
| Qwen3.8-27B-OptiQ-4bit | 20,208 | 71.92 s | 56.52 s | -21% |
| Qwen3.8-27B-OptiQ-4bit | 20,292 | 71.31 s | 56.83 s | -20% |
| Qwen3.5-9B-OptiQ-4bit | 1,379 | 1.49 s | 1.09 s | -27% |
| Qwen3.5-9B-OptiQ-4bit | 1,495 | 1.62 s | 1.18 s | -27% |
| Qwen3.5-9B-OptiQ-4bit | 4,015 | 4.35 s | 3.08 s | -29% |
| Qwen3.5-9B-OptiQ-4bit | 4,165 | 4.17 s | 3.11 s | -25% |
| Qwen3.5-9B-OptiQ-4bit | 21,098 | 24.27 s | 18.10 s | -25% |
| Qwen3.5-9B-OptiQ-4bit | 21,424 | 24.92 s | 18.42 s | -26% |

Decode stays 16-bit. Teacher forcing over 4,000 prompt and 128 answer tokens, against 16-bit prefill with the same prompt chunks. The limits come from the difference between chunks of 512 and 2,048 tokens:

| Model | Prompt chunk | Mean difference of the answer tokens (limit) | Largest difference of the answer tokens (limit) | Largest difference of any top token (limit) |
|---|---|---|---|---|
| Qwen3.8-27B-OptiQ-4bit | 2,048 | 0.010 (0.014) | 0.13 (0.16) | 1.12 (1.37) |
| Qwen3.8-27B-OptiQ-4bit | 512 | 0.012 (0.014) | 0.12 (0.16) | 0.81 (1.37) |
| Qwen3.5-9B-OptiQ-4bit | 2,048 | 0.008 (0.015) | 0.14 (0.24) | 0.81 (0.50) |
| Qwen3.5-9B-OptiQ-4bit | 512 | 0.012 (0.015) | 0.11 (0.24) | 0.75 (0.50) |
| Qwen3.5-4B-OptiQ-4bit | 2,048 | 0.013 (0.024) | 0.17 (0.18) | 0.749 (0.749) |

- **Qwen3.8-27B and Qwen3.5-4B pass the full check** in [correctness](correctness.md). Qwen3.5-4B is only just within its limits.
- **Qwen3.5-9B misses one limit.** The answer tokens stay within their limits. The largest difference of any top token does not, but every difference above that limit belongs to a token with a probability below 0.1%.
- **No top token with a clear lead changed** on any of the three. At most two near ties flipped per row, with a lead of at most 0.125.

The path helps large products and slows down small ones, so oiu uses it only for weights of at least 4,194,304 values ([patch](../../patches/mlx/int8-large-products-only.md)). This is the median time of one product for 2,048 rows, over three runs:

| Product | 16-bit | INT8 | Change |
|---|---|---|---|
| Qwen4 `q_proj`, `in_proj_qkv` (2,048 to 8,192) | 3.61 ms | 2.67 ms | -26% |
| Qwen4 `in_proj_z` (2,048 to 4,096) | 1.92 ms | 1.51 ms | -21% |
| Qwen4 `o_proj`, `out_proj` (4,096 to 2,048) | 1.94 ms | 1.63 ms | -16% |
| Qwen4 `k_proj`, `v_proj` (2,048 to 512) | 0.34 ms | 0.40 to 0.42 ms | +16 to 22% |
| Qwen4 indexer `index_qk_proj` (2,048 to 640) | 0.40 ms | 0.46 ms | +14% |
| Qwen4 shared expert `gate`, `up`, `down` | 0.34 to 0.36 ms | 0.36 to 0.43 ms | +7 to 22% |
| Qwen4 hyper-connection `input_mix_weight_down` (8,192 to 256) | 0.73 to 0.76 ms | 1.06 to 1.07 ms | +40 to 47% |
| Qwen3.8-27B `down_proj` (17,408 to 5,120) | 41.4 ms | 19.9 to 20.1 ms | -51 to -52% |
| Qwen3.8-27B `gate_proj`, `up_proj` (5,120 to 17,408) | 19.4 to 21.1 ms | 14.5 to 15.2 ms | -25 to -28% |

Without the limit, the small products of the two measured Qwen4 layers would take back 0.90 of 1.66 ms and 1.14 of 1.24 ms. The limit comes from every dense product of two layers of Qwen4, Qwen3.8-27B, Qwen3.5-9B and Qwen3.5-4B, with 512 and 2,048 rows:

| Values in the weight | Time with the INT8 path |
|---|---|
| Up to 2.6 million | 4% less to 42% more |
| 4.2 to 5.2 million | 0 to 10% less |
| 8.4 million and more | 13 to 52% less |

On Qwen3.8-27B and Qwen3.5-9B every product that can use the path is above the limit. The dense products of a Qwen3.8-27B layer take 37 to 41% less time together.

### Qwen4 prompt attention on Apple M1 to M4

These GPUs have no tensor units, so `qwen4/prompt-attention-simdgroup` uses `simdgroup_matrix` kernels. Milliseconds per call at Qwen4's shapes on the MacBook Air (M1, 8 GB), with 2,048 rows and 20,000 cached tokens (21 December 2026):

| Part | MLX | `qwen4/prompt-attention-simdgroup` |
|---|---|---|
| Norms and rotary | 4.33 | 2.07 |
| Indexer (scores and top-k) | 47.61 | 22.62 |
| Attention, picks as in a real prompt | 96.34 | 82.65 |
| Total | 154.23 | 107.78 |

- The rows come from two runs, so they do not add up exactly to the total. The total is 1.43 times faster.
- The fused expert kernels (`qwen4/prompt-expert-kernels`) are 6.3% faster for gate and up, and 8.9% faster for down, at 2,048 rows. At 512 rows MLX is faster, so they only run from 64 routes per expert.

### Maximum usable context against oMLX

Longest prompts that passed three times with up to 512 answer tokens, with the macOS default wired limit and a fresh server per try:

| | oiu | oMLX |
|---|---|---|
| Longest passing prompts | 97,877 to 107,636 tokens | 76,634 to 86,506 tokens |
| Decode at that length | 49.1 to 54.3 tok/s (66,000 to 108,000 tokens) | 32.5 to 44.2 tok/s (66,000 to 87,000 tokens) |
| Prefill at that length | 906 to 1,058 tok/s | 1,076 to 1,239 tok/s |

Both stop at the GPU working set, not at the system memory. A prompt above the limit gets 503 `insufficient_memory`, and the next request runs normally. [Calibration](#calibration) finds the limit.

### Alternating Qwen4 conversations

Two conversations of up to about 23,000 tokens took turns for five turns each, with the default prompt cache of 2 GB (22 December 2026). The daemon does not count the n-gram table as GPU memory, so both conversations stay in memory: all 8 later turns continued from memory, and nothing went to the SSD between turns. With the table counted, every switch would move a conversation out.

Four conversations of 32,000 to 38,000 tokens with `cache_memory_mb` 8192 also passed. The footprint reached 24 GB, and swap did not grow.

### Room for the answer

A client such as uio sends the whole context window as `max_tokens`. Two conversations of about 21,000 tokens took turns for four turns each, with the window as `max_tokens` and answers of at most 84 tokens (`comparisons/alternate-conversations.sh`, 27 December 2026, Mac mini (M6, 32 GB)). The table compares room for `max_tokens` with [room for the longest recent answer](architecture.md#memory-pressure), as the time to the first token of a turn after the first:

| Model | SSD cache | Room for `max_tokens` | Room for the longest recent answer |
|---|---|---|---|
| Qwen4-35B-A3B, limit of 48,012 tokens | on | 0.23 to 0.40 s | 0.21 to 0.23 s |
| Qwen4-35B-A3B, limit of 48,012 tokens | off | 0.21 to 0.23 s for one conversation, 13.0 to 13.1 s for the other | 0.21 to 0.22 s |
| Qwen3.8-27B, no calibration | on | 0.78 to 1.50 s, three moves to the SSD | 0.74 to 1.14 s, no moves |

- **The SSD cache hides most of the cost.** Without it, a conversation that leaves memory must be read again.
- **Qwen4 without a calibration does not change.** Three conversations stay in memory both ways.
- **An answer that outgrows its room moves the other conversation out in time.** With the same limit, an answer of 13,223 tokens passed its reservation of 4,096 tokens. The other conversation went to the SSD during that answer, which then went on to its end.

### Expert streaming on Qwen4

`expert_memory_gb` keeps a part of the experts in memory and reads the others from the SSD. Measured with `Qwen4-35B-A3B-oQ4e-mtp` on the Mac mini (M6, 32 GB) with the requests of `comparisons/readme-bench.sh`, without INT8 prefill (28 December 2026). Each number is the mean of two runs, each on a fresh server. All experts are 18.1 GB. The peak is the largest footprint of a run.

macOS keeps recently read parts of the checkpoint in free memory (the file cache), so many reads do not reach the SSD. In the rows without file cache, a trial build bypassed it. They show the speed when other programs use the rest of the memory.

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

- **Streaming itself costs the most while memory is free.** With half of the experts in memory, 96% of the used experts of the story request are there already, and decode still loses 31 to 35% without the MTP head. Every layer waits for the router, and the layers no longer go to the GPU in groups.
- **The share in memory matters when no memory is free.** In the story request, 87% of the used experts are in memory at a share of 25%, 93% at 35% and 96% at 50%.
- **Long prompts take 1.3 to 1.6 times as long.** A prompt step uses almost every expert of a layer, so a longer step reads less in total. oiu chooses the step from the free memory, which gave 8,192 tokens in these runs. At 25%, the long prompt then reads 43 GB of experts.
- **Against [oMLX](#expert-streaming-with-omlx)** with the same shares and the file cache in use, the long prompt takes 10 to 12% less time. Decode is level to 12% faster without the MTP head. With it, the story and the paragraph are 6 to 17% faster, and the edit is between 2% slower and 15% faster.
- **The number of experts in memory does not change a bit.** The logits of 128 answer tokens after a prompt of 6,000 tokens were equal with 128, 64 and 12 of the 256 experts per layer in memory. This holds for prompt steps of 100, 512 and 2,048 tokens, for answer steps of 1, 2 and 16 tokens, for INT8 prefill and without the prompt kernels. After 20,000 tokens in steps of 8,192, the logits were equal with 128 and 64 experts.
- **`mtp_drafts = 1` is the best setting here too.** Up to 2 drafts per step changes the speed by -6 to +4%. Up to 5 makes the story and the paragraph 3 to 14% slower, because a rejected draft also reads experts that no answer token needs.
- **Steps of 8,192 tokens stay within the noise.** Against steps of 2,048 tokens, over 256 answer tokens after 20,000 prompt tokens, the largest difference is 2.12 with a limit of 4.00, and no top token changes.

The length of the prompt step and the pool of freed buffers decide the peak. The long prompt with 25% of the experts in memory, without the MTP head and the file cache (one run each):

| Prompt step | First token | Read from the SSD | Peak, pool of 1 GB | Peak, pool up to the GPU working set |
|---|---|---|---|---|
| 2,048 | 37.4 s | 137 GB | 11 GB | 13 GB |
| 4,096 | 27.0 s | 79 GB | 12 GB | 16 GB |
| 8,192 | 20.8 s | 43 GB | 14 GB | 24 GB |
| 16,384 | 19.0 s | 30 GB | 19 GB | 24 GB |

The larger pool gains no speed, so oiu keeps it at 1 GB with streamed experts.

**`"auto"` costs no speed while all experts fit.** The same requests on fresh servers, mean of two runs each, with `memory_guard = "aggressive"`:

| MTP head | `expert_memory_gb` | Story / paragraph / edit (tok/s) | First token, 21,060 tokens | Footprint, peak |
|---|---|---|---|---|
| off | 0 | 43.4 / 42.6 / 43.2 | 13.6 s | 21 GB, 23 GB |
| off | `"auto"` | 43.8 / 42.9 / 43.4 | 13.5 s | 21 GB, 23 GB |
| on | 0 | 56.6 / 61.4 / 109.5 | 13.7 s | 22 GB, 24 GB |
| on | `"auto"` | 56.6 / 61.5 / 109.5 | 13.8 s | 22 GB, 24 GB |

- **A change of the size** takes 0.3 to 1.1 s when experts leave, because the others are copied. During an answer, the pause is as long, and the answer keeps the same tokens with and without the MTP head. Growing back to all experts takes 3 to 7 s, because the missing ones are read from the SSD.
- **A prompt that needs the room** makes the experts shrink before it starts. With `"auto"`, a prompt of 202,288 tokens fits. With all experts in memory, [calibration](#calibration) finds a context window of 122,880 tokens.

When a prompt fills the memory, more room for experts means less room for a long prompt step. Two sizes with the MTP head, a cold prompt and then the answer after it, mean of two runs each:

| Experts per layer | First token, 202,288 tokens | Read from the SSD | Answer (tok/s) | First token, 22,268 tokens | Answer (tok/s) |
|---|---|---|---|---|---|
| 105 (7.5 GB) | 222 s | 264 GB | 29.2 | 24.6 s | 32.0 |
| 173 (12.3 GB) | 258 s | 458 GB | 32.1 | 24.8 s | 36.2 |

So oiu gives room to the long step only for prompts with at least 65,536 new tokens. The value lies between the two measured lengths.

## Qwen3.8-27B on the Mac mini (M6, 32 GB)

- **Memory.** The model loads in 5.0 to 6.2 s and holds 17 GB. After a prompt of 21,066 tokens it holds 20 GB, or 21 to 22 GB with the MTP head.
- **Prefill.** About 260 tokens per second on long prompts: 21,049 tokens took 80 to 81 s, against 76 to 77 s in oMLX 0.8.9 (27 December 2026).
- **Decode without drafts.** 7.5 to 7.9 tokens per second, level with oMLX. Each token reads about 19 GB of weights, so memory bandwidth is the limit. oMLX cannot use the MTP head of this checkpoint, because it does not read `optiq/mtp.safetensors`.
- **uio completes its task in the default working set.** At a context window of 59,392 tokens and with two parallel subagents, the task took 17 minutes and 26 seconds and 24 requests, and memory peaked at 24.3 GB. [Architecture](architecture.md#memory-pressure) describes how the daemon limits MLX's pool of freed buffers and the memory of recurrent states.

### Choosing the number of drafts per step

Tokens per second, with the accepted share of the drafts (22 December 2026). "Chosen per step" uses upstream's `MTPBlockSizer`, which compares the measured time of each step width with the share of drafts that passed:

| `mtp_drafts` | Story | Paragraph | Copy | Story, temperature 0.7 |
|---|---|---|---|---|
| off | about 7.9 | about 7.9 | about 7.9 | about 7.9 |
| 1 | 12.3 (68%) | 13.9 (73%) | 18.0 (83%) | 12.9 (75%) |
| 3, fixed | 14.7 (44%) | 17.0 (54%) | 15.3 (48%) | 14.7, 18.0 (47%, 63%) |
| up to 3, chosen per step | 14.3 (41%) | 16.9 (54%) | 27.7 (73%) | 16.4 (55%) |
| up to 7, chosen per step | 14.6 (32%) | 16.6 | 23.6 (55%) | 15.7 (36%) |

- **`mtp_drafts` 3 is the best setting for Qwen3.8.** It is 16 to 54% faster than the default of 1. The default stays 1, because Qwen4 does not gain from more drafts.
- **The same request can give another text.** The step widths follow measured times, and bfloat16 rounding differs per width. So two runs can part where two tokens are almost equally likely. For the same reason, `seed` does not reproduce an answer with `mtp_drafts` above 1.

## Muse Glimmer 1.5 on the Mac mini (M6, 32 GB)

A dense 30B model, so every token reads all the weights. Requests through the daemon at temperature 0, one run each (23 December 2026):

| | Muse-Glimmer-1.5-30B-MLX-4bit | Muse-Glimmer-1.5-30B-oQ4e |
|---|---|---|
| Load | 3.6 s | 3.5 s |
| Weights without / with the vision encoder | 15.7 / 19.5 GB | 16.7 / 20.6 GB |
| Decode | 6.5 to 9.6 tok/s | 6.8 to 9.1 tok/s |
| Next turn, 14,114 of 14,130 tokens reused | 0.60 s | 0.62 s |

- **The effort decides the waiting time.** One small riddle took 137 and 121 reasoning tokens at `low`, and 623 and 674 at `xhigh`, the default. That is about 25 against 75 to 107 seconds.
- **Both follow a tool task.** Each listed a folder, read a file and answered in three requests. Both described the three images in `comparisons/images/` correctly.
- **A large image and a long text fit together.** A prompt of 32,852 tokens, of which 4,096 are one image of 1,792 by 1,792 pixels, peaked at 24 GB with oQ4e, within the default working set of 26.8 GB.
- **oiu needs less memory than oMLX for long text.** oiu loads the vision encoder only for images, so a text prompt of 19,101 tokens peaks at 19 GB with oQ4e. oMLX 0.8.9 holds 20 GB before the prompt, and its memory guard stopped the same prompt at 17,440 tokens while other programs were open.

oiu against oMLX 0.8.9 on Muse-Glimmer-1.5-30B-oQ4e, two alternating server starts each (27 December 2026). oMLX ran without its image encoder (`skip_vision_encoder`) and without INT8 prefill:

| Request | oiu | oMLX |
|---|---|---|
| Story | 9.0 to 9.1 tok/s | 8.9 to 9.0 tok/s |
| Paragraph | 8.8 to 9.0 tok/s | 8.9 tok/s |
| Copy | 8.7 to 8.8 tok/s | 8.7 to 8.8 tok/s |
| Time to the first token, prompt of 4,169 tokens | 13.2 to 13.6 s | 17.2 to 18.8 s |
| Time to the first token, prompt of 18,922 tokens | 66.8 to 72.4 s | 85.8 to 87.9 s |
| Time to the first token, second turn of the agent session | 4.8 to 5.3 s | 4.4 to 4.5 s |
| Footprint after the long prompt | 17 GB | 17 GB |

- **Decode is level.** Memory bandwidth limits both programs.
- **Long prompts are faster in oiu**, because it reads them in [steps of 512 tokens](#prompt-steps-of-large-dense-models). The speed of oMLX varies between days: on 25 December 2026 it read a prompt of 19,101 tokens in 71.5 to 72.2 s.
- **The second turn is 7 to 20% slower in oiu.** oMLX has prompt kernels for this model that oiu does not have: for quantised products, for the sliding window, and for normalisation.

### Prompt steps of large dense models

oiu reads the prompts of dense models with a hidden size of at least 5,120 in steps of 512 tokens, also on Macs where the default is 2,048. A set `prefill_step_size` always wins. Seconds per prompt on the Mac mini (M6, 32 GB), one run each (27 December 2026):

| Model (hidden size) | Prompt tokens | `int8_prefill` | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| Muse-Glimmer-1.5-30B-oQ4e (6,656) | 19,617 | off | | 66.2 | 75.7 | 98.0 |
| Muse-Glimmer-1.5-30B-oQ4e (6,656) | 19,617 | on | | 51.3 | 56.4 | 64.9 |
| Muse-Glimmer-1.5-30B-oQ4e (6,656) | 22,729 | off | 73.9 | 75.8 | | |
| Muse-Glimmer-1.5-30B-oQ4e (6,656) | 22,729 | on | 58.6 | 58.8 | | |
| Qwen3.8-27B-OptiQ-4bit (5,120) | 11,430 | off | 40.1 | 39.7 | | 47.5 |
| Qwen3.8-27B-OptiQ-4bit (5,120) | 11,430 | on | 30.8 | 30.9 | | 31.6 |
| Qwen3.8-27B-OptiQ-4bit (5,120) | 13,300 | off | | 45.5 | 50.6 | 54.5 |
| Qwen3.5-9B-OptiQ-4bit (4,096) | 11,430 | off | 12.7 | 12.7 | 12.1 | 12.7 |
| Qwen3.5-9B-OptiQ-4bit (4,096) | 11,430 | on | 9.9 | 9.8 | 9.2 | 9.3 |
| Qwen4-35B-A3B-oQ4e-mtp (2,048, with experts) | 25,672 | off | 26.0 | 21.1 | 17.1 | 16.9 |
| Qwen4-35B-A3B-oQ4e-mtp (2,048, with experts) | 25,672 | on | 25.2 | 19.6 | 15.5 | 15.0 |

- **Large products lose speed with many rows.** One product of 2,048 rows takes up to 6.5 times as long as one of 512 rows on Muse Glimmer, and 5 to 5.7 times for the 8-bit products of Qwen3.8. Equal speed would be 4 times. The cause is not known.
- **Experts need long steps.** Each expert gets only a few rows of a short step, so Qwen4 needs 25 to 31% more time with 512 than with 2,048.
- **The step size can change an answer.** It changes the rounding, as another chunk size does in the [correctness](correctness.md) checks. The copy request on Qwen3.8 decodes at 15.6 tok/s after steps of 512 and at 18.1 after steps of 2,048, because the model then reasons for 955 instead of 801 tokens and copies less of the file.

### Muse Glimmer with a draft model

Muse-Glimmer-1.5-30B-oQ4e with Meta's draft model `Muse-Glimmer-1.5-30B-assistant` on the Mac mini (M6, 32 GB), at temperature 0 (`comparisons/readme-bench.sh`, 27 and 28 December 2026, oMLX 0.8.9). The first four rows are complete answers at low effort, of 960 to 2,770 tokens. Each value is one server start. oiu read the prompts in steps of 2,048 tokens. The default of [512](#prompt-steps-of-large-dense-models) reads long prompts faster. oMLX ran without its image encoder and without INT8 prefill, and both programs quantise the draft model to 4 bits:

| | oiu, no drafts | oiu, up to 3 | oiu, up to 7 | oiu, up to 15 (default) | oMLX, no drafts | oMLX with drafts |
|---|---|---|---|---|---|---|
| Story, tok/s | 8.9 | 14.7, 14.5 | 21.4, 21.2 | 15.4, 21.6 | 9.1 | 12.2, 12.1 |
| Paragraph, tok/s | 8.9 | 12.5, 12.8 | 12.6, 12.8 | 13.0, 12.8 | 8.9 | 14.2, 13.5 |
| Edit, tok/s | 8.9 | 24.1, 24.4 | 39.6, 40.1 | 54.1, 55.7 | 8.9 | 54.0, 55.7 |
| Copy, tok/s | 8.8 | 27.1, 27.0 | 46.6, 46.7 | 82.4, 81.0 | 8.9 | 81.5, 80.4 |
| First token, 18,922 tokens | 81.6 s | 78.7 s | 81.8, 81.1 s | 81.6, 82.2, 81.7 s | 84.8 s | 84.7, 85.8 s |
| First token, second turn of the agent session | 5.2 s | 5.3 s | 5.3, 5.3 s | 5.3, 5.3, 5.3 s | 4.4 s | 4.3, 4.5 s |
| Footprint after the long prompt | 17 GB | 20 GB | 20 GB | 20 GB | 17 GB | 20 GB |

- **The gain depends on the text.** Prose is 1.4 to 2.4 times as fast as without drafts, and a changed file 6 times. The speed on edits and copies equals that of oMLX.
- **The whole block is the best limit.** Each step chooses how many of the 15 drafts it checks, from the measured times and the share that passed. A lower `mtp_drafts` makes edits and copies slower, and does not make prose clearly faster.
- **The speed varies between runs,** because the choice follows measured times. So the same request can also give another text, and stories differ in length and speed ([why](#choosing-the-number-of-drafts-per-step)).
- **Prompts take as long as without drafts,** and the draft model takes about 3 GB.

### INT8 prefill on Muse Glimmer

`int8_prefill` runs the [large dense products](#int8-prefill-with-mlxs-dense-products) of Muse Glimmer with 8-bit activations. MLX's kernel does not read 5-bit weights. In the oQ4e checkpoint, 98 products have those and stay 16-bit. One build with the setting off and on, on the Mac mini (M6, 32 GB) with Muse-Glimmer-1.5-30B-oQ4e (27 December 2026). Each row is one prompt:

| Prompt tokens | 16-bit prefill | `int8_prefill` | Change |
|---|---|---|---|
| 1,276 | 4.07 s | 3.37 s | -17% |
| 1,542 | 5.45 s | 4.30 s | -21% |
| 3,801 | 13.72 s | 10.38 s | -24% |
| 3,849 | 13.36 s | 10.45 s | -22% |
| 18,319 | 62.54 s | 48.25 s | -23% |
| 18,683 | 62.24 s | 48.52 s | -22% |

Teacher forcing over 4,000 prompt and 128 answer tokens, against 16-bit prefill with the same prompt chunks. The limits come from the difference between chunks of 512 and 2,048 tokens:

| Text | Prompt chunk | Mean difference of the answer tokens (limit) | Largest difference of the answer tokens (limit) | Largest difference of any top token (limit) |
|---|---|---|---|---|
| C++ sources | 512 | 0.055 (0.171) | 4.64 (16.31) | 4.64 (16.31) |
| C++ sources | 2,048 | 0.045 (0.171) | 3.18 (16.31) | 3.18 (16.31) |
| C++ headers | 512 | 0.010 (0.022) | 0.32 (1.32) | 4.25 (6.75) |
| C++ headers | 2,048 | 0.020 (0.022) | 1.19 (1.32) | 4.97 (6.75) |

No top token with a clear lead changed, so both texts pass. The high limits of the first text come from one token. Its log-probability lies between -1.7 and -13.1 in six 16-bit runs with different chunk sizes, so the model itself is not stable there. With chunks of 2,048 tokens, the other 127 answer tokens differ by 0.020 on average, against 0.022 between two chunk sizes.

### Muse Glimmer in uio

The uio acceptance task passes at every effort: a Go module with two parallel subagents, on Muse-Glimmer-1.5-30B-oQ4e (uio 0.1.1-rc.4, one run each, 27 December 2026). The totals cover the main agent and the subagents:

| Effort | Passed | Time | Requests | Generated tokens | Of which reasoning | Prefill in total |
|---|---|---|---|---|---|---|
| `low` | yes | 571 s | 14 | 4,543 | 76 | 49 s |
| `medium` | yes | 985 s | 24 | 7,866 | 870 | 80 s |
| `xhigh` (default) | yes | 1,391 s | 21 | 11,406 | 4,448 | 78 s |

- **Decode takes most of the time.** It is 90 to 94% of each run, at 8.7 to 8.9 tokens per second.
- **`low` is enough for this task.** `xhigh` took 2.4 times as long for the same result.

## Expert streaming with oMLX

Expert streaming keeps a share of a model's experts in memory and reads the others from the SSD when the router picks them. [oiu does this for Qwen4](#expert-streaming-on-qwen4). These runs use oMLX 0.8.9 on the Mac mini (M6, 32 GB), one server start each, without INT8 prefill (27 December 2026). The hit rate is the share of picked experts that were in memory during the story request.

Qwen4-35B-A3B-oQ4e-mtp, with the n-gram table on the SSD in every run:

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

- **The mechanism costs more than the SSD reads.** With every expert of Qwen4 in memory, streaming alone lowers decode from 45.8 to 31.1 tokens per second. Going from 100% to 25% in memory then takes off another 4.6.
- **More memory helps Mistral little.** From 12 to 35% in memory, decode gains 1.0 to 1.5 tokens per second.
- **35% is too much for long prompts of Mistral.** oMLX had to give back 3.75 GB of expert memory to make room for the prompt, so it was slower than 28%.
- **Swap stayed level** in every streamed run. It grew by 221 MB during the Qwen4 run with the MTP head and without streaming. Two other runs with those settings gave the same speeds within 3%, so the row stands.

Both models pass the uio acceptance task on oMLX: a Go module with two parallel subagents, at effort `high` (uio 0.1.1-rc.4, one run each). Mistral ran with 35% of its experts in memory. Qwen4 ran with its MTP head and without expert streaming:

| Model | Passed | Time | Dropped tool calls |
|---|---|---|---|
| Mistral 5 Nano | yes | 1,105 s | 4 of 30 answers |
| Qwen4-35B-A3B | yes | 132 s | 0 |

- **Mistral writes invalid tool calls.** In all four dropped calls, the list of commands has no closing bracket before the next argument, as in `{"commands": ["go test", "timeout_seconds": 60}`. So the model is wrong, and not oMLX's parser. Mistral started a subagent again when the first one had written no files.
- **This task does not show that Mistral is the better model.** Qwen4 solves it too, in about an eighth of the time.

The two basic costs, measured with `oiu-compare`:

| Cost | Result |
|---|---|
| Random reads of 1.8 MB, file cache off | 4.9 GB/s with one read at a time, 8.9 GB/s with four |
| Random reads of 3.3 MB, file cache off | 6.3 GB/s with one read at a time, 8.7 GB/s with four |
| Waiting for the GPU after each of 28 small steps | 0.10 ms extra per step |
| Waiting for the GPU after each of 40 small steps | 0.13 ms extra per step |

A Metal shared event lets the GPU pause halfway through a command buffer until the CPU has answered. `oiu-compare event-wait` times this in plain Metal, with chains of 28 and 40 steps on the Mac mini (M6, 32 GB) (28 December 2026, macOS 27.2). A step takes 0.07 ms with `--work 500` and 0.53 ms with `--work 4000`. The ranges cover two runs of each:

| How the CPU gets a result of every step | Extra per step |
|---|---|
| A command buffer per step, and a wait until it ends | 0.11 to 0.15 ms |
| One command buffer with shared events, and the CPU sleeps until the signal | 0.12 ms |
| One command buffer with shared events, and the CPU checks the event in a loop | 0.04 to 0.07 ms |

So the event itself saves almost nothing. The time goes to waking the CPU thread, and a loop avoids that but keeps one CPU core busy during the answer.

These costs give an estimate for a decode step of Qwen4 with 25% of its experts in memory, without the MTP head: 21.8 ms for the model itself, 5.2 ms for 40 waits and 8.5 ms to read 72 MB. That is 35 ms, or about 28 tokens per second, against 26.5 measured in oMLX. This is a calculation. It takes oMLX's own time without streaming as the time of the model, and it assumes that no read overlaps with GPU work.

### Which experts Qwen4 picks

The picks of all 40 layers of Qwen4-35B-A3B-oQ4e-mtp for three texts of 43,000 tokens together: an agent session, code and prose (27 December 2026). `comparisons/expert-cache.swift` replays them against a simulated memory that keeps the same number of experts per layer. Its hit rates are close to those of oMLX in the table above. The ranges cover the three texts, for answers of one token per step:

| Experts in memory | Hit rate | Experts to read per token | Layers of 40 with a read | Share of all experts to read per prompt chunk of 2,048 tokens |
|---|---|---|---|---|
| 12.5% | 71 to 74% | 82 to 93 | 32 to 33 | |
| 25% | 85 to 86% | 44 to 50 | 23 | 60 to 69% |
| 35% | 90 to 92% | 25 to 31 | 15 to 18 | 50 to 60% |
| 50% | 95 to 97% | 10 to 15 | 7 to 11 | 35 to 44% |
| 75% | 99% | 1 to 3 | 1 to 3 | |

- **The two practical rules are close.** Dropping the least recently used expert is 0 to 3 points worse than a use count that fades, and at most 1 point from 25% up.
- **A better rule could halve the reads.** A rule that knows the future would read 22 to 25 experts per token at 25% in memory, 11 to 15 at 35% and 4 to 6 at 50%. No real rule can reach that, so it only shows how much room there is.
- **One pool for all layers** changes the hit rate by at most 1 point from 25% up, and loses 1 to 2 points at 12.5%.
- **A fixed list of popular experts helps little.** The 64 experts that the other texts use most hold 40 to 50% of the picks.
- **Almost every token needs a read.** Up to 50% in memory, fewer than 1% of the tokens find all their experts.
- **Reading ahead can work.** The experts that often follow the picks of the layer before hold 63 to 76% of the picks in the best 32 guesses, and 82 to 90% in the best 64.
- **Accepted drafts save reads.** A step of 8 tokens reads 12 to 18% fewer experts per token than 8 single steps, but it reads them all at once: 6 to 7 times as many as a step of one token. Rejected drafts add reads, and the simulation does not contain them.
- **A prompt chunk uses most experts:** 85 to 95% of them for 2,048 tokens. So larger chunks read less in total.

## Qwen3.5 on the MacBook Air (M1, 8 GB)

Decode of 128 tokens (21 December 2026):

| Model | Mode | Decode (tok/s) |
|---|---|---|
| Qwen3.5-0.8B | MTP, temperature 0 | 81.0 to 81.3 |
| Qwen3.5-0.8B | MTP, temperature 0.7 | 58.1 to 62.1 |
| Qwen3.5-0.8B | 8-bit KV cache, no MTP | 76.5 to 76.6 |
| Qwen3.5-4B | no MTP | 16.4 to 17.0 |
| Qwen3.5-4B | MTP, temperature 0 | 21.9 to 22.6 |
| Qwen3.5-4B | MTP, temperature 0.7 | 20.7 to 21.5 |

The 4B model reads prompts at about 143 tokens per second here, and the 0.8B model at about 800. On the Mac mini (M6, 32 GB), the 4B model reads 1,000 tokens at 1,887 tokens per second and decodes at 40 without drafts and 65 to 164 with them.

### Against mlx-lm

- **The 0.8B model is level with mlx-lm.** oiu decoded at 70.0 to 72.3 tokens per second through its HTTP server, and mlx-lm at 71.4 to 73.6 in its own loop (20 December 2026, mlx-swift-lm `dd9d655b`).- **The 4B model on the Mac mini (M6, 32 GB) is 1 to 4% behind in decode** and 3 to 4.5% in prefill, at an older commit. Peak memory was 65 to 155 MiB lower in Swift.

### Long prompt repeatability

On the MacBook Air (M1, 8 GB), the 4B model reads 16,000 tokens at 135.6 to 139.9 tokens per second in five of six runs, with a peak memory of 4,822 MiB. The sixth run reached only 66 tokens per second, while macOS swapped heavily. Its cause is unknown.

### Checking drafts together under a penalty

`generation_config.json` of Qwen3.5-4B sets a presence penalty of 1.5. oiu checks all drafts of a step with one read from the GPU, also under a penalty. Without this, each draft waits for the GPU on its own. Decode of Qwen3.5-4B-OptiQ-4bit in tokens per second, on the Mac mini (M6, 32 GB), at temperature 0 with the penalty (27 December 2026, three daemon starts each, story twice per start):

| Prompt | Checked one by one | Checked together |
|---|---|---|
| Story | 60.0 to 65.8 | 64.2 to 65.9 |
| Paragraph | 69.0 to 70.1 | 67.5 to 70.3 |
| Copy | 154.8 to 160.9 | 165.3 to 165.7 |

The answers are the same. The copy gains 3 to 7%, because its steps hold many copied tokens. At the default sampling, each answer differs, and the difference in speed is smaller than the spread between answers.

### Drafts with forced tool calls and JSON output

Requests with a forced tool call or `response_format` also use drafts. The model's scores are limited to the allowed tokens before a draft is accepted, so the output keeps to the schema. Decode in tokens per second on the Mac mini (M6, 32 GB), at temperature 0 without reasoning (27 December 2026, two runs each):

| Request | Qwen4-35B-A3B without drafts | With drafts | Qwen3.8-27B without drafts | With drafts | Qwen3.5-4B without drafts | With drafts |
|---|---|---|---|---|---|---|
| `tool_choice` `required`, writes a file | 41.8 to 44.0 | 65.8 to 66.6 | 7.8 to 7.9 | 14.2 to 14.4 | 42.1 | 76.3 to 79.6 |
| Named tool, writes a file | 42.5 to 43.3 | 66.2 | 7.7 to 7.8 | 14.0 to 14.4 | 41.9 to 42.0 | 77.8 to 78.4 |
| Named tool with a list of objects | 41.0 to 42.3 | 65.1 to 67.2 | 7.7 to 7.8 | 16.1 | 40.8 to 41.2 | 96.4 to 99.8 |
| JSON schema with 15 objects | 41.1 to 42.0 | 58.3 to 59.4 | 7.7 to 7.8 | 14.3 | 41.4 | 69.2 to 73.3 |

A forced call is as fast as the same call with `tool_choice` `auto`. Six of the twelve answers are the same with and without drafts. The other six split at words that mean nearly the same, such as a population of 5.4 or 5.5 million. That fits a near tie between two tokens, which wider steps can turn. All answers that ended within 600 tokens keep to their schema.

### Sampling with top-k

Requests that sample with `top_k` sort only a few blocks of the vocabulary (`common/top-k-from-best-blocks`). Without the patch, each row sorts all 248,320 scores twice. Decode at temperature 1, `top_p` 0.95 and `top_k` 20 on the Mac mini (M6, 32 GB) (27 December 2026, three seeds, two runs each). The answers of the two builds differ, so the time per model step is the fairer number:

| Model | Request | Tokens/s, full sort | Tokens/s, blocks | Median step, full sort | Median step, blocks |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | Story | 47.2 to 51.4 | 49.1 to 53.1 | 31.8 ms | 29.3 ms |
| Qwen4-35B-A3B | Copy | 110.5 to 118.7 | 124.9 to 136.7 | 126.3 ms | 113.0 ms |
| Qwen3.5-4B | Story | 54.1 to 56.7 | 57.0 to 60.2 | 29.8 ms | 28.3 ms |
| Qwen3.5-4B | Copy | 228.8 to 245.4 | 175.8 to 339.2 | 49.5 ms | 38.2 ms |

Copies gain most, because their steps hold many copied tokens. The lowest value of the Qwen3.5-4B copies comes from an answer with fewer accepted copies.

### Fused projections in the Qwen3.5 drafter

Fusing the projections of the Qwen3.5 and Qwen3.8 drafters, as `qwen35/fused-projections` does for the target model, gives no gain on the Mac mini (M6, 32 GB): the best runs differ by at most 0.7% on the 4B, 9B and 27B models. So the drafters keep separate projections.

## What the speed patches gain

A build with only the required patches (`make PATCH_SET=required build`) against the normal build, on the Mac mini (M6, 32 GB) (22 December 2026, one run each). The long prompts are 22,358 tokens on Qwen4 and 8,450 on Qwen3.8, both in steps of 2,048 tokens:

| Model | Build | Story | Paragraph | Copy | Story, temperature 0.7 | Long prompt |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | required only | 55.5 | 53.7 | 62.6 | 50.8 | 1,186 tok/s |
| Qwen4-35B-A3B | all patches | 55.3 | 61.0 | 129.8 | 50.8 | 1,589 tok/s |
| Qwen3.8-27B | required only | 12.1 | 12.2 | 12.9 | 11.8 | 250 tok/s |
| Qwen3.8-27B | all patches | 14.7 | 17.0 | 15.3 | 18.0 | 249 tok/s |

On Qwen4, long prompts are 34% faster and a copy decodes twice as fast. On Qwen3.8, decoding is 18 to 53% faster, mostly because more drafts per step work, and prompts do not change.

## Long contexts with 16-bit and 8-bit caches

One prompt of source code per row, in steps of 2,048 tokens and without drafts, on the Mac mini (M6, 32 GB) (22 December 2026):

| Model | Prompt tokens | `kv_bits` | Prefill | Decode (tok/s) | Footprint after |
|---|---|---|---|---|---|
| Qwen3.5-9B | 44,090 | 16 | 55.7 s | 19.5 | 8.8 GB |
| Qwen3.5-9B | 44,090 | 8 | 67.9 s | 16.7 | 8.0 GB |
| Qwen3.5-9B | 57,600 | 16 | 78.6 s | 18.1 | 11 GB |
| Qwen3.5-9B | 57,600 | 8 | 94.3 s | 14.6 | 8.4 GB |
| Qwen3.8-27B | 34,553 | 16 | 146.0 s | 6.7 | 22 GB |
| Qwen3.8-27B | 34,553 | 8 | 161.5 s | 6.1 | 20 GB |

- **The 8-bit cache helps to fit a longer prompt, not to answer faster.** Prompts take 11 to 22% longer, and decoding is 9 to 19% slower.
- **The answers stay close.** Over 127 answer positions, 4 top tokens changed on the 0.8B model and 2 on the 4B model. [Configuration](../reference/configuration.md#8-bit-kv-cache-kv_bits--8) has the drift per model.

### Qwen4 with an 8-bit cache

Qwen4-35B-A3B-oQ4e-mtp reads the 8-bit rows directly in its kernels (`qwen4/8-bit-key-value-cache`), so it does not follow the pattern above. One build at both widths, with the MTP head, on the Mac mini (M6, 32 GB) (25 and 27 December 2026). Each row is one prompt of source code:

| Prompt tokens | Time to the first token, 16 / 8 bits | Decode, 16 / 8 bits (tok/s) | Footprint after, 16 / 8 bits |
|---|---|---|---|
| 1,211 | 1.00 / 0.95 s | 53.3 / 59.8 | 21 / 20 GB |
| 1,410 | 1.14 / 1.06 s | 52.0 / 54.3 | 20 / 20 GB |
| 4,143 | 3.24 / 2.91 s | 53.1 / 57.4 | 21 / 21 GB |
| 4,801 | 3.08 / 2.98 s | 56.6 / 55.1 | 21 / 21 GB |
| 21,135 | 13.35 / 12.60 s | 55.2 / 55.8 | 22 / 21 GB |
| 21,804 | 13.61 / 12.91 s | 56.1 / 57.3 | 21 / 21 GB |
| 61,993 | 44.20 / 39.61 s | 53.4 / 56.8 | 23 / 22 GB |
| 65,284 | 45.93 / 41.71 s | 52.6 / 53.3 | 24 / 23 GB |
| 94,084 | 69.05 / 60.85 s | 52.5 / 53.4 | 24 / 23 GB |
| 105,265 | 77.98 / 67.68 s | 50.7 / 52.1 | 24 / 23 GB |

- **Long prompts are faster in 8 bits.** Prompts of about 21,000 tokens take 5 to 6% less time, prompts of 62,000 to 65,000 tokens 9 to 10% less, and prompts of 94,000 to 105,000 tokens 12 to 13% less. Attention on long prompts waits for memory, and the 8-bit rows are about half as large.
- **Decode is about level.** Nine of the ten prompts decoded faster in 8 bits. The answers differ in text and in accepted drafts, so small differences say little.
- **The context window grows by 72%.** [Calibration](#calibration) finds 210,944 tokens in 8 bits, against 122,880 in 16 bits.

Teacher forcing over 128 answer tokens. The limit is twice the difference between prompt chunks of 512 and 2,048 tokens. No top token with a clear lead changed in any row. One to four near ties flipped per row, with a lead of at most 0.5, and another prompt chunk size alone flips five at 4,000 tokens and one at 24,000:

| Comparison | Prompt tokens | Mean difference of the answer tokens (limit) | Largest difference of the answer tokens (limit) | Largest difference of any top token (limit) |
|---|---|---|---|---|
| 8 against 16 bits | 4,000 | 0.024 (0.064) | 0.37 (1.12) | 1.94 (2.50) |
| 8 against 16 bits, steps of two tokens | 4,000 | 0.020 (0.064) | 0.33 (1.12) | 1.86 (2.50) |
| 8 against 16 bits | 24,000 | 0.007 (0.016) | 0.23 (0.41) | 2.56 (5.12) |
| 8 against 16 bits, steps of two tokens | 24,000 | 0.009 (0.016) | 0.18 (0.41) | 3.00 (5.12) |
| 8 bits, kernels against plain MLX | 4,000 | 0.020 (0.046) | 0.17 (0.69) | 3.25 (4.00) |

Both widths pass the uio acceptance task: a Go module with two parallel subagents, at effort `high` (uio 0.1.1-rc.4, one run each, 27 December 2026). The totals cover the main agent and the subagents:

| `kv_bits` | Passed | Time | Requests | Generated tokens | Prefill in total | Decode per request (tok/s) |
|---|---|---|---|---|---|---|
| 8 | yes | 117 s | 18 | 5,456 | 10.2 s | 56 to 88 |
| 16 | yes | 201 s | 25 | 8,001 | 13.7 s | 53 to 110 |

The main agent did not compact its context in either run. The difference in time does not come from the cache width: the 16-bit run wrote 47% more tokens, and it also waited for `sleep` commands that the model started itself.

## Calibration

`oiu calibrate --dry-run` on Qwen3.5-4B on the MacBook Air (M1, 8 GB), and on the other models on the Mac mini (M6, 32 GB) with a working set of 26.8 GB. The Qwen3.8 rows use prompt steps of 2,048 tokens, and not the default of 512:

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
| Qwen3.8-27B-OptiQ-4bit | on | 8 | 86,016 | 1,330 s |

- **`--thorough` finds a little more, but takes longer.** On Qwen4 it found 128,000 tokens in 1,192 s, against 122,880 in 155 s.
- **[Expert streaming](#expert-streaming-on-qwen4) makes the window 4.6 times as large,** with `expert_memory_gb = 4.54` and `memory_guard = "aggressive"`. The largest prompt that fit had 559,616 tokens and took 1,084 s with its answer. The first try, with 622,080 tokens, ran out of GPU memory.
- **Two patches enlarge the windows on the MacBook Air (M1, 8 GB).** Without `common/mtp-prefill-memory-and-last-token-logits`, the window with MTP is 8,192 instead of 26,624 tokens. Without `common/tiled-quantized-prefill-attention`, the 8-bit window is 32,768 instead of 76,800.

## Comparison table for the README

The [README](../../README.md#performance) compares oiu, oiu with only the required patches (`PATCH_SET=required`) and oMLX on two models. `comparisons/readme-bench.sh` measured every row with two server starts:

- **Programs.** oiu from commit `4f09433` for Qwen4 and from `b1a71d6` for Qwen3.8, the baseline from `1faffb7`, and oMLX 0.8.9 with INT8 prefill off, on the Mac mini (M6, 32 GB) with `iogpu.wired_limit_mb` at 0. The edits and the agent turns use oiu from commit `b1a71d6`.
- **Dates.** The edits and the agent turns are from 28 December 2026. The same goes for all numbers of the two oiu rows of Qwen3.8. The other Qwen4 numbers of the two oiu rows are from 25 December 2026, and the other oMLX numbers are from 27 December 2026.
- **Prompt steps.** All oiu rows of Qwen3.8 use [steps of 512 tokens](#prompt-steps-of-large-dense-models), also the baseline, so the difference shows only the patches. Both named commits have a default of 2,048, so a repeat with them needs `prefill_step_size = 512`.
- **Prompts.** The long prompt has 20,075 to 25,716 tokens, depending on the model and the run. The agent turn is the time to the first token of the second turn of the agent session. Memory is the footprint after the long prompt. When an answer stops inside a tool call, no text shows when the first token was ready. The time then comes from the log of the server.

What the speed patches add:

| Model | Edit | Long prompt | Agent turn |
|---|---|---|---|
| Qwen4 | 62 to 110 tok/s | 17.7 to 13.0 s | 1.09 to 0.82 s |
| Qwen3.8 | 13.4 to 44 tok/s | about level | about level |

With INT8 prefill on, oMLX reads the two long Qwen4 prompts in 11.5 and 11.0 s, against 12.8 and 12.4 s without it.

## Start-up and memory

### Loading and unloading Qwen4

On the Mac mini (M6, 32 GB), with `model_idle_seconds` 30, a prompt of 1,027 tokens and an answer of 4 tokens (27 December 2026, three daemon starts):

| Moment | Time to the answer | Footprint |
|---|---|---|
| Before the first request | | 8 MB |
| First request after a start | 6.7 to 6.9 s | 20 GB |
| Straight after, with the prompt cached | 0.13 s | 20 GB |
| After an unload | | 54 to 208 MB |
| First request after an unload | 6.9 to 7.2 s | 20 GB |

Preparing the prompt takes 0.73 to 0.82 s of a first request, almost all of it for the tokenizer. Reading the prompt takes 0.8 to 1.0 s. The rest is the model load, 5.0 to 5.5 s. It reads 21.0 GB from the SSD, which are all weights except the n-gram table. The weights take 4.3 to 4.8 s of the load, the draft head 0.3 s and the warm-up 0.4 s (four other starts). Reading the same bytes without any other work takes 3.1 s. The default `model_idle_seconds` of 300 avoids this wait between two questions.

The n-gram table is used where it is in the checkpoint file, at any byte offset (`common/map-unaligned-tables`). Without that patch, 7.5 GB of the table is copied to a temporary file on every load, and the first answer takes 10.2 to 13.9 s.

### Start on demand

158 requests around the idle exit of a LaunchAgent on the MacBook Air (M1, 8 GB), some with clients that gave up at once, all succeeded over 45 daemon starts. With the 0.8B model, a request that starts the daemon gets its answer within about 1.2 s. After the idle exit no oiu process is left. A repeat on the Mac mini (M6, 32 GB) with the SSD cache on lost none of its 60 requests either.

The `oiu` command-line program is 27 MB and starts in 0.01 s with 13.6 MiB of memory. The daemon `oiud` is 68 MB.

### Without a login session

On 17 December 2026, a LaunchDaemon in launchd's system domain ran oiu as a normal user on the Mac mini (M6, 32 GB) with FileVault on.

- **It gets the GPU with nobody logged in.** Three requests at the login window each started a new daemon and answered in 8.8 to 8.9 s.
- **launchd hands the socket to the user** with `SockPathOwner` and `SockPathGroup`.
- **The Mac sleeps at the login window.** A Mac that serves with nobody logged in needs a system-wide setting, such as `sudo pmset -c sleep 0`.
- **FileVault blocks a start after a restart** until a user logs in. `sudo fdesetup authrestart` unlocks the volume once, for the next restart.

### The first request after a start

oiu sets MLX's wired limit before a load, because macOS does not compress wired pages. Without the limit, macOS compresses the weights during the load, and the first request takes 3.7 to 7.7 s for 4 new tokens on the Mac mini (M6, 32 GB). The limit is not enough alone: a request 15 s after the load takes 0.62 to 7.6 s unless the [GPU stays awake](#keeping-the-gpu-awake).

### Keeping the GPU awake

Apple silicon parks the GPU after about a second without work. macOS then unwires the model's buffers, about 23.6 GB for Qwen4, and may compress them. A kernel of one element every 0.5 s keeps the GPU awake for `keep_warm_seconds` after a load or a request. The first request then takes 0.22 to 0.24 s (10 runs). Decode speed is the same, and the macOS default wired limit is enough.

### A cold file cache

After `sudo purge`, the daemon listened after 9.3 s, and the first token of a 1,223-token prompt came 10.9 s after the start. A prompt of 21,077 tokens took 22.7 s with its n-gram rows on the SSD and 22.3 s with them in the file cache.

## Turn cache

A recorded uio conversation of 12 steps, up to 4,725 tokens, took 96 s of prefill with the turn cache and 408 s without it (Qwen3.5-4B, MacBook Air (M1, 8 GB)). In a conversation of 36 steps, up to 10,070 tokens, 32 of the 35 later steps took 1.0 to 4.5 s, while a fresh read of the last prompt alone takes 75 to 78 s.

- **A new user message costs more on Qwen3.5.** Its template renders earlier turns differently after one, so the cache goes back to the end of the previous user message. Those steps took 12.0 and 34.7 s. Qwen4's template does not do this.
- **A snapshot costs memory, not time.** One is about 48 MiB for Qwen3.5-4B.
- **A cancelled prompt keeps its work.** A prompt that was cancelled after 48 s reused 6,144 of 10,070 tokens the next time.
- **Ten screenshots in one prompt** took 10.0 s of prefill with the 4B model, and 0.36 s on the next turn.
- **Request preparation is quick.** With the Qwen4 tokenizer and template on the Mac mini (M6, 32 GB), a conversation of 207,555 tokens with 121 messages and 12 tools takes 0.18 to 0.20 s. One message of 135,922 tokens with 12,000 lines takes 0.08 to 0.09 s. Both are whole `count_tokens` requests, without a loaded model.

## SSD cache

Each turn of the Qwen4 agent session started a new daemon on the Mac mini (M6, 32 GB), so each one continued from the SSD:

| Turn | Prompt tokens | Reused | Prefill from the SSD | Prefill from memory | Fresh prefill |
|---|---|---|---|---|---|
| Test | 2,216 | 1,023 | 1.45 to 1.57 s | 1.29 to 1.37 s | |
| Explanation | 3,873 | 2,212 | 2.19 to 2.21 s | 1.79 to 1.90 s | |
| Build fix | 5,330 | 3,869 | 2.04 to 2.10 s | 1.74 to 1.81 s | |
| Rewrite | 6,307 | 5,326 | 1.46 to 1.48 s | 1.23 to 1.27 s | 6.75 s |
| Summary | 7,239 | 6,303 | 1.19 to 1.24 s | 1.05 to 1.07 s | 8.08 s |

- **Writes are short.** A write at an idle exit took 0.0 to 0.1 s. During a uio task, nothing went to the SSD, and the three conversations took 0.4 s to write at the stop.
- **Restoring reads at close to the speed of the SSD.** The table below gives the time of `DiskCache.load` with files outside the file cache. MLX already reads with four threads at once, at 5.2 to 5.9 GB/s, and the plain read of the same files stops at 7.1 GB/s. With the files in the file cache, the same restore takes 0.05 to 0.29 s.
- **`fsync` is a small part of a write.** It takes 16 to 71 ms in total for 33 to 65 files, which is 7 to 15% of the write.
- **Space.** A Qwen4 conversation of 27,000 tokens takes about 0.7 GB, plus 0.3 to 0.4 GB for the points it can resume from. About four of them fit in the default budget of 5 GB.
- **A very long conversation resumes too.** After a restart, the next turn of a conversation of 111,810 tokens needed the model load and 0.8 s of prefill. The first read took 82.9 s.

| Cache shape | Tokens | Files | Restore from the SSD | Write | Of which `fsync` |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | 32,768 | 0.74 GB | 0.14 s | 0.12 to 0.14 s | 0.02 s |
| Qwen4-35B-A3B | 65,536 | 1.41 GB | 0.26 to 0.27 s | 0.23 to 0.24 s | 0.03 s |
| Qwen3.8-27B | 32,768 | 2.30 GB | 0.39 s | 0.31 to 0.33 s | 0.02 to 0.03 s |
| Qwen3.8-27B | 65,536 | 4.45 GB | 0.75 to 0.76 s | 0.79 to 0.86 s | 0.07 s |

Setup: Mac mini (M6, 32 GB), oiu `5d4a95f` in a Debug test build, three rounds. The caches hold random numbers in the attention shapes of the two models, plus one point file with recurrent states, without the Qwen4 indexer and the MTP head. `msync` with `MS_INVALIDATE` removed the files from the file cache before each restore, and `mincore` confirmed it.

### Memory or SSD

When both hold a part of the conversation, oiu picks the one with the shorter predicted time:

| Model and Mac | The SSD holds more by | Chosen | Time | The other way |
|---|---|---|---|---|
| Qwen4, Mac mini (M6, 32 GB) | 169 tokens | SSD | 0.55 s | 0.55 s |
| Qwen4, Mac mini (M6, 32 GB) | 9,741 tokens | SSD | 0.59 s | 6.53 s |
| Qwen3.5-4B, MacBook Air (M1, 8 GB) | 13 tokens | memory | 0.65 s | 0.99 s |
| Qwen3.5-4B, MacBook Air (M1, 8 GB) | 94 tokens | SSD | 0.78 s | 1.02 s |
| Qwen3.5-4B, MacBook Air (M1, 8 GB) | 7,934 tokens | SSD | 0.57 s | 55.16 s |

### Memory pressure events

`sudo memory_pressure -S` simulated the events for a LaunchAgent with Qwen3.5-4B on the Mac mini (M6, 32 GB). On a warning, the daemon moved the older conversation to the SSD in 0.0 s and kept the newest. On a critical event, it stopped the running answer, wrote the newest cache in 0.0 s and exited. The next request started it again and reused 809 of 853 tokens from the SSD.

## Real uio runs

### uio with Qwen4 on the Mac mini (M6, 32 GB)

The task was a small Go module: two packages written by two parallel subagents, and then a `main.go` with checks. uio finished in 193 s and 11 turns, and `go vet` and `go test` passed. The daemon answered 33 requests without an error, and 32 of them reused the cache. Decode ran at 50 to 85 tokens per second. A subagent waited at most 18 s for the model, so batching is not needed for this task.

- **Smaller models are weaker agents.** The 9B model wrote the same module, but sent 6 tool calls with broken arguments and stopped at uio's step limit. The 4B model wrote Go code that did not compile.
- **Set uio's `tools.timeout_seconds` high.** uio stops a Bash command after 60 s by default, and a queued subagent is a Bash command.
- **Images work.** Qwen4 and Qwen3.8 each described a screenshot, a diagram and a photo correctly, except for one letter.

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

`PromptCacheCorrectnessTests` on real models on the Mac mini (M6, 32 GB) (December 2026, mlx-swift-lm `0566fdf` for Qwen3.5-9B and Qwen4). Each cell holds the largest difference and the noise:

| Model | Memory and SSD hit | Branch | Image hit | Other image | MTP |
|---|---|---|---|---|---|
| Qwen3.5-4B-OptiQ-4bit | 0.25 / 0.25 | 0.23 / 0.35 | 0.24 / 0.24 | 0.25 / 0.37 | 0.13 / 0.19 |
| Qwen3.5-9B-OptiQ-4bit | 0.25 / 0.56 | 0.12 / 0.50 | 0.25 / 0.31 | 0.21 / 0.51 | 0.37 / 0.25 |
| Qwen3.8-27B-OptiQ-4bit | 0.25 / 0.31 | 0.43 / 0.67 | 0.25 / 0.47 | 0.25 / 0.37 | 0.19 / 0.13 |
| Qwen4-35B-A3B-oQ4e-mtp | 1.90 / 1.44 | 1.36 / 2.35 | 1.47 / 2.49 | 2.33 / 2.87 | 2.56 / 2.44 |
| Muse-Glimmer-1.5-30B-MLX-4bit | 0.25 / 0.27 | 0.13 / 0.16 | 0.20 / 0.25 | 0.24 / 0.30 | no head |
| Muse-Glimmer-1.5-30B-oQ4e, with Meta's draft model | 0.19 / 0.41 | 0.12 / 0.30 | 0.38 / 0.20 | 0.33 / 0.22 | 0.22 / 0.32 |

The cache of Muse Glimmer is exact: a fresh read that splits the prompt at the same positions gives the same numbers bit for bit, so its differences are only the rounding of other chunk sizes. On conv08, where 13,610 of 14,118 tokens came from the cache and its window of 2,048 tokens is full, oQ4e has 1.14 against a noise of 2.27.

Teacher forcing against mlx-lm, with 256 answer tokens and prompt chunks of 512 tokens:

| Model and conversation | Largest difference (limit) | Changed top tokens |
|---|---|---|
| Qwen3.5-0.8B, conv03 | 0.50 (0.97) | 0 |
| Qwen3.5-0.8B, conv08 | 0.65 (1.25) | 0 |
| Qwen3.5-4B, conv03 | 2.00 (3.25) | 0 |
| Muse-Glimmer-1.5-30B-MLX-4bit, conv06 (7,154 tokens, 64 answer tokens) | 0.92 (2.27) | 0 |

Muse Glimmer checks up to 16 tokens in one step with its [draft model](#muse-glimmer-with-a-draft-model). So two texts of source code were read with answer steps of 2, 4, 8 and 16 tokens and compared with steps of one token (Muse-Glimmer-1.5-30B-oQ4e, 128 answer tokens each, 28 December 2026). The noise comes from prompt chunks of 512 against 4,096 tokens. No top token changes, and the largest differences stay within the limits on both texts. For the answer tokens, one of the eight comparisons misses its limit: with steps of 16, one token differs by 1.87 (limit 1.84). The mean stays within its limit there (0.023 against 0.026), and the other text gives 5.01 (limit 21.34).

- **Qwen3.8 passes too,** on conv03 and conv08, with answer steps of 1 and 2 tokens. No top token changes where its lead is above the noise.
- **Qwen4 is checked against itself,** because mlx-lm cannot load it in 32 GB. The prompt kernels were compared with a run without them over 4,000 prompt tokens. The largest difference was 3.13 against a limit of 3.75, and no top token changed. Decode steps of 8 and 16 tokens also pass.
- **The final norms and rotary of the Qwen4 attention pass narrowly.** The largest difference for the fixed answer was 0.622 with prompt chunks of 2,048 tokens. The limit is 1.19 with the noise that [correctness](correctness.md) asks for (chunks of 512 and 4,096 tokens), but 0.575 with the noise between chunks of 512 and 2,048.
- **A greedy text with MTP can differ from one without it.** Every place where they part is a tie, or a lead of one bfloat16 step.

### Chat templates

oiu's rendering gives the same text and the same tokens as Python `transformers` for all 9 conversations in `Tests/Fixtures/conversations/` that both can render. mlx-swift-lm's own path differs in all 8 conversations with tools, because swift-jinja sorts the keys of plain Swift dictionaries. The tenth conversation has a `system` message in the middle, which the template refuses, so the daemon turns it into a user message. Muse Glimmer's template accepts it, and all 10 conversations render to the same text and tokens as in Python.

For Qwen4, the tokens equal those of the checkpoint's own encoder for all six session turns and four effort requests.

### Checkpoints without tokenizer.json

Qwen4-35B-A3B-oQ4e-mtp ships only `tiktoken.model`. With the tokenizer that oiu derives from it, and the template from `oiu models template`, the greedy answers were byte-identical to those with a separate `tokenizer.json`.

### Image answers against oMLX

oiu's greedy answers to three images, scored by oMLX 0.8.8 on the same weights (22 December 2026). Both engines expand every image to the same number of tokens:

| Model | Mean difference | Largest difference (limit), screenshot / diagram / photo |
|---|---|---|
| Qwen4-35B-A3B-oQ4e-mtp | 0.027 to 0.036 | 0.45 (0.88) / 0.92 (3.14) / 0.81 (1.13) |
| Qwen3.8-27B-OptiQ-4bit | 0.006 to 0.014 | 0.38 (0.25) / 0.12 (0.21) / 0.09 (0.28) |
| Muse-Glimmer-1.5-30B-oQ4e | 0.0002 or less | 0.003 (0.001) / 0.001 (0.001) / 0.006 (0.001) |
| Muse-Glimmer-1.5-30B-MLX-4bit | 0.005 to 0.010 | 0.25 (0.07) / 0.08 (0.03) / 0.16 (0.02) |

Muse Glimmer is scored by oMLX 0.8.9. Some answers miss the strict check at a few positions. The mean differences are small, and the one changed top token of Muse Glimmer has a lead of only 0.25. Nothing points to an error in the image path. An image above uio's size limit is made smaller on arrival, which costs 33 to 45% fewer tokens, and the answers kept the text, the colours and the shapes.

### Completing in the middle of code

Each model filled the same 10 gaps in oiu's own Swift, shell and Markdown files through `suffix` in `/v1/completions`, at temperature 0 with at most 160 tokens (Mac mini (M6, 32 GB), 27 December 2026). The prompts have 994 to 6,063 tokens. "Same text" ignores spaces and line breaks at the ends. A different text can still be right, so the last column says more about the use in an editor.

| Model | Same text | Ended by itself | What the other answers look like |
|---|---|---|---|
| Qwen3.8-27B-OptiQ-4bit | 4 | 10 | Fit in the place, with other names or words |
| Qwen3.5-9B-OptiQ-4bit | 0 | 7 | Mostly fit in the place, with wrong details |
| Qwen3.5-4B-OptiQ-4bit | 0 | 4 | Often repeat the text after the gap |
| Qwen4-35B-A3B-oQ4e-mtp | 1 | 6 | Repeat the start of the line, and write on past the gap |

oiu does not offer `suffix` for Qwen4 for this reason. Its model card does not describe the order of the tokens. The order with the text after the gap first, and a file name before the text, did not help.

### Embeddings

`/v1/embeddings` against `mlx_embeddings` 0.1.0 on the Mac mini (M6, 32 GB) (22 December 2026). All three models pass:

| Model | Largest difference (limit) | Lowest cosine similarity (limit) |
|---|---|---|
| Qwen3-Embedding-0.6B-4bit-DWQ | 0.0032 (0.0051) | 0.99983 (0.99962) |
| Qwen3-Embedding-4B-4bit-DWQ | 0.0019 (0.0051) | 0.99979 (0.99954) |
| Qwen3-Embedding-8B-4bit-DWQ | 0.0040 (0.0069) | 0.99988 (0.99979) |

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
- **Prompt steps of 4,096 tokens.** The only run crashed the Mac, possibly because another server still held its memory.

Memory and loading:

- **Reading the checkpoint past the file cache (`F_NOCACHE`).** The load takes 24 to 26 s instead of 9 to 10 s.
- **Reading the SSD cache files ahead of MLX.** Reading them first with 4 or 8 threads, or asking the kernel with `F_RDADVISE`, makes a restore 6 to 35% slower, because the data then passes through memory twice. MLX's own four threads already keep the SSD busy.
- **Turning off MLX's graph compilation.** Both Swift and Python are 5 to 6% slower without it.
