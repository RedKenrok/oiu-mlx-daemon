# Performance

This page helps to choose settings, and says how oiu is compared with oMLX. The [README](../../README.md#performance) has the only table with absolute speeds. What a setting gains and costs is in its section of the [configuration](../reference/configuration.md). What a single patch gains is in the note next to that patch ([patches](../../patches/README.md)).

## Which settings to choose

The defaults are a good start on every Mac. These changes are worth it in some cases:

| Goal | Setting | Models | What it costs |
| --- | --- | --- | --- |
| Read long prompts faster on M5 and newer | [`prefill_bits = 8`](../reference/configuration.md#int8-prefill-prefill_bits--8) | Qwen4, Muse Glimmer, Qwen3.5, Qwen3.8 | The answers change a little |
| A longer context, or less memory, on M1 to M4 | [`kv_bits = 8`](../reference/configuration.md#8-bit-kv-cache-kv_bits) | All | The answers change a little, which is not measured for Mistral 5. The speed there is not measured |
| Write faster after a long prompt on M5 and newer | [`kv_bits = 16`](../reference/configuration.md#8-bit-kv-cache-kv_bits) | Muse Glimmer | A shorter context |
| Much less memory, or a model that does not fit | [`expert_memory`](../reference/configuration.md#expert-streaming-expert_memory) | Qwen4, Mistral 5 Nano | Slower answers, prompts and turns |
| Write 16 to 54% faster on Qwen3.8 | `mtp_drafts = 3` | Qwen3.8 | A `seed` no longer repeats an answer. The default of 1 is best for Qwen4 |
| Write faster on Muse Glimmer | [Meta's draft model](../getting-started.md) | Muse Glimmer 1.5 | About 3 GB of memory |
| A prompt that is just too long | [`oiu calibrate`](../reference/configuration.md#calibrating-the-context-window) | All | A few minutes to more than half an hour, and again after a change of a memory setting |

For agent work, choose the largest model that fits. Smaller models are faster, but they write broken tool calls and code that does not compile more often.

## What limits the speed

- **Decode waits for memory.** Each token reads all weights that it uses. So a dense model writes at about the same speed in every engine, and a mixture-of-experts model writes several times as fast.
- **Drafts help most on repeated text.** A changed file or a copy is several times as fast, and new prose gains less. Copies from the conversation work for every model, also without a draft model. Only Mistral 5 does not copy while it uses its draft head.
- **A long prompt waits for the GPU.** M5 and newer have tensor units (parts of the GPU for matrix products), which oiu uses.
- **The second turn of a conversation is short,** because oiu reads only what is new. After a restart, it continues from the disk cache, almost as fast as from memory.
- **The first request after a start waits for the load of the model.** Later requests do not, as long as the model stays in memory (`unload_after`).

## How the comparison is measured

`comparisons/readme-table.sh all` measures every row of the tables in the README and prints that section. It runs all rows once, and then all rows again, with a new server for each run. The Mac runs nothing else, and only one program holds a model at a time. All requests run at temperature 0. The tables show the mean of the two runs:

- **Answer:** a story of 400 tokens.
- **File edit:** four changes in a Swift file of 154 lines. The model writes the whole file, without reasoning.
- **Prompt of 32k tokens:** the time to the first token after 110,000 characters of source code. That is 34,951 tokens for Qwen4, 31,585 for Muse Glimmer and 32,100 for Mistral 5 Nano.
- **Answer after it:** the speed of an answer of 256 tokens after that prompt. The next comparison adds this column.
- **Next agent turn:** the time to the first token of the second turn of a made-up uio conversation (`Tests/Fixtures/qwen4-session/`).
- **Max. context:** the longest prompt of source code that gets an answer of 64 tokens. The length doubles until a prompt fails, and then the gap is halved until 25,000 characters (about 8,000 tokens) or 5% of the length are left. A prompt also fails when swap grows by more than 2 GB. Each try has a new server, and each row is searched once. The search of the current tables stopped at 900,000 characters, about 260,000 tokens, and the table then says "≥" instead of "≈". The script now searches up to 3,500,000 characters, close to the longest context that the models allow.
- **Memory:** the least and the most physical footprint of the server, read after each request of the speed runs. It is not the peak during a request.

The setup of the current tables:

| Item | Value |
| --- | --- |
| Mac | Mac mini (M6, 32 GB), 12-core GPU, macOS 27.2.1, with the default limit for GPU memory |
| oiu | `fd6e05a` with all patches |
| oMLX | 0.8.9 |
| Checkpoints | `Qwen4-35B-A3B-oQ4e-mtp`, `Muse-Glimmer-1.5-30B-oQ4e` and `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` (Mistral 5 Nano) |
| Both programs | The memory guard is `aggressive`. No run finds a prompt of an earlier run in a disk cache |

The settings of each row. Everything else has its default, apart from a higher context limit in the context search:

| Model | Row | Settings |
| --- | --- | --- |
| Qwen4 | oiu | `drafting = ["mtp", "copy"]` and `kv_bits = 16` |
| Qwen4 | oiu, optimised | The same, but with `kv_bits = 8` and `prefill_bits = 8` |
| Qwen4 | oMLX | `mtp_enabled` on, `a8_prefill_enabled` off |
| Qwen4 | oMLX, optimised | `mtp_enabled`, `a8_prefill_enabled` and `turboquant_kv_enabled` on, with the scheme `affine8` and 8 bits |
| Muse Glimmer | oiu | `draft_model` is Meta's draft model, and `kv_bits = 16` |
| Muse Glimmer | oiu, optimised | The same, but with `kv_bits = 8` and `prefill_bits = 8` |
| Muse Glimmer | oMLX | `dflash_enabled` on with the same draft model, `skip_vision_encoder` on, `a8_prefill_enabled` off |
| Muse Glimmer | oMLX, optimised | The same, with `a8_prefill_enabled` and `turboquant_kv_enabled` on, the scheme `affine8` and 8 bits |
| Mistral 5 Nano | oiu | `drafting = ["copy"]` |
| Mistral 5 Nano | oMLX | `moe_expert_offload_enabled` on with 35% of the experts in memory, `skip_vision_encoder` on, `mtp_enabled` and `a8_prefill_enabled` off |

- **No image encoder in oMLX.** It runs Muse Glimmer and Mistral 5 Nano without the image encoder (`skip_vision_encoder`).
- **No drafts for Mistral 5 Nano.** oMLX cannot draft while it streams experts, so the draft head is off in both programs.
- **No optimised rows for Mistral 5 Nano.** INT8 prefill does not work for it in either program, and oMLX has no 8-bit cache for it.

Measure all tables again when they are out of date, with one commit for all rows of oiu.

## Slower alternatives

These designs were measured and are slower, or they fail. The note of a patch names the alternatives of that patch.

- **More drafts on Qwen4.** A second draft only breaks even: the extra tokens it brings cost as much time as they save.
- **Drafting over the whole vocabulary of Qwen4.** It accepts the same drafts as the 65,536 most common tokens, and is slower.
- **A GPU lookup in the n-gram table of Qwen4.** Metal keeps every buffer that it uses in memory, so each step would read whole parts of the table. The lookup runs on the CPU.
- **Larger command buffers, or a higher memory limit for MLX.** Both are level or slower.
- **`madvise` for the n-gram rows.** It is slower than reading them with threads.
- **Reading the checkpoint past the file cache (`F_NOCACHE`).** The load takes more than twice as long.
- **Reading the disk cache files ahead of MLX.** The data then passes through memory twice.
- **Turning off MLX's graph compilation.** Decode is about 5% slower without it.
- **Embeddings in larger groups than 1,024 tokens.** The same inputs then take longer.

## Why mlx-swift-lm

oiu is built on mlx-swift-lm because its templates and answers are correct, and because it uses less memory than oMLX. On a Mac with 8 GB, the 4B model reads prompts of twice the length. Speed was not the reason, because the engines decode at almost the same speed without drafts.
