# Performance

This page helps to choose settings, and says how oiu is compared with oMLX. The [README](../../README.md#performance) has the only table with absolute speeds. What a setting gains and costs is in its section of the [configuration](../reference/configuration.md). What a single patch gains is in the note next to that patch ([patches](../../patches/README.md)).

## Which settings to choose

The defaults are a good start on every Mac. These changes are worth it in some cases:

| Goal | Setting | Models | What it costs |
| --- | --- | --- | --- |
| Read long prompts faster on M5 and newer | [`int8_prefill = true`](../reference/configuration.md#int8-prefill-int8_prefill--true) | Qwen4, Muse Glimmer, Qwen3.5, Qwen3.8 | The answers change a little |
| A longer context, or less memory | [`kv_bits = 8`](../reference/configuration.md#8-bit-kv-cache-kv_bits--8) | All except Mistral 5 | The answers change a little. The speed on M1 to M4 is not measured |
| Much less memory, or a model that does not fit | [`expert_memory_gb`](../reference/configuration.md#expert-streaming-expert_memory_gb) | Qwen4, Mistral 5 Nano | Slower answers, prompts and turns |
| Write 16 to 54% faster on Qwen3.8 | `mtp_drafts = 3` | Qwen3.8 | A `seed` no longer repeats an answer. The default of 1 is best for Qwen4 |
| Write faster on Muse Glimmer | [Meta's draft model](../getting-started.md) | Muse Glimmer 1.5 | About 3 GB of memory |
| A prompt that is just too long | [`oiu calibrate`](../reference/configuration.md#calibrating-the-context-window) | All | A few minutes to more than half an hour, and again after a change of a memory setting |

For agent work, choose the largest model that fits. Smaller models are faster, but they write broken tool calls and code that does not compile more often.

## What limits the speed

- **Decode waits for memory.** Each token reads all weights that it uses. So a dense model writes at about the same speed in every engine, and a mixture-of-experts model writes several times as fast.
- **Drafts help most on repeated text.** A changed file or a copy is several times as fast, and new prose gains less. Copies from the conversation work for every model, also without a draft model.
- **A long prompt waits for the GPU.** M5 and newer have tensor units (parts of the GPU for matrix products), which oiu uses.
- **The second turn of a conversation is short,** because oiu reads only what is new. After a restart, it continues from the SSD, almost as fast as from memory.
- **The first request after a start waits for the load of the model.** Later requests do not, as long as the model stays in memory (`model_idle_seconds`).

## How the comparison is measured

`comparisons/readme-bench.sh` measures every row of the table in the README, with two server starts per row. The Mac runs nothing else, and only one program holds a model at a time. All requests run at temperature 0:

- **Story:** an answer of 400 tokens.
- **Paragraph:** an answer to a prompt of about 4,000 tokens with repeated text.
- **Edit:** four changes in a Swift file of 154 lines. The model writes the whole file, without reasoning.
- **Prefill:** a prompt of 20,075 to 25,716 tokens of source code, depending on the model and the run.
- **Agent turn:** the time to the first token of the second turn of a made-up uio conversation (`Tests/Fixtures/qwen4-session/`).
- **Memory:** the footprint after the long prompt.

The setup of the current table:

| Item | Value |
| --- | --- |
| Mac | Mac mini (M6, 32 GB), 12-core GPU, macOS 27.2.1, with the default limit for GPU memory |
| oiu | `4f09433` for Qwen4 and `b1a71d6` for Qwen3.8. The edits and the agent turns use `b1a71d6` |
| oiu without speed patches | `1faffb7`, built with `PATCH_SET=required` |
| oMLX | 0.8.9, with INT8 prefill off |
| Prompt steps of Qwen3.8 in oiu | 512 tokens. With the commits above, set `prefill_step_size = 512` to repeat them |

Measure the whole table again when it is out of date, with one commit for all rows of oiu.

## Slower alternatives

These designs were measured and are slower, or they fail. The note of a patch names the alternatives of that patch.

- **More drafts on Qwen4.** A second draft only breaks even: the extra tokens it brings cost as much time as they save.
- **Drafting over the whole vocabulary of Qwen4.** It accepts the same drafts as the 65,536 most common tokens, and is slower.
- **A GPU lookup in the n-gram table of Qwen4.** Metal keeps every buffer that it uses in memory, so each step would read whole parts of the table. The lookup runs on the CPU.
- **Larger command buffers, or a higher memory limit for MLX.** Both are level or slower.
- **`madvise` for the n-gram rows.** It is slower than reading them with threads.
- **Reading the checkpoint past the file cache (`F_NOCACHE`).** The load takes more than twice as long.
- **Reading the SSD cache files ahead of MLX.** The data then passes through memory twice.
- **Turning off MLX's graph compilation.** Decode is about 5% slower without it.
- **Embeddings in larger groups than 1,024 tokens.** The same inputs then take longer.

## Why mlx-swift-lm

oiu is built on mlx-swift-lm because its templates and answers are correct, and because it uses less memory than oMLX. On a Mac with 8 GB, the 4B model reads prompts of twice the length. Speed was not the reason, because the engines decode at almost the same speed without drafts.
