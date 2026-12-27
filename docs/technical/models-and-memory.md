# Models and memory

This page describes the machines, the models used during development, and the cache sizes that follow from them. Measurements for Qwen4-35B-A3B on the Mac mini (M6, 32 GB) live in [performance](performance.md#qwen4-on-the-mac-mini-m6-32-gb).

## Machines and models

| Machine | Role |
|---|---|
| MacBook Air (M1, 8 GB) | Writing and testing the server, launchd, cache and SSD code with small models. Running uio against the large model on the Mac mini (M6, 32 GB) over HTTPS. |
| Mac mini (M6, 32 GB) | Running the large models: Qwen4-35B-A3B, Qwen3.8-27B and Muse Glimmer 1.5. All their speed and memory measurements happen here. |

The MacBook Air (M1, 8 GB) cannot hold the large models. So the engine works with any model that mlx-swift-lm supports, and changes are tested with small models first:

| Model | Path | Size on disk | Use |
|---|---|---|---|
| Qwen3.5-4B-OptiQ-4bit | `~/Models/Qwen3.5-4B-OptiQ-4bit` | 3.8 GB | Main development model. Real agent tests with uio. |
| Qwen3.5-0.8B-OptiQ-4bit | `~/Models/Qwen3.5-0.8B-OptiQ-4bit` | 0.9 GB | Fast automated tests, where the quality of the answers does not matter. |

mlx-swift-lm supports both on its main branch (`qwen3_5`). OptiQ checkpoints use a different bit width per layer, which mlx-swift-lm reads from `config.json`. These models are a good stand-in for Qwen4:

- They mix Gated DeltaNet layers with attention layers (three to one). So the snapshot code is tested for real, not only with attention layers, which can simply be cut back.
- They use the same kind of chat template, `<think>` reasoning and tool call format as Qwen4. The [performance](performance.md#qwen4-on-the-mac-mini-m6-32-gb) page records how they compare on the Mac mini (M6, 32 GB).
- They have no n-gram table, so they need no offload.

Cache sizes, worked out from their `config.json`:

| Part | Qwen3.5-4B | Qwen3.5-0.8B |
|---|---|---|
| Attention cache, bf16 | 32 KiB per token (8 layers, 4 KV heads of 256) | 12 KiB per token (6 layers, 2 KV heads of 256) |
| Recurrent state, float32 | about 48 MiB per snapshot (24 layers of 32 x 128 x 128) | about 18 MiB per snapshot (18 layers of 16 x 128 x 128) |

On the MacBook Air (M1, 8 GB) with the 4B model, macOS and other programs take about 4 GB, and the weights about 3.5 GB. That leaves about 1 GB for the cache. uio needs a window of at least about 24k tokens: it always keeps 8,192 tokens free for a compaction summary, plus room for the answer and for tool output. So the served context window starts at 32,768 tokens (1 GiB of attention cache when full) with an in-memory cache budget of 512 MiB. uio's own limits must be lowered to fit, for example `limits.max_output_tokens 2048` and `tools.output_tokens 2048`.

Qwen4's 13.3 GB n-gram table does not use up the GPU working set while it stays in the checkpoint file. On the Mac mini (M6, 32 GB), with a working set of 26.8 GB, the model and the table together are 34.4 GB. The process footprint was still only 22.7 GB, and 2.5 GB of the table's pages were in memory as file cache. With the prompt caches filled up to 95% of the working set without the table, long prompts gave no Metal error and swap did not grow ([performance](performance.md#alternating-qwen4-conversations)).

Measured on the MacBook Air (M1, 8 GB) with Qwen3.5-0.8B (`keep_warm_seconds = 0`): immediately after a request, Metal keeps GPU buffers in `Pages wired down` (`ri_phys_footprint = 924 MB`, `ri_wired_size = 758 to 776 MB`). After 5 seconds idle, Metal unwires them (`ri_wired_size` drops to 2 to 31 MB) and `Pages active` grows by roughly 0.8 to 1.6 GB as the daemon's weights, prompt caches and MLX buffer pool move into `active_count`. Excluding `ri_phys_footprint - ri_wired_size` from `active_count` in `MemoryBudget.availableBytes` keeps the daemon's own unwired memory out of the compressible active-memory share (which otherwise over-counted up to ~1 GB under `balanced` on Qwen3.5-4B and double-counted prompt caches in `refuseWhatCanNeverFit`) while preserving other programs' active memory when GPU buffers are wired.

## Attention and recurrent layers

Qwen3.5 and Qwen4 mix two kinds of layers, and they behave differently in a cache.

- An attention layer keeps a cache entry for every token it has read. This cache can be cut back to any earlier length.
- A recurrent layer (Gated DeltaNet) keeps one state of a fixed size. The state only describes the end of the text it has read, so it cannot be cut back.

To reuse a conversation from an earlier point, the daemon therefore needs a copy of the recurrent state taken at that point. The docs call such a copy a "snapshot". The size of a snapshot does not depend on the length of the conversation. The [turn cache](architecture.md#turn-cache) describes where the daemon takes snapshots.
