# oiu documentation

oiu is a local model server for Apple silicon Macs, created alongside [uio](https://github.com/RedKenrok/uio-coding-agent) and usable with it or any OpenAI-compatible or Anthropic-compatible client. It serves one MLX checkpoint or a directory of checkpoints through the OpenAI Chat Completions, Completions and Responses APIs and the Anthropic Messages API, over a Unix socket on the same Mac, optional HTTPS, or optional loopback plain HTTP.

## Using oiu

| Task | Guide |
| --- | --- |
| Install oiu, run a model and connect uio on the same Mac | [Getting started](getting-started.md) |
| Serve several models, each with its own settings | [Several models](getting-started.md#serve-several-models) and [example TOML](examples/models.toml) |
| Serve models that are not in the Hugging Face cache | [A folder of your own](getting-started.md#use-a-folder-of-your-own) |
| Inspect the service, change settings and manage the disk cache | [Commands](reference/configuration.md#commands) |
| Start the daemon on demand, and give its memory back when it is idle | [Run on demand](getting-started.md#run-on-demand) |
| Enable HTTPS, Tailscale, LAN or local plain HTTP access (`oiu remote`) | [Network and remote access](remote-access.md) |
| Read long prompts faster on an M5 or newer Mac, with 8-bit activations (`prefill_bits = 8`) | [INT8 prefill](reference/configuration.md#int8-prefill-prefill_bits--8) |
| Run Mistral 5 Nano on a Mac with 32 GB, or Qwen4 with a longer context or in much less memory, at a lower speed (`expert_memory`) | [Expert streaming](reference/configuration.md#expert-streaming-expert_memory) |

## Supported model families

oiu selects a checkpoint's model family once from `config.json` (`model_type` and `architectures`) and logs `model family: NAME` when loading weights. Adding a new family is one file under `Sources/OIUConfig/Families/` plus tests.

| Family | Checkpoints | Tools | Reasoning | Images | MTP | Disk cache |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen35` | Qwen3.5, Qwen3.8 and earlier Qwen chat checkpoints | Yes (`qwen3_5` XML / Hermes JSON) | Yes (`<think>`, `enable_thinking`) | Yes (`Qwen3VLProcessor`) | Yes (embedded, `draft_model` or `optiq/mtp.safetensors`) | Yes (attention blocks + recurrent state points) |
| `qwen4` | Qwen4 | Yes (`qwen3_5` XML / Hermes JSON) | Yes (`<think>`, four-level `reasoning_effort`) | Yes (`Qwen3VLProcessor`) | Yes (embedded, `draft_model` or `optiq/mtp.safetensors`) | Yes (attention blocks + recurrent state points) |
| `muse_glimmer` | Muse Glimmer | Yes (`atem` frames) | Yes (`to=self` frames, four-level `reasoning_effort`, cannot be turned off) | Yes (`MuseGlimmerProcessor`) | With Meta's draft model (`draft_model`) | Yes (sliding-window layers stored as snapshots) |
| `mistral5` | Mistral 5 Nano | Yes (`[TOOL_CALLS]`) | Yes (`[THINK]`, three-level `reasoning_effort`, cannot be turned off) | No | Yes (embedded), with `drafting = "all"` | Yes (attention blocks + recurrent state points) |
| `gemma` / `gemma4` | Gemma 3 and Gemma 4 | Yes (`gemma` / `gemma4`) | Gemma 4 (`<\|channel>` / `<channel\|>`, `enable_thinking`); Gemma 3 via template | Yes (Gemma 3 fixed tokens; Gemma 4 aspect-preserving soft tokens) | Gemma 4 assistant drafter when present | Yes (sliding-window layers stored as snapshots) |
| `generic` | Other MLX LLM / VLM checkpoints (Llama, older Mistral models, Pixtral, SmolVLM2, DeepSeek) | Yes (`json` or template format) | When template declares `enable_thinking` / `<think>` | Via MLXVLM processor registry with uio's `claude-high` arrival rule | When drafter is configured | Yes |

## Reference, implementation and future work

- [Reference](reference/README.md): the HTTP API, the settings and flags, and the log line.
- [Technical documentation](technical/README.md): architecture, models and memory, correctness checks, development and measurements.
- [Feature requests](feature_request.md): ideas and open questions that still need a design.
- [Privacy](privacy.md): what stays on disk, what `record_requests` writes, and what never reaches the logs.
- [Security policy](../SECURITY.md): how to report a vulnerability, and what counts as one.
