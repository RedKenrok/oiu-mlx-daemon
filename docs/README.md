# oiu documentation

oiu is a local model server for Apple silicon Macs, created alongside [uio](https://github.com/RedKenrok/uio-coding-agent) and usable with it or any OpenAI-compatible or Anthropic-compatible client. It serves one MLX checkpoint or a directory of checkpoints through the OpenAI Chat Completions API, the OpenAI Responses API and the Anthropic Messages API, over a Unix socket on the same Mac, optional HTTPS, or optional loopback plain HTTP.

## Using oiu

| Task | Guide |
| --- | --- |
| Build oiu, run a model and connect uio on the same Mac | [Getting started](getting-started.md) |
| Serve several checkpoints from a directory | [Directory setup](getting-started.md#serve-several-models) and [example TOML](examples/models.toml) |
| Inspect the service, change settings and manage the disk cache | [Commands](reference/configuration.md#commands) |
| Start the daemon on demand, and give its memory back when it is idle | [Run on demand](getting-started.md#run-on-demand) |
| Enable HTTPS, Tailscale, LAN or local plain HTTP access (`oiu remote`) | [Network and remote access](remote-access.md) |
| Read long Qwen4 prompts 3 to 6% faster on an M5 or newer Mac, with 8-bit activations (`int8_prefill`) | [INT8 prefill](reference/configuration.md#int8-prefill-int8_prefill--true) |

## Supported model families

oiu selects a checkpoint's model family once from `config.json` (`model_type` and `architectures`) and logs `model family: NAME` when loading weights. Adding a new family is one file under `Sources/OIUConfig/Families/` plus tests.

| Family | Checkpoints | Tools | Reasoning | Images | MTP | SSD cache |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen35` | Qwen3.5, Qwen3.8 and earlier Qwen chat checkpoints | Yes (`qwen3_5` XML / Hermes JSON) | Yes (`<think>`, `enable_thinking`) | Yes (`Qwen3VLProcessor`) | Yes (embedded, `draft_model` or `optiq/mtp.safetensors`) | Yes (attention blocks + recurrent state points) |
| `qwen4` | Qwen4 | Yes (`qwen3_5` XML / Hermes JSON) | Yes (`<think>`, four-level `reasoning_effort`) | Yes (`Qwen3VLProcessor`) | Yes (embedded, `draft_model` or `optiq/mtp.safetensors`) | Yes (attention blocks + recurrent state points) |
| `inkling2` | Inkling 2, in the original layout, the converted layout, or oMLX's (`oQ` in the name) | Yes (`inkling` frames) | Yes (`<\|content_thinking\|>` / `<\|end_message\|>`) | Yes (`Inkling2Processor`) | Yes (DSpark drafter when present), but off unless `mtp = true` is set, because it makes decoding slower | No (its layers combine two kinds of cache) |
| `muse_glimmer` | Muse Glimmer | Yes (`atem` frames) | Yes (`to=self` frames, four-level `reasoning_effort`, cannot be turned off) | Yes (`MuseGlimmerProcessor`) | No (the checkpoints have no MTP head) | Yes (sliding-window layers stored as snapshots) |
| `gemma` / `gemma4` | Gemma 3 and Gemma 4 | Yes (`gemma` / `gemma4`) | Gemma 4 (`<\|channel>` / `<channel\|>`, `enable_thinking`); Gemma 3 via template | Yes (Gemma 3 fixed tokens; Gemma 4 aspect-preserving soft tokens) | Gemma 4 assistant drafter when present | Yes (sliding-window layers stored as snapshots) |
| `generic` | Other MLX LLM / VLM checkpoints (Llama, Mistral, Pixtral, SmolVLM2, DeepSeek) | Yes (`json` or template format) | When template declares `enable_thinking` / `<think>` | Via MLXVLM processor registry with uio's `claude-high` arrival rule | When drafter is configured | Yes |

## Reference, implementation and future work

- [Reference](reference/README.md): the HTTP API, the settings and flags, and the log line.
- [Technical documentation](technical/README.md): architecture, models and memory, correctness checks, development and measurements.
- [Plans](plans/README.md): the goals and the unfinished work in recommended order, with acceptance criteria.
- [Feature requests](feature_request.md): ideas and open questions that still need a design.
- [Privacy](privacy.md): what stays on disk, what `record_requests` writes, and what never reaches the logs.
- [Security policy](../SECURITY.md): how to report a vulnerability, and what counts as one.
