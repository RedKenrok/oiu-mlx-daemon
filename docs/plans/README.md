# Plans

Start with the [user documentation](../README.md) for current behaviour. The files below track only unfinished implementation work and checks that still need a device or a checkpoint.

## Goals

uio should reach a large local model that is fast and that costs almost no memory when nobody uses it. Concretely:

- **Faster than oMLX.** On the same Mac and the same checkpoint, the daemon generates tokens faster than oMLX, reads prompts at least as fast, and gives the first token sooner in an agent loop. On the Mac mini (M6, 32 GB) with Qwen4, decode is level or faster than oMLX. Prompts read 1,547 to 1,584 tokens per second, level with the older attention kernel, which was within 2 to 5% of oMLX without its INT8 prefill (see [performance](../technical/performance.md#tensor-unit-attention-based-on-omlx)). With INT8 prefill, oMLX is 14 to 17% faster. oiu's opt-in `int8_prefill` gains 3 to 6% ([configuration](../reference/configuration.md#int8-prefill-int8_prefill--true)).
- **Almost no memory when idle.** When no request has come for a while, the daemon exits. Only launchd keeps the socket open, which costs a few kilobytes. oMLX in headless mode still uses about 415 MB while idle. On a 32 GB Mac, the larger gain is that the 22 GB of model weights go back to the system.
- **Start on demand.** launchd (the macOS service manager) starts the daemon when the first request arrives. No request is lost while the daemon starts or exits.
- **Unix socket first, network listeners optional.** The daemon serves the OpenAI Chat Completions, OpenAI Responses and Anthropic Messages APIs over HTTP on a Unix socket. Optional HTTPS and loopback plain HTTP listeners with an API key let other devices or local HTTP clients reach the daemon. They are off by default.
- **Fast agent turns.** A coding agent sends the same growing conversation on every step. The daemon reuses the model's work on the part it has seen before, in memory and across restarts.
- **Fit on a 32 GB Mac.** The 12.8 GB n-gram table of Qwen4 stays on the SSD, and only the rows a token needs are read. Without this, the checkpoint (35.2 GB) does not fit.
- **MTP.** Multi-token prediction (a small extra model head that guesses the next tokens, which the main model then checks) makes generation faster. The daemon has it now (see [architecture](../technical/architecture.md#mtp)).

## Remaining checks

All code and automated tests for these items are complete. Only checks that need another checkpoint, `tailscale serve` or another network remain:

1. [Remaining checks](remaining-checks.md): holds the checks that need a Gemma checkpoint, a request-preparation timing at long context, and the checks of `tailscale serve` and of a change of Wi-Fi network.

## Release

- [Release acceptance](release-acceptance.md): the remaining steps to the first public release `v0.1.0`, from open work and GitHub setup to the Homebrew installation.

## Unimplemented feature plans

1. [Parallel SSD cache reads and batched `fsync` writes](ssd-cache-parallel-io.md): concurrent multi-block pre-reads and parallel `fsync` barriers for faster 32k to 100k cold resume and flush.
2. [An 8-bit KV cache for Qwen4](kv-quantization-qwen4.md): sparse attention and indexer kernel support for `kv_bits = 8` on Qwen4.
3. [More INT8 prefill for Qwen4](int8-prefill-more.md): round the dense projections and the shared expert too, plus fused dense `gate + up + SiLU` prefill for Qwen3.8-27B, so that `int8_prefill` reads long prompts at least 10% faster and can become the default on M5 and newer GPUs.
4. [A performance table in the README](readme-performance.md): automated comparison script and README summary table for oiu, oiu (`PATCH_SET=required`), and oMLX on three checkpoints.
5. [Muse Glimmer 1.5 for text, tools and reasoning](muse-glimmer-family.md): a model family for tool-call arguments, reasoning effort, forced tool calls and structured output. Starts after the investigation below.
6. [Images for Muse Glimmer 1.5](muse-glimmer-images.md): the image size rule, the placeholder markers and the pixel preparation patch. Follows the family plan.

Completed work belongs in the [technical documentation](../technical/README.md), with measurements in [performance](../technical/performance.md). Remove completed items from each plan, and remove a finished plan and its references.

## Investigations

These end in measurements and a decision, not a feature. Each replaces itself with an implementation plan or is removed.

- [Can oiu already run Muse Glimmer 1.5?](muse-glimmer-investigation.md): runs both downloaded checkpoints on the current build, without code changes, and decides which parts of the two Muse Glimmer plans are needed.
- [Can oiu run models whose experts do not fit in memory?](expert-streaming-investigation.md): streams experts from the SSD with oMLX, first for Qwen4 as a test model and then for Mistral 5 Nano (95B), and decides whether oiu should do this itself.
- [Speed and accuracy](speed-investigation.md): tracks the occasional slow 16,000-token prefill on Qwen3.5-4B and a Qwen4 verify step on an empty cache that changed later answers (the earlier 6.1% 0.8B decode gap is resolved).
