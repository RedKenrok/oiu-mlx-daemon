# Configuration

## Commands

```text
oiu serve [SETTINGS]
oiu install [SETTINGS]
oiu uninstall
oiu help [COMMAND]
oiu --version
oiu status [--watch [--interval SECONDS]]
oiu load [MODEL] [--config FILE]
oiu bench [MODEL] [--prompt-tokens N] [--output-tokens N] [--runs N] [--config FILE] [--json]
oiu unload [--timeout SECONDS | --weights-only [--if-idle]] [--config FILE]
oiu reload [--config FILE]
oiu models [template NAME [--from REPO] [--yes]]
oiu doctor [--live]
oiu remote enable (--tailscale | --lan | --local) [--port PORT] [--bonjour] | disable | status | renew | keys (list | add LABEL | revoke LABEL)
oiu settings [describe | get KEY | set KEY VALUE ... | unset KEY ...]
oiu cache list | clear
oiu calibrate [MODEL] [--config FILE] [--dry-run] [--thorough]
oiu env [--config FILE] [--json]
oiu logs [--follow]

SETTINGS: [--config FILE] [--model DIR | --models-directory DIR] [--model-id NAME] [--socket PATH]
          [--context-window N] [--max-output-tokens N] [--temperature T] [--queue-size N] [--prefill-step-size N]
          [--idle-seconds N] [--model-idle-seconds N] [--preload true|false] [--cache-directory DIR]
          [--cache-memory-mb N] [--snapshot-interval N] [--ssd-cache-gb N]
          [--mtp true|false] [--mtp-drafts N] [--copy-drafts true|false]
          [--kv-bits 8|16] [--int8-prefill true|false] [--prompt-kernels LIST]
          [--embedding-storage auto|backed|resident] [--wire-memory true|false]
          [--keep-warm-seconds N] [--keep-warm-on-battery true|false]
          [--record-requests true|false] [--memory-guard safe|balanced|aggressive|off]
          [--tls-address ADDRESS --tls-port PORT --tls-certificate FILE
           --tls-key FILE --tls-api-key-file FILE [--tls-bonjour true|false]]
          [--http-port PORT [--http-api-key-file FILE] [--http-insecure-address ADDRESS]]
```

| Command | What it does |
|---|---|
| `serve` | Runs the daemon. When launchd started it, the daemon takes over launchd's sockets and exits after `idle_seconds` without a connection. Otherwise it creates its own Unix socket and TCP listener and runs until a signal. |
| `install` | Checks the settings, copies `oiu`, sibling `oiud`, and `.bundle` folders to `~/Library/Application Support/oiu/bin`, writes `~/Library/LaunchAgents/local.oiu.plist` (pointing launchd at `oiud serve`), removes any legacy `~/Library/Logs/oiu.log`, writes `~/Library/Application Support/oiu/endpoint.json` (mode `0600`) and loads the job with `launchctl bootstrap gui/UID`. It creates the socket directory and the cache directory with mode `0700`. A running LaunchAgent is unloaded with the `unload` timeout before `bootout`. The previous binary and plist backup stay until launchd creates the Unix socket with mode `0600`; if the socket does not appear, `install` rolls back and reports any rollback failure too. |
| `uninstall` | Unloads the LaunchAgent, and removes it, its socket file, `~/Library/Application Support/oiu/endpoint.json` and the installed program. The cache directory stays. |
| `help`, `--version` | Print help or the build metadata (version, git revision, pinned `mlx-swift-lm`, `mlx-swift`, and `mlx` commits, patch series hashes, and `ssd_cache_format`). Running `oiu` alone prints help. |
| `status` | Inspect the LaunchAgent or a foreground `oiu serve` daemon without waking it. Add `--watch` (`--interval SECONDS`, default `1.0`, minimum `0.2`) to stream live ticks with SSD I/O and answer-token deltas. Warns when the installed LaunchAgent program or sibling `oiud` binary is missing or differs in version or revision from `oiu`. See [status output](#status-output) below. |
| `load` | Warms a configured chat or embedding model into memory through `POST /v1/oiu/load` on the daemon's Unix socket. Omit `MODEL` when serving a single model. |
| `bench` | Preloads the target chat model through `POST /v1/oiu/load` and runs `--runs` (default 1) pairs of cold and cached streaming turns over the Unix socket (`--prompt-tokens`, default 512; `--output-tokens`, default 64) to measure cold prefill throughput, cold TTFT, cached TTFT, and decode throughput without linking MLX into `oiu`. |
| `unload` | Stops a running daemon (`SIGTERM`, then `SIGUSR1` after `--timeout` seconds, 60 by default) so macOS reclaims all model memory without waking a waiting service. Add `--weights-only` (and optionally `--if-idle`) to call `POST /v1/oiu/unload` on the Unix socket instead, persisting caches and dropping weights while keeping the daemon running. See [unload behaviour](#unload-behaviour) below. |
| `reload` | Validates the settings file, model catalog, TLS files and API keys, then sends `SIGHUP` to a running LaunchAgent daemon. API keys, renewed TLS certificates, the model list and live settings apply immediately without dropping active requests; model-level changes finish any running request and exit cleanly so launchd starts a fresh daemon; listener address or port changes require `oiu install`. `settings set`, `remote renew` and `models template` trigger a reload automatically when a daemon is running. |
| `models` | List each checkpoint offline: the ID that `/v1/models` lists, every name a request may use, the path and the served context limit. With `template NAME`, reads `base_model` from the checkpoint's `README.md`, downloads only its published `chat_template.jinja` from Hugging Face (with a 15-second timeout and 1 MiB size limit) into the config directory's `templates/` folder (leaving the checkpoint folder unchanged), and sets `models.FOLDER.chat_template`. |
| `doctor` | Check model files, writable directories, socket path length, HTTPS/HTTP files, resolved addresses, stale fixed IPs, certificate days left, sibling `oiud` parity (`sibling_daemon`), and whether the installed LaunchAgent program matches this `oiu` binary. This does not load weights. Add `--live` to request `/health` and `/v1/models` through the socket. This can wake the service. |
| `remote` | Enable HTTPS (`--local`, `--lan [--bonjour]`, or `--tailscale`), inspect active listeners and certificate metadata (`status`, never printing keys), renew the certificate in place (`renew`), manage per-device named keys (`keys list`, `keys add LABEL`, `keys revoke LABEL`), or turn off all network listeners (`disable`). If reinstalling the LaunchAgent fails, the previous settings file is restored when nothing else edited it meanwhile. |
| `settings` | List settings and their sources. Each checkpoint also gets rows with its effective `model_id`, `context_window` and `temperature`. The source names the place the value came from: `LaunchAgent` (a saved flag), the settings file, a `[models."FOLDER"]` table, `checkpoint limit in config.json`, `generation_config.json`, `folder name`, `default for large dense models` or `default`. A checkpoint also gets a row for `prefill_step_size` when its default differs from that of the Mac. `describe` adds explanations. `get KEY` shows one setting. |
| `settings set`, `settings unset` | Edit plain single-line TOML settings atomically. Per-model profile keys are validated in both single-model and directory mode; model discovery runs only when `model`, `models_directory` or a `models.*` key is edited. Symlinked config files and config folders are preserved when the link and its target path are owned by the user or root and not writable by group or others. Setting a key to its current value leaves the file untouched and reports `unchanged`. Use multiple key and value pairs to set the HTTPS port and required files together. Edit legacy JSON, quoted keys and multiline values by hand. |
| `cache list`, `cache clear` | Report bytes by model fingerprint (plus recorded requests and derived tokenizers) or delete stored prompt caches, recorded requests, and derived tokenizers for all models. Clearing requires the daemon lock so it never races an active daemon. |
| `env` | Print shell export lines for `eval "$(oiu env)"`: `OIU_SOCKET`, plus `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` when loopback HTTP is enabled. Without loopback HTTP it prints `OIU_SOCKET` and a comment explaining how HTTP clients can connect. With `--json`, returns the structured values and `endpoint_file` path. |
| `logs` | Print the last 50 entries from the macOS unified log for subsystem `local.oiu` (`log show --last 1h`), or report cleanly when none exist yet. `--follow` streams live entries with `log stream`. |
| `calibrate` | Finds the longest prompt that fits in the GPU's memory on this Mac, and saves 95% of it, prompt and answer together, as `models."FOLDER".context_window` in the settings file. See [calibrating the context window](#calibrating-the-context-window). |

Use `--json` with help, version, status, load, bench, unload, models, doctor, settings, cache and env commands. Each returns one JSON object. A failed report contains an `error` field and returns a nonzero exit code.

By default, models, doctor, settings, cache and env use the installed LaunchAgent's saved settings when present. Add `--config FILE` (or `--config=FILE`) to inspect or edit a specific file without saved flags. `settings set` and `settings unset` automatically send `SIGHUP` (`oiu reload`) to a running LaunchAgent so live settings apply without stopping a running answer, and tell you when a change needs a restart or `oiu install`. Saved flags continue to override the file until you reinstall without them.

The LaunchAgent runs `oiud serve` with the settings flags given to `install`, in the directory `install` ran in. So the daemon reads the same configuration file and flags. It declares the Unix socket (named `unix`, mode `0600`), one TCP socket per resolved TLS address (named `https`, optionally advertising Bonjour `_oiu._tcp` when `tls.bonjour = true`), and one TCP socket per resolved HTTP address (named `http`) when `http.port` is set. It sets no `KeepAlive`, so launchd does not start the daemon again after an idle exit, sets `ProcessType` to `Interactive`, so macOS does not slow the daemon down, sets `ExitTimeOut` to 120 seconds, so a running answer and SSD cache writes are not cut off by launchd's 20-second default, and raises `SoftResourceLimits.NumberOfFiles` to 4096. Operational logs go to the macOS unified log (subsystem `local.oiu`) instead of a growing text file, and crash reports still go to the system crash log. After a change of `socket`, `tls` or `http`, run `install` again (or use `oiu remote`), because launchd holds the sockets.

### Status output

`oiu status` reports states `not installed`, `inactive` (installed but not loaded in launchd), `waiting`, `running`, or `running (foreground)` (detected from `daemon.json` without connecting to the socket). A running daemon also reports `pid`, `memory_mb`, `model_state` (`configured`, `loading`, `loaded`, or `unloading`), `model`, `last_load_error` (when a load failed), `experts_in_memory`, `expert_memory_mb` and `other_model_memory_mb` (with [expert streaming](#expert-streaming-expert_memory_gb): the experts per layer in memory, their size, and the rest of the model without prompt caches), `queued`, `segmentation_fallbacks`, `stopping`, the active `request` (`reading prompt`, `generating`, or `none`, with `request_prompt_tokens` and `request_seconds`), and accumulated `counters` (compact summary in text mode; full structured counts for requests, tokens, cache decisions, SSD bytes, drafts, copies, loop stops, model loads/switches, peak memory, and pressure events in `--json`). The daemon flushes `daemon.json` in `cache_directory` at most once per second and never writes prompt or answer text there. With `--watch`, terminal output redraws in place and `--json` prints one JSON object per line with per-tick SSD and answer-token deltas.

### Unload behaviour

Without `--weights-only`, `oiu unload` sends `SIGTERM` via `launchctl` and gives the running request up to `--timeout` seconds (default 60) to finish while queued requests receive 503 `server_shutting_down`. If the request is still running after `--timeout` seconds (or immediately with `--timeout 0`), `unload` sends `SIGUSR1` so the daemon stops after its current prefill chunk or token, writes its newest prompt caches to SSD within the stop deadline, and exits while launchd keeps the socket open. When no daemon is running, it reports `not loaded` without connecting to the socket. With `--weights-only` (and optional `--if-idle`), it sends `POST /v1/oiu/unload` over the Unix socket while still skipping the socket if neither a LaunchAgent nor a foreground daemon is running.

## Settings

Both `serve` and `install` read `~/.config/oiu/config.toml`. If it is absent, they look for `~/.config/oiu/config.json`. A malformed TOML file reports an error. The daemon reads only one file. Use `--config FILE` (or `--config=FILE`) to select a different TOML or JSON file. Every CLI flag accepts both `--flag value` and `--flag=value`. A missing file leaves the defaults in place. Flags override individual file settings.

Use underscores in keys and quote string values. Paths may start with `~`. Write `record_requests = false` or `record_requests = true` without quotes. Put the [HTTPS settings](../remote-access.md#manual-tls-configuration) in a `[tls]` table after all top-level keys. Keys stay flat in the TOML regardless of whether `oiu settings` displays them under `basic` or `tuning`. See the [local example](../getting-started.md#run).

The tables below are generated from `SettingDescriptor.all` (`make docs` updates them alongside `completions/` and `man/oiu.1`).

<!-- BEGIN GENERATED SETTINGS -->
### Basic settings

| Key | Flag | Default | Reload | Meaning |
|---|---|---|---|---|
| `model` | `--model` | none | restart | Path to one MLX checkpoint folder, with config.json, weights and tokenizer. |
| `models_directory` | `--models-directory` | `~/Models` when `model` is unset | restart | Parent directory of MLX checkpoints, used when model is unset. |
| `model_id` | `--model-id` | none | restart | Alias listed by /v1/models instead of the checkpoint folder name. |
| `context_window` | `--context-window` | 32768, or 65536 on a Mac with 32 GB or more | restart | Maximum prompt and answer tokens combined, capped at the checkpoint's limit. |
| `max_output_tokens` | `--max-output-tokens` | 16384 | live | Default output token limit for requests that send no max_tokens or max_output_tokens. |
| `temperature` | `--temperature` | checkpoint `generation_config.json`, then 0.7 | live | Sampling temperature when a request sends none. |
| `idle_seconds` | `--idle-seconds` | 600 | live | Seconds without generation before an idle LaunchAgent exits. |
| `model_idle_seconds` | `--model-idle-seconds` | 300 (capped at `idle_seconds`) | live | Seconds without generation before unloading model weights; zero disables unloading. |
| `preload` | `--preload` | false | restart | Load the model at startup instead of waiting for the first generation request. |
| `ssd_cache_gb` | `--ssd-cache-gb` | 5 | live | Shared SSD prompt cache budget in GB; zero disables SSD persistence globally or per model. |
| `memory_guard` | `--memory-guard` | `balanced` | live | How much memory pressure the daemon accepts before refusing prompts or freeing caches. |
| `socket` | `--socket` | `~/run/oiu.sock` | reinstall | Unix socket path. |
| `cache_directory` | `--cache-directory` | `~/Library/Caches/oiu` | restart | Directory for prompt caches, daemon state and recordings. |
| `tls.address` | `--tls-address` | `loopback` | reinstall | Bind address for the HTTPS listener: loopback, lan, tailscale, all or one explicit IP. |
| `tls.port` | `--tls-port` | none | reinstall | HTTPS TCP port; setting a port enables the TLS listener. |
| `tls.certificate` | `--tls-certificate` | none | live | PEM certificate chain for HTTPS. |
| `tls.key` | `--tls-key` | none | live | PEM private key for HTTPS (mode 0600). |
| `tls.api_key_file` | `--tls-api-key-file` | none | live | File containing the Bearer / x-api-key secret for HTTPS. |
| `tls.bonjour` | `--tls-bonjour` | false | reinstall | Advertise the HTTPS socket over Bonjour as _oiu._tcp. |
| `http.port` | `--http-port` | none | reinstall | Plain HTTP TCP port (loopback by default); cannot match tls.port. |
| `http.api_key_file` | `--http-api-key-file` | `tls.api_key_file` when set, else required | live | File containing the API key for the plain HTTP listener. |
| `http.insecure_address` | `--http-insecure-address` | `loopback` | reinstall | Bind address for the plain HTTP listener: loopback, lan, tailscale, all or an explicit IP. |

### Tuning settings

| Key | Flag | Default | Reload | Meaning |
|---|---|---|---|---|
| `queue_size` | `--queue-size` | 32 | live | Waiting requests allowed besides the active request. |
| `prefill_step_size` | `--prefill-step-size` | 512, or 2048 on a Mac with 32 GB or more (512 for large dense models) | live | Prompt tokens processed per forward pass during prefill. |
| `cache_memory_mb` | `--cache-memory-mb` | 512 (2048 on 32 GB, 4096 on 64 GB, 8192 on 128 GB+) | live | Memory in MiB for older prompt caches besides the most recent conversation. |
| `snapshot_interval` | `--snapshot-interval` | 16384 | live | Tokens between extra snapshots during long prefills; zero disables them. |
| `mtp` | `--mtp` | true | restart | Draft tokens with the checkpoint's MTP head when one is present. |
| `mtp_drafts` | `--mtp-drafts` | 1 (the whole block with a DFlash 2 draft model) | live | Maximum tokens drafted per model step, from 1 to 15. An MTP head drafts at most 7. Above 1, each step chooses how many. Use 3 for Qwen3.8-27B. |
| `copy_drafts` | `--copy-drafts` | true | live | Draft tokens by copying repeated spans of the conversation, with or without MTP. |
| `kv_bits` | `--kv-bits` | 16 | restart | Bit width for plain attention KV caches (16 default, or opt-in 8 for more context with small measured drift). |
| `int8_prefill` | `--int8-prefill` | false | restart | Read long prompts with 8-bit activations on M5 and newer GPUs (Qwen3.5, Qwen3.8, Qwen4 and Muse Glimmer; faster, with small measured drift). |
| `prompt_kernels` | `--prompt-kernels` | all that beat MLX on this GPU | live | Enabled Qwen4 prompt-step Metal kernels, comma-separated or TOML array (or none/all). By default, all five run on every Apple Silicon GPU (M5 and newer use tensor units; M1 to M4 use simdgroup_matrix). |
| `embedding_storage` | `--embedding-storage` | `auto` | restart | Keep lookup-only tables in the checkpoint file (backed), in memory (resident), or auto. |
| `expert_memory_gb` | `--expert-memory-gb` | 0 | restart | Most memory in GB for the routed experts of Qwen4 or Mistral 5 Nano, or auto for as many as fit. The others are read from the SSD when needed, which is slower. Zero keeps all in memory, unless the weights are larger than the GPU working set. |
| `wire_memory` | `--wire-memory` | true | restart | Keep MLX weight and cache buffers wired up to the GPU working set between requests. |
| `keep_warm_seconds` | `--keep-warm-seconds` | 300 | live | Seconds to keep the GPU awake after the last request; zero disables keep-warm ticks. |
| `keep_warm_on_battery` | `--keep-warm-on-battery` | true | live | Run keep-warm GPU ticks while the Mac is on battery power. |
| `record_requests` | `--record-requests` | false | live | Write full request bodies into requests/ in cache_directory for local replay. |
<!-- END GENERATED SETTINGS -->

A large dense model has a hidden size of at least 5,120 in its `config.json` and no experts, such as Qwen3.8-27B and Muse Glimmer. It reads prompts in steps of 512 tokens, because long prompts of Muse Glimmer with `int8_prefill` are slower in longer steps ([performance](../technical/performance.md#prompt-steps-of-large-dense-models)). `oiu settings get models.FOLDER.prefill_step_size` shows the step of one model.

## 8-bit KV cache (`kv_bits = 8`)

Setting `kv_bits = 8` (globally or inside `[models."FOLDER"]`) stores plain attention caches (`KVCacheSimple`) as 8-bit affine `QuantizedKVCache` with `group_size = 64` from token 0. Sliding-window caches (`RotatingKVCache`), recurrent layers (`MambaCache`), and MTP drafter caches stay 16-bit. On Qwen4, the attention keys and values take 8 bits, and the indexer keys next to them stay 16-bit, because they decide which blocks attention reads. That takes the cache from 23,200 to 13,600 bytes per token (-41.4%). A build with only the required patches keeps Qwen4 at 16 bits and writes a log line. Mistral 5 always keeps 16 bits, also with a log line, because its attention cannot read an 8-bit cache. On Qwen4, 8 bits changed no top token with a clear lead over 128 answer tokens, and long prompts were read 5 to 13% faster ([performance](../technical/performance.md#qwen4-with-an-8-bit-cache)). On the Mac mini (M6, 32 GB), its calibrated context window is 210,944 tokens at 8 bits and 122,880 at 16 bits. Changing `kv_bits` separates SSD cache fingerprints automatically and marks existing calibrations as stale.

**Recommended for Qwen4.** On an M5 or newer Mac, set 8 bits for Qwen4 and calibrate again. The default stays 16 bits, because one setting covers all models, and the answers change a little. The speed on M1 to M4 is not measured.

```toml
[models."Qwen4-35B-A3B-oQ4e-mtp"]
kv_bits = 8
```

On an 8 GB Mac with `Qwen3.5-4B-OptiQ-4bit` (`mtp = false`), `kv_bits = 8` cuts attention KV bytes per token by 46.9% and raises the calibrated `context_window` from `31,744` tokens to **`76,800` tokens** (2.42x, enabled by 64-row query tiling in `common/tiled-quantized-prefill-attention` for `head_dim = 256` prefill).

Measured drift against 16-bit KV caches (teacher forcing across agent, file-edit, and story prompts on the MacBook Air (M1, 8 GB), `mlx-swift-lm` `dd9d655b`):

| Model | Bytes per token (16-bit -> 8-bit) | Mean probability drift | Worst probability drift | Leading-token flips | `tools/eval` pass rate |
|---|---|---|---|---|---|
| Qwen3.5-0.8B-OptiQ-4bit | 12,288 -> 6,528 (-46.9%) | 0.0020 to 0.0115 | 0.0511 | 4 of 127 | not measured |
| Qwen3.5-4B-OptiQ-4bit | 32,768 -> 17,408 (-46.9%) | 0.0002 to 0.0084 | 0.0386 | 2 of 127 | not measured |
| Qwen3.5-9B-OptiQ-4bit (Mac mini (M6, 32 GB), `4ad9076`) | 32,768 -> 17,408 (-46.9%) | 0.0002 to 0.0110 | 0.0612 | 1 of 127 | 6 of 10 (16-bit: 7 of 10) |
| Qwen3.8-27B-OptiQ-4bit (Mac mini (M6, 32 GB), `4ad9076`) | 65,536 -> 34,816 (-46.9%) | 0.0007 to 0.0098 | 0.0611 | 0 of 127 | 8 of 10 (16-bit: 8 of 10) |
| Muse-Glimmer-1.5-30B-MLX-4bit (Mac mini (M6, 32 GB), `4ad9076`) | 13,312 -> 7,072 (-46.9%) | 0.0007 to 0.0086 | 0.0488 | 0 of 125 | not measured |
| Muse-Glimmer-1.5-30B-oQ4e (Mac mini (M6, 32 GB), `4ad9076`) | 13,312 -> 7,072 (-46.9%) | 0.0034 to 0.0118 | 0.1178 | 3 of 125 | not measured |
| Gemma | not measured | not measured | not measured | not measured | not measured |

The pass rates come from one attempt per task, so a difference of one task says little ([performance](../technical/performance.md#uios-evaluation-tasks)). On the Mac mini (M6, 32 GB), an 8-bit cache is as fast as a 16-bit cache on Qwen3.5-9B, and reads prompts 4% slower on Qwen3.8-27B. M1 to M4 read prompts over an 8-bit cache in a slower way ([performance](../technical/performance.md#long-contexts-with-16-bit-and-8-bit-caches)). So use it there when you need a longer context or more free memory.

## INT8 prefill (`int8_prefill = true`)

Setting `int8_prefill = true` (globally, inside `[models."FOLDER"]`, with `--int8-prefill true`, or with `oiu settings set models.FOLDER.int8_prefill true`) reads long prompts with 8-bit activations. It is off by default, and a daemon restart applies it. The products then run on the integer path of the GPU's tensor units. Which products do so depends on the model family:

- **Qwen3.5, Qwen3.8, Qwen4 and Muse Glimmer: the large dense products**, with MLX's own INT8 path ([patch](../../patches/mlx/int8-dense-products.md)). It takes prompt steps of at least 32 tokens, and 4-bit, 6-bit or 8-bit weights of at least 4,194,304 values in groups of 64 or more. Each group of the activations gets its own scale. Smaller products stay 16-bit, because rounding costs them more than it gains.
- **Qwen4: also the routed experts**, with a kernel based on oMLX (`qwen4/int8-prefill-experts`). It takes prompt steps of at least 128 tokens, and rounds each token row with one scale (`max|x| / 127`). The router and the shared expert stay 16-bit.

Prompts are read 19 to 22% faster on Qwen3.5, 19 to 21% faster on Qwen3.8 and 20 to 25% faster on Muse Glimmer. Long prompts are read 10 to 13% faster on Qwen4.

Decoding and MTP verify steps stay 16-bit.

It works only where all of these hold, and the daemon log says why when it does not (`INT8 prefill: on (...)` when it does):

- The model family has a measured path (`ModelFamily.int8PrefillPaths`): Qwen3.5, Qwen3.8, Qwen4 and Muse Glimmer.
- The GPU has tensor units (M5 and newer).
- The build has the speed patches (not `PATCH_SET=required`). On Qwen4, the `experts` prompt kernel is also on.

A cache built with 8-bit activations holds other numbers than one built without, so the setting separates SSD cache fingerprints. The turn cache in memory starts empty after the restart.

On Qwen3.8-27B-OptiQ-4bit, a prompt of 21,133 tokens takes 58.4 s instead of 72.0 s, and the answers pass the full drift check. Qwen3.5-4B passes it too. Qwen3.5-9B stays within the limits for the answer tokens, but misses the limit for unlikely alternatives ([performance](../technical/performance.md#int8-prefill-with-mlxs-dense-products)).

Measured on the Mac mini (M6, 32 GB) with `Qwen4-35B-A3B-oQ4e-mtp` ([performance](../technical/performance.md#int8-prefill-on-qwen4)):

| Measure | 16-bit prefill | `int8_prefill = true` |
|---|---|---|
| 3,791-token prompt | 2.26 s | 2.03 s (10% faster) |
| 22,517-token prompt | 14.54 s | 13.12 s (10% faster) |
| 36,800-token prompt | 24.50 s | 21.63 s (12% faster) |
| Largest answer-token log-probability change (teacher forcing, 4,000 + 128 tokens) | noise limit 1.12 | 0.39 |
| Mean answer-token log-probability change | noise limit 0.064 | 0.026 |
| Top tokens with a clear lead that changed, over 128 answer tokens | | 0 |
| `tools/eval` pass rate | not measured | not measured |

## Expert streaming (`expert_memory_gb`)

A mixture-of-experts model splits part of each layer into many small networks, called experts, and uses only a few of them per token. oiu can keep some of them in memory, and read the others from the checkpoint file on the SSD when a step needs them. A daemon restart applies a change of the setting.

| Value | Experts in memory |
|---|---|
| `0` (default) | All of them, when the weights fit in the GPU working set. Otherwise oiu does the same as with `"auto"`, and the log says so. |
| `"auto"` | As many as fit. Some leave memory when a request or another program needs the room. |
| A number | At most that many GB, and also fewer when the room is needed. |

Use it for a longer context, or to leave memory for other programs. While some experts are on the SSD, MLX keeps at most 1 GB of freed buffers for reuse. The number of experts in memory does not change the answers: a missing expert is always read, and never skipped.

- **All experts in memory cost no speed.** With `"auto"`, the model is as fast as with 0 for as long as they fit.
- **Shrinking.** Before a request, oiu first moves an unused image encoder and other conversations out of memory. When the request still does not fit, experts leave. The same happens after a memory pressure warning that `memory_guard` reacts to, and when an answer gets longer than the room that oiu made for it. This also works while an answer is being written: the answer pauses for the change and then continues with the same tokens. A change frees at least an eighth of the experts and takes about a second. oiu never goes below a quarter of the experts by itself, or below your number when that is lower.
- **Growing.** Experts come back after 60 seconds without a request, when there is room for 65,536 tokens of prompts next to them. After a memory pressure warning, that takes at least 10 minutes. When there is no room yet, oiu tries again after the same time. Growing can take several seconds. A request that comes in the meantime stops it, and finds the number of experts from before.
- **Fewer experts make the model slower.** Performance has the speeds of [Qwen4](../technical/performance.md#expert-streaming-on-qwen4) and [Mistral 5 Nano](../technical/performance.md#mistral-5-nano-on-the-mac-mini-m6-32-gb). Free memory helps, because macOS keeps recently read experts there. Long prompts lose the most, because one prompt step uses almost every expert.
- **Prompt steps grow with the free memory.** A longer step reads the experts fewer times. So oiu reads a prompt in steps of up to 8,192 tokens as long as the memory allows it, and never moves another conversation out of memory for it. A step of 8,192 tokens needs about 4 GB more than one of 2,048 while the prompt is read. Set `prefill_step_size` to choose a fixed step, also when it is the default value; the next load of the model applies it. A request stops only between two steps, so cancelling a long prompt can take several seconds longer. The length of a step changes the rounding, so an answer at temperature 0 can differ when less memory is free.
- **It covers only the experts.** The rest of the model, the MTP head, the prompt caches and the peak of a step need memory too. All experts of `Qwen4-35B-A3B-oQ4e-mtp` are 18.1 GB, and those of `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` (Mistral 5 Nano) are 47.9 GB. The rest of Mistral 5 Nano takes about 5 GB.
- **Every layer keeps the same number of experts,** and the one that was used the longest ago leaves first. A token must find all of its experts in memory, so there is a lower limit: 8 per layer for Qwen4, or 0.6 GB, and 10 per layer for Mistral 5 Nano, or 0.9 GB.
- **Keep the checkpoint on a fast SSD.** Do not change or move its files to another disk while the model is loaded.

It works for Qwen4 and Mistral 5 Nano. For other models, and in a build with `PATCH_SET=required`, the daemon log says that all experts are in memory. When it works, the log says for example `64 of 256 experts per layer in memory, 4.5 GB, after the load`, and again after each change. `oiu status` shows the [memory of the experts](#status-output). The [log line](#log) of a request has `expert_reads` and `expert_read_gb` when some experts were on the SSD. Run `oiu calibrate` again after a change of the setting: it measures with as few experts as oiu shrinks to, so it finds a much larger context window.

## Memory guard

`memory_guard` sets the memory that stays free for macOS and other programs, and what the daemon does on the system's memory pressure events. When a request gets its turn, the daemon counts the free memory: free, inactive, purgeable and speculative pages, plus the tier's share of other programs' active memory (excluding the daemon's own unwired footprint so its weights and prompt caches are not counted as compressible), plus MLX's buffer cache, minus the tier's reserve. macOS compresses memory two to three times, so half of other programs' active memory can go to the compressor without swapping. When the new tokens of a prompt do not fit, the image encoder first leaves memory, unless the request has a new image. Then the daemon moves older conversations out, and then the last one, but never the conversation that the request continues. At last it frees memory of the experts with [expert streaming](#expert-streaming-expert_memory_gb). A prompt that still does not fit gets 503 `insufficient_memory`. A prompt that cannot fit even with every cached prompt out of memory and the fewest experts gets it before it takes a place in the queue.

| Value | Reserve | Active memory that may be compressed | Warning | Critical, under launchd | Critical, started by hand |
|---|---|---|---|---|---|
| `safe` | 15% of RAM, 2 to 12 GB | none | free cold caches | stop and exit | free cold caches |
| `balanced` | 10% of RAM, 1.5 to 6 GB | a quarter | free cold caches | stop and exit | free cold caches |
| `aggressive` | 5% of RAM, 1 to 3 GB | half | ignore | free cold caches | free cold caches |
| `off` | none, no admission check | | ignore | ignore | ignore |

Use `aggressive` on a Mac that mostly runs the model, such as a 32 GB Mac with a large model. "Free cold caches" moves every prompt cache except the most recent one to the SSD, and frees memory of the experts with [expert streaming](#expert-streaming-expert_memory_gb). "Stop and exit" stops the running request after its current prefill chunk or token with a `memory_pressure` error event, writes the newest prompt caches within a 5-second deadline, and exits, so launchd starts a fresh daemon on the next request.

The guard counts system memory. A large model can also run out of GPU memory first: macOS limits the memory the GPU may use (its working set, set by `iogpu.wired_limit_mb`), and above it the prompt fails part way through. The daemon then answers 503 `insufficient_memory`, moves every prompt cache out of memory, and goes on serving. To refuse such prompts before they start, set the context window below the limit with `oiu calibrate`.

## Calibrating the context window

`oiu calibrate` measures how many tokens fit on this Mac, and saves a context window below that.

1. It asks launchd without connecting to the socket, refuses to start while a LaunchAgent daemon or another oiu, oMLX or mlx-lm runs, and holds the cache directory's lock while it runs so a daemon that launchd starts meanwhile exits at once. It only probes the socket when no LaunchAgent is installed, so an asleep LaunchAgent is never woken.
2. It loads the model with the SSD cache and the in-memory cache off, and reads two short prompts of random tokens. From their memory use, it works out how many tokens fit. Between tries it frees all memory of the last try. It stops when swap grows by more than 2 GB.
3. It takes 95% of that number, prompt and 512-token answer together, rounded down to a multiple of 1,024. It then tries a prompt of that length. When that fails, it tries 10% less, and after that it searches below. It only saves a window that passed. `/v1/models` reports the saved window as `max_model_len`, and clients such as uio keep their own margin below it, so the daemon keeps only a small one. The setting goes into the model's `[models."FOLDER"]` table, so other settings and comments stay as they are. `--dry-run` measures without saving.
4. With `--thorough`, it searches with full prompts instead: it doubles the length from 32,768 tokens until a prompt fails, and then halves the gap until 4,096 tokens are left. This takes about eight times as long, and gave a 4% larger window on Qwen4.
5. It records the GPU working set it measured with in `calibration.json` in the cache directory. The daemon also uses the measured limit, the longest prompt that fit plus its answer, as a budget for the prompt caches in memory: before a request, the least recently used caches leave memory until their tokens and the request's new tokens and the room for its answer fit, except the cache the request continues. The room for the answer is the longest of the last 8 answers, at least 4,096 tokens and at most `max_tokens`. When an answer outgrows its room, more caches leave memory while it is written. Without a calibration, only `cache_memory_mb` limits them. When the working set differs at a later start, for example after a change of `iogpu.wired_limit_mb`, the daemon logs that the context window should be calibrated again.

It takes 3 to 7 minutes for a large model, and up to 25 minutes when the first estimate does not fit. It fills the GPU's memory on purpose. A `--context-window` flag saved in the LaunchAgent wins over the file, and the command says so. Run `oiu install` again without the flag in that case.

## Directory settings

The daemon scans visible immediate children at startup. A candidate contains `config.json`, at least one `.safetensors` file, and either `tokenizer.json` or `tiktoken.model` with `tokenizer_config.json`. Discovery checks filenames. Loading the selected model checks whether MLX supports it. Names must be unique after applying IDs. A named profile must match a folder. A command-line model selection replaces the file selection.

Each `[models."FOLDER"]` table accepts `enabled` (default true), `model_id`, `chat_template`, `draft_model`, `context_window`, `max_output_tokens`, `temperature`, `prefill_step_size`, `snapshot_interval`, `cache_memory_mb`, `ssd_cache_gb`, `mtp`, `mtp_drafts`, `copy_drafts`, `kv_bits`, `int8_prefill`, `prompt_kernels`, `embedding_storage`, `expert_memory_gb`, `wire_memory`, `keep_warm_seconds`, `keep_warm_on_battery`, `preload` and `model_idle_seconds`. `chat_template` points to a Jinja file for checkpoints whose authors ship Python chat-rendering code instead of a Jinja template. `draft_model` points to a separate MTP drafter folder (such as `Qwen3.8-27B-MTP-4bit`); when it is unset, oiu uses the checkpoint's own MTP head from top-level weight files or `optiq/mtp.safetensors`. `oiu settings get models.FOLDER.draft_model` reports which drafter is in use and where it came from. A profile only holds the settings that differ. The others come from the global values. A single `model` also uses the table of its folder name, so a checkpoint keeps its settings when it moves into a directory. The equivalent CLI key is `models.FOLDER.KEY`. See [the directory example](../getting-started.md#serve-several-models).

Each value goes through these layers. A later layer wins.

| Setting | Layers |
|---|---|
| `context_window` | the default (32768, or 65536 with 32 GB or more), the global TOML value, the profile, an explicit flag. Then the checkpoint's declared limit caps the result. |
| `temperature` | 0.7, the checkpoint's `generation_config.json`, the global TOML value, the profile, an explicit flag, the request. |
| other numbers | the default, the global TOML value, the profile, an explicit flag. |

`/v1/models` lists each checkpoint once, under its alias or else its exact folder name. A request may also use the folder name, or the folder name in lower case. The daemon refuses to start when one name could select two checkpoints, for example an alias that equals another folder's name.

## Signals and exit codes

| Event | Result |
|---|---|
| `SIGINT` or `SIGTERM` | First signal stops accepting new connections, finishes the running request, writes the newest prompt caches to the SSD within a 15-second deadline, and exits with status 0. A daemon started by hand removes its own socket file if it still owns the path. Under launchd, the socket stays with launchd. A second signal exits at once with status 130 (`SIGINT`) or 143 (`SIGTERM`). |
| `SIGUSR1` | Stops accepting new connections, stops the running request after its current prefill chunk or token, writes the newest prompt caches to the SSD within a 15-second deadline, and exits with status 0. `oiu unload` sends this when `--timeout` expires (or at once with `--timeout 0`). |
| `SIGHUP` | Reloads settings, API keys, TLS certificates and the model list without dropping active requests. Invalid settings are rejected with one log line and the previous settings stay active. Model-level changes drain any active request and exit cleanly for launchd restart. `oiu reload` sends this signal. |
| No connection for `idle_seconds`, under launchd | Stops accepting connections, answers the connections it has accepted, writes the newest prompt caches to the SSD within a 15-second deadline, and exits with status 0. |
| A memory pressure event | Depends on [`memory_guard`](#memory-guard). The daemon moves every prompt cache except the most recent one out of memory, onto the SSD when the SSD cache is on. With [expert streaming](#expert-streaming-expert_memory_gb), it then also frees memory of the experts. A running request does this itself, between two tokens or two parts of its prompt, and then continues. |
| An exit for critical memory pressure, under launchd | Stops accepting connections, stops the running request after its current prefill chunk or token with a `memory_pressure` error event, answers waiting requests with 503 `memory_pressure`, writes the newest prompt caches to the SSD within a 5-second deadline, and exits with status 0. |
| A setting is missing or wrong, or the model does not load | Prints `oiu: MESSAGE` and exits with status 1. |
| Another daemon holds the cache directory, or something answers on the socket of a daemon started by hand | Prints `oiu: MESSAGE` and exits with status 1. |
| `install` or `uninstall` fails, for example in `launchctl` | Prints `oiu: MESSAGE` and exits with status 1. |
| Unknown command | Prints an error and exits with status 1. |

## Discovery file (`endpoint.json`)

`oiu install` and every daemon start write `~/Library/Application Support/oiu/endpoint.json` with mode `0600` (inside a `0700` directory). `oiu uninstall` removes it. Programs can read this file instead of parsing `config.toml`:

```json
{
  "version": 1,
  "socket": "/Users/name/run/oiu.sock",
  "apis": ["openai-chat", "openai-completions", "openai-responses", "anthropic-messages"],
  "https": {
    "url": "https://127.0.0.1:8443",
    "api_key_file": "/Users/name/.config/oiu/api-key"
  },
  "http": {
    "url": "http://127.0.0.1:11435",
    "api_key_file": "/Users/name/.config/oiu/api-key"
  }
}
```

- `version` is the contract version (`1`).
- `https` and `http` appear only when those listeners are enabled. They carry the path of the API key file (`api_key_file`), never the key itself.
- The file holds no model names, so it does not change when models change.

## Log

The daemon writes operational messages to the macOS unified log (`os_log`, subsystem `local.oiu`, categories `server`, `engine`, `cache` and `config`). A daemon started by hand with `oiu serve` also mirrors each line to standard error so its terminal stays readable. Under launchd, logs go only to the unified log; read them with `oiu logs`, `oiu logs --follow`, or `log stream --predicate 'subsystem == "local.oiu"'`. The first line at every start logs `oiu VERSION (REVISION) lm=COMMIT:PATCHES mlx=COMMIT:PATCHES`. It never logs prompt or answer text.

Every HTTP request receives a short random ID in its `X-Request-Id` response header, and every log line emitted for that request begins with `req=ID`. After each generation request, one line:

```text
req=req_4f2a8c19e0b1 request queue=0.00s prompt=20510 reused=19870 prefill=6.10s generated=312 reasoning=140 decode=16.4/s finish=tool_calls cache=hit prepare=0.08s drafts=210/268
```

| Field | Meaning |
|---|---|
| `req` | Short random request ID matching the HTTP `X-Request-Id` response header. |
| `queue` | Seconds spent waiting for the model after preparation and the initial streaming writes. Zero if the model was already available. |
| `prepare` | Seconds spent parsing, optionally recording, rendering, tokenizing, validating and reserving a place. |
| `prompt` | Prompt tokens. |
| `reused` | Prompt tokens taken from the turn cache. |
| `prefill` | Seconds spent reading the rest of the prompt. |
| `generated`, `reasoning` | Generated tokens, and how many of them were reasoning. |
| `decode` | Generated tokens per second. |
| `finish` | `stop`, `length`, `loop` (the response repeated one block of tokens back to back, and the loop detector stopped it; sent to clients as `length` / `max_tokens` with `oiu_stop_detail`) or `tool_calls`. When the client left during generation, the line ends with `(client left)`. |
| `drafts` | Only with the MTP head: the guessed tokens the model accepted, and all guessed tokens, copies included. |
| `copies` | Only when a step checked a copy: the copied tokens the model accepted, and the copied tokens. |
| `expert_reads` | Only with `expert_memory_gb`: the experts that were read from the SSD, and all experts that the steps used, counted once per layer and step. |
| `expert_read_gb` | Only with `expert_memory_gb`: the GB of experts that were read. |
| `cache` | `miss` when nothing was reused. `hit` when the request continues a cache entry. `branch` when the request reuses the start of an entry that another conversation, or an earlier form of this one, still needs, so the request works on a copy. `disk` when the request continues an entry read from the SSD cache. |

When the client leaves during generation, the counts and times cover the work up to that point.

The SSD cache logs `wrote N prompt caches to the SSD in S s` after it writes entries that no longer fit in memory, and `wrote the prompt caches to the SSD in S s` before an idle exit or a model switch. A failed write or read logs `could not write a prompt cache to the SSD` or `could not read a prompt cache from the SSD`, with the reason. When an entry loads but the MTP head's part of it does not, the daemon logs `could not read the MTP head's cache from the SSD` and continues that conversation without drafts. Such a failure only costs speed. When the model has cache layers the SSD cache cannot store, the daemon logs `the SSD cache cannot store the cache layers of this model, so it is off` at start.

Under memory pressure, the daemon logs `memory pressure warning, moving cold prompt caches out of memory` and then `moved N prompt caches out of memory in S s`, which ends with `during a request` when a request was running. Under critical pressure with launchd, it logs `critical memory pressure, stopping the running request and exiting` and `wrote the latest prompt cache to the SSD in S s`. To make room for a request or a long answer, it logs `moved N cached prompts out of memory to stay within the calibrated N tokens` or `moved N cached prompts out of memory to leave G GB for the request`.

Other lines report a refused request (`request refused: STATUS CODE: MESSAGE`), a failed request, a client that left while waiting, tool calls the model wrote but that did not parse, and calls to a tool that the request did not declare (`the model called a tool that the request did not declare; passing the call on`). The name of that tool is not logged.

Under launchd, the daemon also logs when it takes over the sockets (`took over the sockets from launchd as MODEL, context window N`), when it exits (`no request for N s, exiting`), and when it drops a connection that the client closed while it waited in the socket's queue.
