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
          [--exit-after TIME] [--unload-after TIME] [--preload true|false] [--cache-directory DIR]
          [--memory-cache SIZE] [--snapshot-interval N] [--disk-cache SIZE]
          [--drafting LIST] [--mtp-drafts N] [--kv-bits auto|8|16] [--prefill-bits 8|16]
          [--prompt-kernels LIST]
          [--embedding-storage auto|file|memory] [--expert-memory all|auto|SIZE]
          [--mtp-expert-streaming true|false]
          [--wire-memory true|false] [--keep-warm TIME] [--keep-warm-on-battery true|false]
          [--record-requests true|false] [--memory-guard safe|balanced|aggressive|off]
          [--tls-address ADDRESS --tls-port PORT --tls-certificate FILE
           --tls-key FILE --tls-api-key-file FILE [--tls-bonjour true|false]]
          [--http-port PORT [--http-api-key-file FILE] [--http-insecure-address ADDRESS]]
```

| Command | What it does |
|---|---|
| `serve` | Runs the daemon. When launchd started it, the daemon takes over launchd's sockets, and exits when it has not generated anything for the time in [`exit_after`](#idle-times-exit_after-and-unload_after). Otherwise it creates its own Unix socket and TCP listener and runs until a signal. |
| `install` | Checks the settings, copies `oiu`, sibling `oiud`, and `.bundle` folders to `~/Library/Application Support/oiu/bin`, writes `~/Library/LaunchAgents/local.oiu.plist` (pointing launchd at `oiud serve`), removes any legacy `~/Library/Logs/oiu.log`, writes `~/Library/Application Support/oiu/endpoint.json` (mode `0600`) and loads the job with `launchctl bootstrap gui/UID`. It creates the socket directory and the cache directory with mode `0700`. A running LaunchAgent is unloaded with the `unload` timeout before `bootout`. The previous binary and plist backup stay until launchd creates the Unix socket with mode `0600`; if the socket does not appear, `install` rolls back and reports any rollback failure too. |
| `uninstall` | Unloads the LaunchAgent, and removes it, its socket file, `~/Library/Application Support/oiu/endpoint.json` and the installed program. The cache directory stays. |
| `help`, `--version` | Print help or the build metadata (version, git revision, pinned `mlx-swift-lm`, `mlx-swift`, and `mlx` commits, patch series hashes, and `disk_cache_format`). Running `oiu` alone prints help. |
| `status` | Inspect the LaunchAgent or a foreground `oiu serve` daemon without waking it. Add `--watch` (`--interval SECONDS`, default `1.0`, minimum `0.2`) to stream live ticks with disk I/O and answer-token deltas. Warns when the installed LaunchAgent program or sibling `oiud` binary is missing or differs in version or revision from `oiu`. See [status output](#status-output) below. |
| `load` | Warms a configured chat or embedding model into memory through `POST /v1/oiu/load` on the daemon's Unix socket. Omit `MODEL` when serving a single model. |
| `bench` | Preloads the target chat model through `POST /v1/oiu/load` and runs `--runs` (default 1) pairs of cold and cached streaming turns over the Unix socket (`--prompt-tokens`, default 512; `--output-tokens`, default 64) to measure cold prefill throughput, cold TTFT, cached TTFT, and decode throughput without linking MLX into `oiu`. |
| `unload` | Stops a running daemon (`SIGTERM`, then `SIGUSR1` after `--timeout` seconds, 60 by default) so macOS reclaims all model memory without waking a waiting service. Add `--weights-only` (and optionally `--if-idle`) to call `POST /v1/oiu/unload` on the Unix socket instead, persisting caches and dropping weights while keeping the daemon running. See [unload behaviour](#unload-behaviour) below. |
| `reload` | Validates the settings file, model catalog, TLS files and API keys, then sends `SIGHUP` to a running LaunchAgent daemon. API keys, renewed TLS certificates, the model list and live settings apply immediately without dropping active requests; model-level changes finish any running request and exit cleanly so launchd starts a fresh daemon; listener address or port changes require `oiu install`. `settings set`, `remote renew` and `models template` trigger a reload automatically when a daemon is running. |
| `models` | List each checkpoint offline: the ID that `/v1/models` lists, every name a request may use, the path and the served context limit. Models that oiu [skips](#models-that-oiu-skips) follow, with the reason. With `template NAME`, reads `base_model` from the checkpoint's `README.md`, downloads only its published `chat_template.jinja` from Hugging Face (with a 15-second timeout and 1 MiB size limit) into the config directory's `templates/` folder (leaving the checkpoint folder unchanged), and sets `models.NAME.chat_template`. |
| `doctor` | Check model files, writable directories, socket path length, HTTPS/HTTP files, resolved addresses, stale fixed IPs, certificate days left, sibling `oiud` parity (`sibling_daemon`), whether the installed LaunchAgent program matches this `oiu` binary, and whether the LaunchAgent and this shell use the same [Hugging Face cache](#where-oiu-looks-for-models). This does not load weights. Add `--live` to request `/health` and `/v1/models` through the socket. This can wake the service. |
| `remote` | Enable HTTPS (`--local`, `--lan [--bonjour]`, or `--tailscale`), inspect active listeners and certificate metadata (`status`, never printing keys), renew the certificate in place (`renew`), manage per-device named keys (`keys list`, `keys add LABEL`, `keys revoke LABEL`), or turn off all network listeners (`disable`). If reinstalling the LaunchAgent fails, the previous settings file is restored when nothing else edited it meanwhile. |
| `settings` | List settings and their sources. Each checkpoint also gets rows with its effective `model_id`, `context_window`, `temperature`, `draft_model` and `chat_template`. The source names the place the value came from: `LaunchAgent` (a saved flag), the settings file, a `[models."NAME"]` table, `checkpoint limit in config.json`, `generation_config.json`, `checkpoint` (a file in the checkpoint), `folder name`, `repository name` (the name of a cache entry), `default for large dense models` or `default`. For `models_directory`, it can also be an environment variable, such as `HF_HOME`. A checkpoint also gets a row for `prefill_step_size` when its default differs from that of the Mac. `describe` adds explanations. `get KEY` shows one setting. |
| `settings set`, `settings unset` | Edit plain single-line TOML settings atomically. Per-model profile keys are validated in both single-model and directory mode; model discovery runs only when `model`, `models_directory` or a `models.*` key is edited. Symlinked config files and config folders are preserved when the link and its target path are owned by the user or root and not writable by group or others. Setting a key to its current value leaves the file untouched and reports `unchanged`. Use multiple key and value pairs to set the HTTPS port and required files together. Edit legacy JSON, quoted keys and multiline values by hand. |
| `cache list`, `cache clear` | Report bytes by model fingerprint (plus recorded requests and derived tokenizers) or delete stored prompt caches, recorded requests, and derived tokenizers for all models. Clearing requires the daemon lock so it never races an active daemon. |
| `env` | Print shell export lines for `eval "$(oiu env)"`: `OIU_SOCKET`, plus `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` when loopback HTTP is enabled. Without loopback HTTP it prints `OIU_SOCKET` and a comment explaining how HTTP clients can connect. With `--json`, returns the structured values and `endpoint_file` path. |
| `logs` | Print the last 50 entries from the macOS unified log for subsystem `local.oiu` (`log show --last 1h`), or report cleanly when none exist yet. `--follow` streams live entries with `log stream`. |
| `calibrate` | Finds the longest prompt that fits in the GPU's memory on this Mac, and saves 95% of it, prompt and answer together, as `models."NAME".context_window` in the settings file. See [calibrating the context window](#calibrating-the-context-window). |

Use `--json` with help, version, status, load, bench, unload, models, doctor, settings, cache and env commands. Each returns one JSON object. A failed report contains an `error` field and returns a nonzero exit code.

By default, models, doctor, settings, cache and env use the installed LaunchAgent's saved settings when present. Add `--config FILE` (or `--config=FILE`) to inspect or edit a specific file without saved flags. `settings set` and `settings unset` automatically send `SIGHUP` (`oiu reload`) to a running LaunchAgent so live settings apply without stopping a running answer, and tell you when a change needs a restart or `oiu install`. Saved flags continue to override the file until you reinstall without them.

The LaunchAgent runs `oiud serve` with the settings flags given to `install`, in the directory `install` ran in. So the daemon reads the same configuration file and flags. It declares the Unix socket (named `unix`, mode `0600`), one TCP socket per resolved TLS address (named `https`, optionally advertising Bonjour `_oiu._tcp` when `tls.bonjour = true`), and one TCP socket per resolved HTTP address (named `http`) when `http.port` is set. It sets no `KeepAlive`, so launchd does not start the daemon again after an idle exit, sets `ProcessType` to `Interactive`, so macOS does not slow the daemon down, sets `ExitTimeOut` to 120 seconds, so a running answer and disk cache writes are not cut off by launchd's 20-second default, and raises `SoftResourceLimits.NumberOfFiles` to 4096. Operational logs go to the macOS unified log (subsystem `local.oiu`) instead of a growing text file, and crash reports still go to the system crash log. After a change of `socket`, `tls` or `http`, run `install` again (or use `oiu remote`), because launchd holds the sockets.

### Status output

`oiu status` reports states `not installed`, `inactive` (installed but not loaded in launchd), `waiting`, `running`, or `running (foreground)` (detected from `daemon.json` without connecting to the socket). A running daemon also reports `pid`, `memory_mb`, `model_state` (`configured`, `loading`, `loaded`, or `unloading`), `model`, `last_load_error` (when a load failed), `experts_in_memory`, `expert_memory_mb` and `other_model_memory_mb` (with [expert streaming](#expert-streaming-expert_memory): the experts per layer in memory, their size, and the rest of the model without prompt caches), `queued`, `segmentation_fallbacks`, `stopping`, the active `request` (`reading prompt`, `generating`, or `none`, with `request_prompt_tokens` and `request_seconds`), and accumulated `counters` (compact summary in text mode; full structured counts for requests, tokens, cache decisions, disk bytes, drafts, copies, loop stops, model loads/switches, peak memory, and pressure events in `--json`). The daemon flushes `daemon.json` in `cache_directory` at most once per second and never writes prompt or answer text there. With `--watch`, terminal output redraws in place and `--json` prints one JSON object per line with per-tick disk and answer-token deltas.

### Unload behaviour

Without `--weights-only`, `oiu unload` sends `SIGTERM` via `launchctl` and gives the running request up to `--timeout` seconds (default 60) to finish while queued requests receive 503 `server_shutting_down`. If the request is still running after `--timeout` seconds (or immediately with `--timeout 0`), `unload` sends `SIGUSR1` so the daemon stops after its current prefill chunk or token, writes its newest prompt caches to disk within the stop deadline, and exits while launchd keeps the socket open. When no daemon is running, it reports `not loaded` without connecting to the socket. With `--weights-only` (and optional `--if-idle`), it sends `POST /v1/oiu/unload` over the Unix socket while still skipping the socket if neither a LaunchAgent nor a foreground daemon is running.

## Settings

Both `serve` and `install` read `~/.config/oiu/config.toml`. If it is absent, they look for `~/.config/oiu/config.json`. A malformed TOML file reports an error. The daemon reads only one file. Use `--config FILE` (or `--config=FILE`) to select a different TOML or JSON file. Every CLI flag accepts both `--flag value` and `--flag=value`. A missing file leaves the defaults in place. Flags override individual file settings.

Use underscores in keys and quote string values. Paths may start with `~`. Write `record_requests = false` or `record_requests = true` without quotes. Put the [HTTPS settings](../remote-access.md#manual-tls-configuration) in a `[tls]` table after all top-level keys. Keys stay flat in the TOML regardless of whether `oiu settings` displays them under `basic` or `tuning`. See the [local example](../getting-started.md#run).

### Sizes and times

A size or a time is a number with a unit, such as `32GB`, `512MB`, `90s` or `10m`. Upper and lower case mean the same, and a space before the unit is allowed.

| Kind | Units | Without a unit | Notes |
|---|---|---|---|
| Size | `MB`, `GB` | GB | 1 GB is 1,000,000,000 bytes. Decimals are allowed, as in `1.5GB`. |
| Time | `s`, `m`, `h` | seconds | A whole number with one unit. Write `90m`, not `1h30m` or `1.5h`. |

TOML needs quotes around a value with a unit, and not around a plain number. So `disk_cache = "32GB"` and `disk_cache = 32` mean the same. A flag and `oiu settings set disk_cache 32gb` need no quotes, and `settings set` adds them in the file. `oiu settings` always shows a unit.

### When a change applies

The Reload column of the tables says what a change needs:

- **live**: the daemon keeps running, and takes the new value after `oiu reload` or `oiu settings set`.
- **restart**: the daemon finishes the running request and exits, and launchd starts it again.
- **reinstall**: run `oiu install` again.

Some live settings wait for a moment when the daemon reads them:

| Setting | Used from |
|---|---|
| `memory_cache`, `disk_cache` | the end of the running request, also for the model that is already loaded |
| `temperature`, `prefill_step_size`, `snapshot_interval`, `mtp_drafts`, `prompt_kernels`, `keep_warm`, `keep_warm_on_battery`, `unload_after` | the next load of the model |
| `memory_guard` | the next request and the next pressure event. The room that the engine makes before a request follows at the next load of the model |
| `exit_after`, `queue_size` | the next start of the daemon |

The tables below are generated from `SettingDescriptor.all` (`make docs` updates them alongside `completions/` and `man/oiu.1`).

<!-- BEGIN GENERATED SETTINGS -->
### Basic settings

| Key | Flag | Default | Reload | Meaning |
|---|---|---|---|---|
| `model` | `--model` | none | restart | Path to one MLX checkpoint folder, or OWNER/NAME of an entry of the Hugging Face cache in models_directory. |
| `models_directory` | `--models-directory` | the Hugging Face cache, `~/.cache/huggingface/hub` | restart | Folder with MLX checkpoint folders, entries of the Hugging Face cache, or both. oiu serves all of them when model is unset. |
| `model_id` | `--model-id` | none | restart | Alias listed by /v1/models instead of the name of the checkpoint. |
| `context_window` | `--context-window` | 32768, or 65536 on a Mac with 32 GB or more | restart | Maximum prompt and answer tokens combined, capped at the checkpoint's limit. |
| `max_output_tokens` | `--max-output-tokens` | 16384 | live | Default output token limit for requests that send no max_tokens or max_output_tokens. |
| `temperature` | `--temperature` | checkpoint `generation_config.json`, then 0.7 | live | Sampling temperature when a request sends none. |
| `exit_after` | `--exit-after` | `10m` | live | Time without generation before a daemon that launchd started exits. At least 10s, and at least unload_after. Takes a [time](#sizes-and-times). |
| `unload_after` | `--unload-after` | `5m` (at most `exit_after`) | live | Time without generation before the model leaves memory, while the daemon keeps running; 0 turns it off. Takes a [time](#sizes-and-times). |
| `preload` | `--preload` | false | restart | Load the model at startup instead of waiting for the first generation request. |
| `disk_cache` | `--disk-cache` | `5GB` | live | Disk space for saved conversations, shared by all models; 0 turns the disk cache off, for all models or for one. Takes a [size](#sizes-and-times). |
| `memory_guard` | `--memory-guard` | `balanced` | live | How much memory pressure the daemon accepts before refusing prompts or freeing caches. |
| `socket` | `--socket` | `~/run/oiu.sock` | reinstall | Unix socket path. |
| `cache_directory` | `--cache-directory` | `~/Library/Caches/oiu` | restart | Directory for prompt caches, daemon state and recordings. oiu makes it private to your user account, so give it a folder of its own. |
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
| `memory_cache` | `--memory-cache` | `512MB` (`2GB` on 32 GB, `4GB` on 64 GB, `8GB` on 128 GB or more) | live | Memory for older conversations. The most recent one does not count, and stays in memory even with 0. Takes a [size](#sizes-and-times). |
| `snapshot_interval` | `--snapshot-interval` | 16384 | live | Tokens between extra snapshots during long prefills; zero disables them. |
| `drafting` | `--drafting` | all | restart | Ways to draft tokens, comma-separated or TOML array (or none/all): mtp uses the checkpoint's MTP head or draft_model, and copy repeats spans of the conversation. Mistral 5 uses only copy by default, and does not copy with mtp. |
| `mtp_drafts` | `--mtp-drafts` | 1 (the whole block with a DFlash 2 draft model) | live | Maximum tokens drafted per model step, from 1 to 15. An MTP head drafts at most 7, and the head of Mistral 5 drafts 1. Above 1, each step chooses how many. Use 3 for Qwen3.8-27B. |
| `kv_bits` | `--kv-bits` | `auto` | restart | Bit width of the attention KV caches. 8 fits more context, with small measured drift. auto takes 8 on M5 and newer GPUs, except for Mistral 5, and otherwise 16. |
| `prefill_bits` | `--prefill-bits` | 16 | restart | Bit width of the activations while a prompt is read. 8 reads long prompts faster on M5 and newer GPUs (Qwen3.5, Qwen3.8, Qwen4 and Muse Glimmer), with small measured drift. |
| `prompt_kernels` | `--prompt-kernels` | all that beat MLX on this GPU | live | Enabled Qwen4 prompt-step Metal kernels, comma-separated or TOML array (or none/all). By default, all five run on every Apple Silicon GPU (M5 and newer use tensor units; M1 to M4 use simdgroup_matrix). |
| `embedding_storage` | `--embedding-storage` | `auto` | restart | Where lookup tables such as the n-gram table of Qwen4 stay: in the checkpoint file, in memory, or auto. |
| `expert_memory` | `--expert-memory` | `all` | restart | Most memory for the routed experts of Qwen4 or Mistral 5 Nano, auto for as many as fit, or all. The others are read from the SSD when needed, which is slower. With all, some still leave memory when the weights are larger than the GPU working set. Takes a [size](#sizes-and-times). |
| `mtp_expert_streaming` | `--mtp-expert-streaming` | true | restart | Let the experts of the MTP head of Qwen4 or Mistral 5 Nano leave memory together with those of the model. With false, all experts of the head stay in memory. It has no effect while all experts of the model are in memory, or without an MTP head. |
| `wire_memory` | `--wire-memory` | true | restart | Keep MLX weight and cache buffers wired up to the GPU working set between requests. |
| `keep_warm` | `--keep-warm` | `5m` | live | Time to keep the GPU awake after the last request; 0 turns it off. Takes a [time](#sizes-and-times). |
| `keep_warm_on_battery` | `--keep-warm-on-battery` | true | live | Run keep-warm GPU ticks while the Mac is on battery power. |
| `record_requests` | `--record-requests` | false | live | Write full request bodies into requests/ in cache_directory for local replay. |
<!-- END GENERATED SETTINGS -->

A large dense model has a hidden size of at least 5,120 in its `config.json` and no experts, such as Qwen3.8-27B and Muse Glimmer. It reads prompts in steps of 512 tokens, because long prompts of Muse Glimmer with `prefill_bits = 8` are slower in longer steps. `oiu settings get models.NAME.prefill_step_size` shows the step of one model.

## Prompt caches (`memory_cache` and `disk_cache`)

oiu keeps the work of reading a conversation, so that the next turn only reads what is new. Both settings take a [size](#sizes-and-times), globally or inside `[models."NAME"]`.

**`memory_cache`** is the memory for older conversations.

- The most recent conversation does not count, and stays in memory even with `0`.
- Older conversations that no longer fit move to the disk cache. When the disk cache is off, they are dropped, and the model reads them again. When a reload makes `memory_cache` smaller and turns the disk cache on, but the disk cache cannot open, `memory_cache` keeps its old size. The log then says whether the next reload tries again, or the model must load again first.
- Half of the size is also the limit for the extra snapshots of a long prompt (`snapshot_interval`). A conversation can continue from a snapshot when its later text changes.
- `oiu doctor` and the log warn when the size is larger than the memory of the Mac.

**`disk_cache`** is the disk space for saved conversations, which also survive an exit of the daemon and a restart of the Mac.

- All models share it. When it is full, the conversations that were used the longest ago go first. Inside `[models."NAME"]`, `0` turns it off for that model only.
- The files are in `prompts` in `cache_directory`. Any drive works. A slow drive makes it slower to continue an old conversation.
- `0` stops reading and writing, and leaves the saved files where they are. `oiu cache clear` removes them.

## Idle times (`exit_after` and `unload_after`)

Both clocks count the time without generation. An open connection, `/health` and `/v1/models` do not keep anything running. Both settings take a [time](#sizes-and-times).

| Setting | What ends | After that |
|---|---|---|
| `unload_after` | The model leaves memory, and the daemon keeps running. `0` turns this off. | The next request loads the model again. |
| `exit_after` | The whole daemon, and the model with it. Only a daemon that launchd started exits. One that you start with `oiu serve` runs until you stop it. | The next request lets launchd start the daemon, which then loads the model. |

`exit_after` is at least 10 seconds, because launchd does not start a program again sooner than that. It is also at least `unload_after`. When you do not set `unload_after`, a shorter `exit_after` lowers it.

## 8-bit KV cache (`kv_bits`)

The KV cache holds the keys and values of the attention for every token of the conversation. `kv_bits` sets how many bits each number takes, globally or inside `[models."NAME"]`:

| Value | Bits |
|---|---|
| `"auto"` (default) | 8 on a Mac with an M5 or newer (a GPU with tensor units), except for Mistral 5. Otherwise 16 |
| `8` | 8 on every Mac. In a build with only the required patches, Qwen4 and Mistral 5 get 16, with a log line |
| `16` | 16 |

`oiu settings get models.NAME.kv_bits` shows the number that a model gets.

With 8 bits, oiu stores plain attention caches (`KVCacheSimple`) as 8-bit affine `QuantizedKVCache` with `group_size = 64` from token 0. Sliding-window caches (`RotatingKVCache`), recurrent layers (`MambaCache`), and MTP drafter caches stay 16-bit. On Qwen4 and Mistral 5, the attention keys and values take 8 bits, and the indexer keys next to them stay 16-bit, because they decide what the attention reads. A build with only the required patches keeps both at 16 bits. When a model has no fast kernel that reads an 8-bit cache while it writes, the log says so at the load of the model. A change of the bits separates disk cache fingerprints automatically and marks existing calibrations as stale.

**Qwen4.** The cache takes about 40% less memory per token, so the context window grows by about 70% after a new calibration. On M5 and newer, long prompts are also read 5 to 13% faster. The speed on M1 to M4 is not measured.

**Mistral 5.** The default is 16 bits, because the speed and the answers with 8 bits are not measured. The cache takes 37% less memory per token.

**Other models.** The attention cache of Qwen3.5, Qwen3.8 and Muse Glimmer takes 47% less memory. On a Mac with 8 GB, the context window of Qwen3.5-4B becomes about 2.4 times as large. On M5 and newer, Qwen3.5-9B keeps its speed, and Qwen3.8-27B reads prompts about 4% slower. Muse Glimmer writes about as fast after a short prompt, but about a third slower after 32,000 tokens and about 70% slower after 262,000, measured together with INT8 prefill. Set 16 bits for Muse Glimmer when the speed of long conversations matters more than the room:

```toml
[models."Muse-Glimmer-1.5-30B-oQ4e"]
kv_bits = 16
```

M1 to M4 read prompts over an 8-bit cache without MLX's fused attention, and that is not compared with 16 bits. So set 8 bits there only when you need the room.

**The answers change a little.** With the same text before it, the probability of a token moves by about 0.01 or less on average, and by 0.12 at most. Another token comes first at up to 4 of about 125 places. In uio's evaluation tasks, Qwen3.8-27B passes as many tasks with 8 as with 16 bits, and Qwen3.5-9B one of ten fewer. That is one attempt per task, so a difference of one says little.

## INT8 prefill (`prefill_bits = 8`)

Setting `prefill_bits = 8` (globally, inside `[models."NAME"]`, with `--prefill-bits 8`, or with `oiu settings set models.NAME.prefill_bits 8`) reads long prompts with 8-bit activations. It is off by default, and a daemon restart applies it. The products then run on the integer path of the GPU's tensor units. Which products do so depends on the model family:

- **Qwen3.5, Qwen3.8, Qwen4 and Muse Glimmer: the large dense products**, with MLX's own INT8 path ([patch](../../patches/mlx/int8-dense-products.md)). It takes prompt steps of at least 32 tokens, and 4-bit, 6-bit or 8-bit weights of at least 4,194,304 values in groups of 64 or more. Each group of the activations gets its own scale. Smaller products stay 16-bit, because rounding costs them more than it gains.
- **Qwen4: also the routed experts**, with a kernel based on oMLX (`qwen4/int8-prefill-experts`). It takes prompt steps of at least 128 tokens, and rounds each token row with one scale (`max|x| / 127`). The router and the shared expert stay 16-bit.

Prompts take about 19 to 22% less time on Qwen3.5 and Qwen3.8, and 20 to 25% less on Muse Glimmer. Long prompts take 10 to 13% less on Qwen4.

Decoding and MTP verify steps stay 16-bit.

It works only where all of these hold, and the daemon log says why when it does not (`INT8 prefill: on (...)` when it does):

- The model family has a measured path (`ModelFamily.int8PrefillPaths`): Qwen3.5, Qwen3.8, Qwen4 and Muse Glimmer.
- The GPU has tensor units (M5 and newer).
- The build has the speed patches (not `PATCH_SET=required`). On Qwen4, the `experts` prompt kernel is also on.

A cache built with 8-bit activations holds other numbers than one built without, so the setting separates disk cache fingerprints. The turn cache in memory starts empty after the restart.

**The answers change a little.** The rounding moves the numbers of the model by less than the limit of the [correctness checks](../technical/correctness.md) on Qwen4, Muse Glimmer, Qwen3.8-27B and Qwen3.5-4B. No token with a clear lead changes. Qwen3.5-9B misses one of the limits, for tokens with a probability below 0.1%.

## Expert streaming (`expert_memory`)

A mixture-of-experts model splits part of each layer into many small networks, called experts, and uses only a few of them per token. oiu can keep some of them in memory, and read the others from the checkpoint file on the SSD when a step needs them. A daemon restart applies a change of the setting.

| Value | Experts in memory |
|---|---|
| `"all"` (default) | All of them, when the weights fit in the GPU working set. Otherwise oiu does the same as with `"auto"`, and the log says so. |
| `"auto"` | As many as fit. Some leave memory when a request or another program needs the room. |
| A [size](#sizes-and-times) above 0, such as `"20GB"` | At most that much, and also less when the room is needed. |

Use it for a longer context, or to leave memory for other programs. While some experts are on the SSD, MLX keeps at most 1 GB of freed buffers for reuse. The number of experts in memory does not change the answers: a missing expert is always read, and never skipped.

- **All experts in memory cost no speed.** With `"auto"`, the model is as fast as with `"all"` for as long as they fit.
- **Shrinking.** Before a request, oiu first moves an unused image encoder and other conversations out of memory. When the request still does not fit, experts leave. The same happens after a memory pressure warning that `memory_guard` reacts to, and when an answer gets longer than the room that oiu made for it. This also works while an answer is being written: the answer pauses for the change and then continues with the same tokens. A change frees at least an eighth of the experts and takes about a second. oiu never goes below a quarter of the experts by itself, or below your size when that is lower.
- **Growing.** Experts come back after 60 seconds without a request, when there is room for 65,536 tokens of prompts next to them. Prompts in memory count towards that room, but half of it always stays free. Experts that left for longer prompt steps come back sooner, as described below. After a memory pressure warning, that takes at least 10 minutes. When there is no room yet, oiu tries again after the same time. Growing can take several seconds. When all experts come back, a request in the meantime stops it, and finds the number of experts from before. Otherwise growing takes one or two seconds, and the request waits for it.
- **Fewer experts make the model slower.** With half of the experts of Qwen4 in memory, answers are written about a third slower, and long prompts take 1.3 to 1.4 times as long. Most of that is waiting, and not reading, so even fewer experts cost only a little more. Free memory helps, because macOS keeps recently read experts there. Without it, a quarter of the experts makes answers less than half as fast, and long prompts take 1.6 times as long. On Mistral 5 Nano, keep the default: it has the shortest second turn. A smaller size costs little speed there, and leaves more memory for other programs.
- **Prompt steps grow with the free memory.** A longer step reads the experts fewer times. So oiu reads a prompt in steps of up to 8,192 tokens as long as the memory allows it, and never moves another conversation out of memory for it. Experts do leave memory for longer steps when a prompt has more than 6,144 new tokens, unless your recent answers were long. That makes such a prompt about 30% faster, and its answer 5 to 12% slower. The experts come back right after that answer. A step of 8,192 tokens needs about 4 GB more than one of 2,048 while the prompt is read. Set `prefill_step_size` to choose a fixed step, also when it is the default value; the next load of the model applies it. A request stops only between two steps, so cancelling a long prompt can take several seconds longer. The length of a step changes the rounding, so an answer at temperature 0 can differ when less memory is free.
- **It covers only the experts.** The rest of the model, the MTP head, the prompt caches and the peak of a step need memory too. All experts of `Qwen4-35B-A3B-oQ4e-mtp` are 18.1 GB, or 18.6 GB with those of its MTP head. Those of `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` (Mistral 5 Nano) are 47.9 GB, or 49.6 GB with the head. The rest of Mistral 5 Nano takes about 5 GB. Its MTP head takes up to 1.8 GB more with `drafting = "all"`, and 1.7 GB of that are experts. With the head, this model does not copy from the conversation. What the head gains is not measured, so Mistral 5 uses only copies by default.
- **Every layer keeps the same number of experts,** and the one that was used the longest ago leaves first. A token must find all of its experts in memory, so there is a lower limit: 8 per layer for Qwen4, or 0.6 GB, and 10 per layer for Mistral 5 Nano, or 0.9 GB.
- **The MTP head follows the model.** The head has one layer with experts of its own. [`mtp_expert_streaming`](#experts-of-the-mtp-head-mtp_expert_streaming) decides whether they can leave memory too.
- **Keep the checkpoint on a fast SSD.** Do not change or move its files to another disk while the model is loaded.

It works for Qwen4 and Mistral 5 Nano. For other models, and in a build with `PATCH_SET=required`, the daemon log says that all experts are in memory. When it works, the log says for example `64 of 256 experts per layer in memory, 4.5 GB, after the load`, and again after each change. `oiu status` shows the [memory of the experts](#status-output). The [log line](#log) of a request has `expert_reads` and `expert_read_gb` when some experts were on the SSD. Run `oiu calibrate` again after a change of the setting: it measures with as few experts as oiu shrinks to, so it finds a much larger context window.

### Experts of the MTP head (`mtp_expert_streaming`)

This setting decides where the experts of the MTP head of Qwen4 and Mistral 5 Nano stay while experts of the model are on the SSD. A daemon restart applies a change.

| Value | Experts of the head |
| --- | --- |
| `true` (default) | The head keeps as many experts in memory as each layer of the model, and they shrink and grow together. A size in `expert_memory` includes them. |
| `false` | All of them stay in memory: 0.45 GB for Qwen4 and 1.7 GB for Mistral 5 Nano. A size in `expert_memory` does not include them. |

- **The answers are the same with both values.** Only the speed and the memory differ.
- **What it gains is not measured.** With `true`, each layer of the model can keep a few more experts. But a draft can wait for the SSD, and the head also reads every prompt. It usually does that in steps of 512 tokens, also when the model takes longer steps, so a long prompt can read the experts of the head many times. Try `false` when long prompts are slow with the head.
- **It has no effect** while all experts of the model are in memory, without an MTP head, or with a `draft_model` that has no such experts. The daemon log says so at the load of the model when you set it.
- **Calibrate again after a change,** because it changes how much memory is left for the context. `oiu status` and the log line count the experts of the head when they stream.

## Memory guard

`memory_guard` sets the memory that stays free for macOS and other programs, and what the daemon does on the system's memory pressure events. When a request gets its turn, the daemon counts the free memory: free, inactive, purgeable and speculative pages, plus the tier's share of other programs' active memory (excluding the daemon's own unwired footprint so its weights and prompt caches are not counted as compressible), plus MLX's buffer cache, minus the tier's reserve. macOS compresses memory two to three times, so half of other programs' active memory can go to the compressor without swapping. When the new tokens of a prompt do not fit, the image encoder first leaves memory, unless the request has a new image. Then the daemon moves older conversations out, and then the last one, but never the conversation that the request continues. At last it frees memory of the experts with [expert streaming](#expert-streaming-expert_memory). A prompt that still does not fit gets 503 `insufficient_memory`. A prompt that cannot fit even with every cached prompt out of memory and the fewest experts gets it before it takes a place in the queue.

| Value | Reserve | Active memory that may be compressed | Warning | Critical, under launchd | Critical, started by hand |
|---|---|---|---|---|---|
| `safe` | 15% of RAM, 2 to 12 GB | none | free cold caches | stop and exit | free cold caches |
| `balanced` | 10% of RAM, 1.5 to 6 GB | a quarter | free cold caches | stop and exit | free cold caches |
| `aggressive` | 5% of RAM, 1 to 3 GB | half | ignore | free cold caches | free cold caches |
| `off` | none, no admission check | | ignore | ignore | ignore |

Use `aggressive` on a Mac that mostly runs the model, such as a 32 GB Mac with a large model. "Free cold caches" moves every prompt cache except the most recent one to the disk cache, and frees memory of the experts with [expert streaming](#expert-streaming-expert_memory). "Stop and exit" stops the running request after its current prefill chunk or token with a `memory_pressure` error event, writes the newest prompt caches within a 5-second deadline, and exits, so launchd starts a fresh daemon on the next request.

The guard counts system memory. A large model can also run out of GPU memory first: macOS limits the memory the GPU may use (its working set, set by `iogpu.wired_limit_mb`), and above it the prompt fails part way through. The daemon then answers 503 `insufficient_memory`, moves every prompt cache out of memory, and goes on serving. To refuse such prompts before they start, set the context window below the limit with `oiu calibrate`.

## Calibrating the context window

`oiu calibrate` measures how many tokens fit on this Mac, and saves a context window below that.

1. It asks launchd without connecting to the socket, refuses to start while a LaunchAgent daemon or another oiu, oMLX or mlx-lm runs, and holds the cache directory's lock while it runs so a daemon that launchd starts meanwhile exits at once. It only probes the socket when no LaunchAgent is installed, so an asleep LaunchAgent is never woken.
2. It loads the model with the disk cache and the in-memory cache off, and reads two short prompts of random tokens. From their memory use, it works out how many tokens fit. Between tries it frees all memory of the last try. It stops when swap grows by more than 2 GB.
3. It takes 95% of that number, prompt and 512-token answer together, rounded down to a multiple of 1,024. It then tries a prompt of that length. When that fails, it tries 10% less, and after that it searches below. It only saves a window that passed. `/v1/models` reports the saved window as `max_model_len`, and clients such as uio keep their own margin below it, so the daemon keeps only a small one. The setting goes into the model's `[models."NAME"]` table, so other settings and comments stay as they are. `--dry-run` measures without saving.
4. With `--thorough`, it searches with full prompts instead: it doubles the length from 32,768 tokens until a prompt fails, and then halves the gap until 4,096 tokens are left. This takes about eight times as long, and gave a 4% larger window on Qwen4.
5. It records the GPU working set it measured with in `calibration.json` in the cache directory. The daemon also uses the measured limit, the longest prompt that fit plus its answer, as a budget for the prompt caches in memory: before a request, the least recently used caches leave memory until their tokens and the request's new tokens and the room for its answer fit, except the cache the request continues. The room for the answer is the longest of the last 8 answers, at least 4,096 tokens and at most `max_tokens`. When an answer outgrows its room, more caches leave memory while it is written. Without a calibration, only `memory_cache` limits them. When the working set differs at a later start, for example after a change of `iogpu.wired_limit_mb`, the daemon logs that the context window should be calibrated again.

It takes 3 to 7 minutes for a large model, and up to 25 minutes when the first estimate does not fit. It fills the GPU's memory on purpose. A `--context-window` flag saved in the LaunchAgent wins over the file, and the command says so. Run `oiu install` again without the flag in that case.

## Directory settings

The daemon scans the visible entries of `models_directory` at startup, and again when something in it changed ([new downloads](#new-downloads)). The folder may hold plain checkpoint folders, entries of the Hugging Face cache, or both. oiu only reads it. A command-line model selection replaces the file selection.

### Where oiu looks for models

Without `model` and `models_directory`, oiu serves the models in the Hugging Face cache. That is the folder where `hf download` and mlx-lm put their models. oiu finds it in the same way as they do, and uses the first line that applies:

1. `$HF_HUB_CACHE`
2. `$HUGGINGFACE_HUB_CACHE`, its old name
3. `$HF_HOME/hub`
4. `$XDG_CACHE_HOME/huggingface/hub`
5. `~/.cache/huggingface/hub`

An empty variable counts as not set. A value can hold `~` and other variables, such as `$HOME/models`. `oiu settings get models_directory` shows the folder and the variable that it comes from.

launchd does not pass on the variables of the shell. So `oiu install` saves these four in the LaunchAgent when they are set. Commands such as `oiu models` and `oiu settings` then look in the folder of the LaunchAgent too, unless `--config` names a settings file. Run `oiu install` again after you move the cache. `oiu doctor` warns when the shell uses another folder than the LaunchAgent, also with `--config` when the LaunchAgent uses the same settings file. `oiu remote` keeps the saved variables.

`serve` and `install` stop with an error when they find no model to serve. The error names the folder, the command that downloads a model, and the reason for each model that oiu [skips](#models-that-oiu-skips).

### Which version of a cache entry

A cache entry, such as `models--mlx-community--Qwen3.5-4B-OptiQ-4bit`, can hold several versions (snapshots). oiu uses the one that `refs/main` names when it is complete. Otherwise it uses the complete one that changed last. So an update that is still downloading does not hide the version that works, and a download with `--revision` works too. oiu ignores an entry without any snapshot.

A new version can have all its weights before its small files, because the Hugging Face tools link unchanged files at once. So a version that lacks a small file of the previous version, such as the chat template, `tokenizer_config.json` or `generation_config.json`, has to wait:

- A running daemon keeps the version that it uses until the file arrives. The log names the file.
- A newly started daemon, `oiu reload` and the offline commands take the new version, unless the `blobs` folder of the entry holds an unfinished file (`.incomplete`). `oiu doctor` shows a version that waits. `oiu settings set` also reloads the daemon, so do not change a setting during a download.

A publisher can also remove such a file on purpose. Nothing in the cache tells the difference, so run `oiu reload` after the download to use that version. Otherwise the daemon uses it after its next start. An unfinished file of a download that you stopped also keeps the version waiting. Finish that download, or remove its unfinished files with `hf cache prune`.

### New downloads

On each request, the daemon checks whether something in the folder changed. It compares the names and dates of the folders, the commit in `refs/main`, and for a plain folder also the date and size of `config.json` and of the files that can hold the template. It reads no model files when they are the same. So a new model appears without a restart as soon as its download is complete. Datasets and spaces in the cache do not count.

A new version of a model replaces the old one in the same way, also when `model` selects it by its full name. Requests that came before finish on the old version. The next request loads the new one. A small file, such as `optiq/mtp.safetensors`, can arrive after the model is complete. When the model is loaded by then, it uses that file after the next load.

When the last model is gone, `/v1/models` gives an empty list, and a request gets HTTP 404 (`model_not_found`). The log and `oiu doctor` give the reason. When the new list has an error, such as an alias that is also the name of a new folder, the daemon logs the error once and keeps the old list until the folder changes again.

A name can move to another model, for example when a second owner has the same short name. The daemon does not load a model again because only its name changed. Its settings then change at the next load.

### Models that oiu skips

A shared cache also holds models for other programs. `oiu models` and `oiu doctor` show the models that oiu skips, each with its reason. `/v1/models` does not list them.

| Reason | Meaning |
|---|---|
| `incomplete download` | A weight file is missing, or the Hugging Face tools are still downloading. `model.safetensors.index.json` names the weight files. Without that file, a name such as `model-00001-of-00004.safetensors` gives the number of files. Some converted models have an index that names files of the original model. oiu then accepts the `model*.safetensors` files when they are complete by themselves and no download is busy. |
| `unsupported model type TYPE` | This build cannot load the `model_type` in `config.json` as a chat or embedding model. Image generators and most draft models get this reason too. |
| `no supported tokenizer` | The model has neither `tokenizer.json` nor `tiktoken.model`. Some draft models have none, because they use the tokenizer of the large model. |
| `no safetensors weights` | The model has no `.safetensors` file, for example because it is a GGUF or PyTorch model. |
| `no config.json`, `unreadable config.json`, `no model_type in config.json` | oiu cannot tell what the model is. A plain folder without `config.json` counts as no model, so oiu does not report it. |

A download that stopped early can lack any file, also `config.json` or the tokenizer. So when a model from the cache has a reason in one of the last three rows, run `hf download` for it again. It only downloads what is missing.

### Names

A model from the cache has a short name, such as `Qwen3.5-4B-OptiQ-4bit`, and a full name with its owner, such as `mlx-community/Qwen3.5-4B-OptiQ-4bit`. A plain folder has no owner, so its folder name is both.

| Case | Name in `/v1/models` | Also accepted |
|---|---|---|
| One model has the short name | the short name | the full name, and both in lower case |
| Two owners have the short name | the full name of each | the full names in lower case. The short name gives an error that lists both |
| A plain folder and a cache entry have the same name | the short name for the folder, the full name for the cache entry | the same names in lower case |
| `model_id` is set | the alias | the names above |

An alias wins over the short name of a cache entry. The daemon refuses to start when an alias equals another alias or the name of a plain folder, because one name would then select two checkpoints.

`model` and `draft_model` accept a path or the full name of a cache entry, which oiu looks up in `models_directory`. A value that starts with `/`, `~` or `.` is always a path. When `model` is a full name, `models_directory` may be set next to it. oiu accepts the full name in any case, and uses it as the folder in the cache spells it.

### Settings per model

A `[models."NAME"]` table accepts the short or the full name. Put quotes around the name. When the file has a table for both, the values under the full name win. A table does not apply when no model has its name, when oiu skips that model, or when the short name fits two owners. When `model` selects one model, a table with its short name always applies, because oiu then does not look at the other models. When a table does not apply, the daemon logs a warning and starts without it, because other programs can change the cache. `oiu doctor` shows the same warning. There is no warning for a table that only has `enabled = false` when the model is skipped or off already. The daemon also warns for a `draft_model` with a full name that it cannot find. `oiu settings set` refuses a name that fits no model, because that is most likely a typing mistake.

Each `[models."NAME"]` table accepts `enabled` (default true), `model_id`, `chat_template`, `draft_model`, `context_window`, `max_output_tokens`, `temperature`, `prefill_step_size`, `snapshot_interval`, `memory_cache`, `disk_cache`, `drafting`, `mtp_drafts`, `kv_bits`, `prefill_bits`, `prompt_kernels`, `embedding_storage`, `expert_memory`, `mtp_expert_streaming`, `wire_memory`, `keep_warm`, `keep_warm_on_battery`, `preload` and `unload_after`. `chat_template` points to a Jinja file, which wins over [the templates in the checkpoint](../getting-started.md#checkpoints-without-tokenizerjson-or-a-jinja-chat-template). `draft_model` names a separate MTP drafter (such as `Qwen3.8-27B-MTP-4bit`) by its path or its full name; when it is unset, oiu uses the checkpoint's own MTP head from top-level weight files or `optiq/mtp.safetensors`. `oiu settings get models.NAME.draft_model` reports which drafter is in use and where it came from. A profile only holds the settings that differ. The others come from the global values. A single `model` also uses the table with its name, so a checkpoint keeps its settings when it moves into a directory. The equivalent CLI key is `models.NAME.KEY`. See [the directory example](../getting-started.md#serve-several-models).

Each value goes through these layers. A later layer wins.

| Setting | Layers |
|---|---|
| `context_window` | the default (32768, or 65536 with 32 GB or more), the global TOML value, the profile, an explicit flag. Then the checkpoint's declared limit caps the result. |
| `temperature` | 0.7, the checkpoint's `generation_config.json`, the global TOML value, the profile, an explicit flag, the request. |
| other numbers | the default, the global TOML value, the profile, an explicit flag. |

## Signals and exit codes

| Event | Result |
|---|---|
| `SIGINT` or `SIGTERM` | First signal stops accepting new connections, finishes the running request, writes the newest prompt caches to disk within a 15-second deadline, and exits with status 0. A daemon started by hand removes its own socket file if it still owns the path. Under launchd, the socket stays with launchd. A second signal exits at once with status 130 (`SIGINT`) or 143 (`SIGTERM`). |
| `SIGUSR1` | Stops accepting new connections, stops the running request after its current prefill chunk or token, writes the newest prompt caches to disk within a 15-second deadline, and exits with status 0. `oiu unload` sends this when `--timeout` expires (or at once with `--timeout 0`). |
| `SIGHUP` | Reloads settings, API keys, TLS certificates and the model list without dropping active requests. Invalid settings are rejected with one log line and the previous settings stay active. Model-level changes drain any active request and exit cleanly for launchd restart. `oiu reload` sends this signal. |
| No generation for the time in `exit_after`, under launchd | Stops accepting connections, answers the connections it has accepted, writes the newest prompt caches to disk within a 15-second deadline, and exits with status 0. |
| A memory pressure event | Depends on [`memory_guard`](#memory-guard). The daemon moves every prompt cache except the most recent one out of memory, to the disk cache when that is on. With [expert streaming](#expert-streaming-expert_memory), it then also frees memory of the experts. A running request does this itself, between two tokens or two parts of its prompt, and then continues. |
| An exit for critical memory pressure, under launchd | Stops accepting connections, stops the running request after its current prefill chunk or token with a `memory_pressure` error event, answers waiting requests with 503 `memory_pressure`, writes the newest prompt caches to disk within a 5-second deadline, and exits with status 0. |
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
| `expert_reads` | Only with `expert_memory`: the experts that were read from the SSD, and all experts that the steps used, counted once per layer and step. The MTP head counts too when [its experts stream](#experts-of-the-mtp-head-mtp_expert_streaming). |
| `expert_read_gb` | Only with `expert_memory`: the GB of experts that were read. |
| `cache` | `miss` when nothing was reused. `hit` when the request continues a cache entry. `branch` when the request reuses the start of an entry that another conversation, or an earlier form of this one, still needs, so the request works on a copy. `disk` when the request continues an entry read from the disk cache. |

When the client leaves during generation, the counts and times cover the work up to that point.

The disk cache logs `wrote N prompt caches to disk in S s` after it writes entries that no longer fit in memory, and `wrote the prompt caches to disk in S s` before an idle exit or a model switch. A failed write or read logs `could not write a prompt cache to disk` or `could not read a prompt cache from disk`, with the reason. When an entry loads but the MTP head's part of it does not, the daemon logs `could not read the MTP head's cache from disk` and continues that conversation without drafts. Such a failure only costs speed. When the model has cache layers the disk cache cannot store, the daemon logs `the disk cache cannot store the cache layers of this model, so it is off` at start.

Under memory pressure, the daemon logs `memory pressure warning, moving cold prompt caches out of memory` and then `moved N prompt caches out of memory in S s`, which ends with `during a request` when a request was running. Under critical pressure with launchd, it logs `critical memory pressure, stopping the running request and exiting` and `wrote the latest prompt cache to disk in S s`. To make room for a request or a long answer, it logs `moved N cached prompts out of memory to stay within the calibrated N tokens` or `moved N cached prompts out of memory to leave G GB for the request`.

Other lines report a refused request (`request refused: STATUS CODE: MESSAGE`), a failed request, a client that left while waiting, tool calls the model wrote but that did not parse, and calls to a tool that the request did not declare (`the model called a tool that the request did not declare; passing the call on`). The name of that tool is not logged.

Under launchd, the daemon also logs when it takes over the sockets (`took over the sockets from launchd as MODEL, context window N`), when it exits (`no generation for TIME, exiting`), and when it drops a connection that the client closed while it waited in the socket's queue.
