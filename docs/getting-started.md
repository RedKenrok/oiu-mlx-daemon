# Getting started

This guide builds oiu, runs a model, and connects uio to it on the same Mac.

## Requirements

- A Mac with Apple silicon only and macOS 26 (Tahoe) or later.
- Xcode 27, to build from source. Its `xcodebuild` compiles MLX's Metal shaders (the programs that run on the GPU). `swift build` does not compile them.
- A model in MLX format that mlx-swift-lm supports. See the [supported model families](README.md#supported-model-families). The examples in this guide use `mlx-community/Qwen3.5-4B-OptiQ-4bit`.
- `hf`, the command-line tool of Hugging Face, to download models. Install it with `brew install hf`. You do not need it for models that are on your Mac already.

## Install or build

Install with Homebrew on macOS 26 (Tahoe) or later (Apple silicon only):

```sh
brew tap RedKenrok/tap
brew trust --formula RedKenrok/tap/oiu
brew install RedKenrok/tap/oiu
```

Homebrew only loads formulae from a third-party tap (an extra repository of install recipes) after you trust them. `brew trust --formula` trusts only `oiu`, not the whole tap.

Homebrew can also install release candidates (test versions that come before a release). They have their own formula, `oiu-rc`, so `oiu` never installs one. Both formulae install the same program, so remove `oiu` first:

```sh
brew uninstall oiu
brew tap RedKenrok/tap
brew trust --formula RedKenrok/tap/oiu-rc
brew install RedKenrok/tap/oiu-rc
```

`brew upgrade oiu-rc` installs the next candidate, or the final release when that is newer. If you use the LaunchAgent from `oiu install`, run `oiu install` again after you change formula. To go back, run `brew uninstall oiu-rc` and install `oiu` again.

If you download a release archive from GitHub by hand instead of using Homebrew, verify it with `shasum -a 256 -c --ignore-missing SHA256SUMS`, extract the archive into one folder so `oiu` stays next to its `*.bundle` folders, and run it from there. Release binaries are not signed with an Apple Developer ID. If macOS says it cannot check `oiu` for malicious software after a browser download, remove the quarantine mark and run it again:

```sh
xattr -d com.apple.quarantine /path/to/oiu
```

To build from source instead:

```sh
make build
```

The program is `.build/xcode/Build/Products/Release/oiu`. It loads the Metal shaders from the folder it is in. So if you move the program, copy the whole `Release` folder.

## Run

```sh
hf download mlx-community/Qwen3.5-4B-OptiQ-4bit
oiu serve
```

`hf download` puts the model in the Hugging Face cache, normally `~/.cache/huggingface/hub`. oiu serves every supported model in that cache, also those that you downloaded for another program. [Where oiu looks for models](reference/configuration.md#where-oiu-looks-for-models) says how to move the cache. If you have your models elsewhere, [use a folder of your own](#use-a-folder-of-your-own).

A model in the cache has a short name, here `Qwen3.5-4B-OptiQ-4bit`, and a full name with its owner, here `mlx-community/Qwen3.5-4B-OptiQ-4bit`. Requests may use either name. `oiu models` lists the models, and says why it skips the others.

To serve only one model, name it with `oiu serve --model mlx-community/Qwen3.5-4B-OptiQ-4bit`. Add `--model-id NAME` to list a shorter alias.

The daemon (a program that runs in the background without a window) listens on the Unix socket `~/run/oiu.sock`. The first request loads the model, and the daemon then prints `model loaded in N s`. With `preload = true`, it loads the model at the start instead. It creates the directory with mode `0700` and the socket with mode `0600`, so only your user can connect. Ctrl-C stops the daemon and removes the socket file.

Save settings you use every time in `~/.config/oiu/config.toml`. Create the directory with `mkdir -p ~/.config/oiu` if needed. Flags override the file. [Configuration](reference/configuration.md) lists every setting.

```toml
context_window = 32_768
record_requests = false
```

With the file in place, run `oiu serve` or `oiu install`. Existing `config.json` files still work until you create `config.toml`. The two files do not merge. If you installed with an explicit `--config` path or model flags, run `oiu install` again without those flags to use the default file.

Check that the daemon answers:

```sh
curl --unix-socket ~/run/oiu.sock http://localhost/health
curl --unix-socket ~/run/oiu.sock http://localhost/v1/models
```

The daemon writes one line per request to standard error, with sizes and times. It never logs prompt or answer text.

## Serve several models

Without the setting `model`, oiu serves all models in the cache. Give a model its own settings in a table with its name in `~/.config/oiu/config.toml`. The [example TOML](examples/models.toml) has tables for three models. Leave out the tables for models that you do not have.

```toml
context_window = 32_768

[models."Qwen3.5-0.8B-OptiQ-4bit"]
model_id = "small"

[models."Qwen3.5-4B-OptiQ-4bit"]
model_id = "coder"
context_window = 24_576
temperature = 0.2

[models."Qwen3.5-9B-OptiQ-4bit"]
enabled = false
```

Each model appears under its short name. When two owners have a model with the same short name, both appear under their full names ([names](reference/configuration.md#names)). A `model_id` in its table sets an alias, which `/v1/models` lists instead. Requests may use the alias or the name, also in lower case. A table only holds the settings that differ from the global ones. Without a `temperature`, each checkpoint uses its own `generation_config.json`. A context window above the checkpoint's declared limit is lowered to that limit. Use the exact short or full name in the table header, and put quotes around it. Turn off any model that would be too large for this Mac with `enabled = false`. The daemon lists available models without loading their weights. A chat request chooses a model by ID. Changing models saves the previous prompt caches when disk caching is enabled, releases the old weights and loads the requested model. Switching takes time. All models share one queue.

```sh
oiu models --config ~/.config/oiu/config.toml
oiu doctor --config ~/.config/oiu/config.toml
oiu settings set 'models.Qwen3.5-4B-OptiQ-4bit.context_window' 32768 --config ~/.config/oiu/config.toml
oiu settings get 'models.Qwen3.5-4B-OptiQ-4bit.temperature' --config ~/.config/oiu/config.toml
```

`oiu settings` shows the value each checkpoint really gets and where it came from, for example `temperature = 0.7 (generation_config.json)` or `draft_model = .../optiq/mtp.safetensors (checkpoint (optiq/mtp.safetensors))`. Runtime features such as `drafting`, `mtp_drafts`, `embedding_storage`, `wire_memory`, `keep_warm` and `disk_cache` can also be configured both globally and per model in `[models."NAME"]` or with `oiu settings set`. To pair a model with a separate MTP drafter instead of its own head, download the drafter and set `models."NAME".draft_model` to its full name:

```sh
hf download mlx-community/Qwen3.8-27B-MTP-4bit
oiu settings set 'models.Qwen3.8-27B-OptiQ-4bit.draft_model' mlx-community/Qwen3.8-27B-MTP-4bit
oiu settings get 'models.Qwen3.8-27B-OptiQ-4bit.draft_model'
```

The Muse Glimmer 1.5 checkpoints have no head of their own. Meta publishes a separate draft model for them, `Muse-Glimmer-1.5-30B-assistant` (a 5.5 GB download, about 3 GB in memory). It proposes up to 15 tokens at once, and the large model checks them in one step. That makes prose 1.4 to 2.4 times as fast, and file edits about 6 times. Download it and set its name:

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-assistant
oiu settings set 'models.Muse-Glimmer-1.5-30B-oQ4e.draft_model' meta-models/Muse-Glimmer-1.5-30B-assistant
```

`oiu models` shows a draft model as skipped. That is normal, because a draft model cannot answer by itself.

### Use a folder of your own

Models do not have to be in the Hugging Face cache. Put each MLX checkpoint in its own folder under one parent, and name that parent:

```sh
oiu settings set models_directory ~/Models
```

For one run, use `oiu serve --models-directory ~/Models` instead. oiu then looks only in that folder, and no longer in the cache. A model in a plain folder has no owner, so its folder name is its only name. The folder may also hold entries in the layout of the cache. `hf download --cache-dir ~/Models OWNER/NAME` adds one.

`model` and `draft_model` accept the path of a checkpoint folder too, such as `~/Models/Qwen3.5-4B-OptiQ-4bit`.

### Serve an embedding model alongside chat

Download an MLX embedding checkpoint, such as a BERT-style or Qwen3-Embedding model that `MLXEmbedders` supports. `/v1/models` advertises it with `"embeddings": true` under `capabilities`, and `POST /v1/embeddings` serves vectors while keeping the chat model loaded whenever memory allows:

```sh
curl --unix-socket ~/run/oiu.sock http://localhost/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"bge-small-en-v1.5","input":["hello world","semantic search"]}'
```

### Checkpoints without `tokenizer.json` or a Jinja chat template

Some checkpoints ship `tiktoken.model` instead of `tokenizer.json`, and render chats with Python code instead of a Jinja template. oiu derives the tokenizer directly from `tiktoken.model` and `tokenizer_config.json` without running Python, and caches the derived data in its cache directory.

oiu uses the first chat template that it finds:

1. The file that `models."NAME".chat_template` names in your settings
2. `chat_template.jinja` in the checkpoint
3. `chat_template` in `tokenizer_config.json`
4. `tokenizer-compat/chat_template.jinja` in the checkpoint

Qwen publishes the last one for programs that do not run its Python code, so a recent download of Qwen4 needs no extra step. oiu takes only the template from that folder. `oiu settings get models.NAME.chat_template` shows which file is in use.

The daemon itself never downloads files from the network. When a checkpoint has none of these templates, such as an older download of Qwen4, run:

```sh
oiu models template MODEL_NAME
```

This reads `base_model` from the checkpoint's `README.md`, prints the Hugging Face repository and asks before downloading (pass `--from OWNER/REPO` to choose a repository explicitly, or `--yes` to skip the prompt). It pins the download to the commit returned by the tree API, saves only `chat_template.jinja` plus a `.meta.json` sidecar (commit hash and SHA-256) into `~/.config/oiu/templates/` (leaving the checkpoint folder unchanged), and sets `models."NAME".chat_template` in your settings file. `oiu settings get models.NAME.chat_template` displays both the commit and SHA-256, and re-running the command reports whether the template changed. You can also point `models."NAME".chat_template` at any local Jinja file of your own.

A new model or a new version is available on the next request, without a restart of the daemon ([new downloads](reference/configuration.md#new-downloads)). For settings edits, run `oiu reload` (or `oiu settings set`, which reloads a running LaunchAgent automatically). For an installed service after rebuilding `oiu`, run `oiu install` from the new build to replace the saved binary. Check the service with `oiu status`. To free the model's memory now, run `oiu unload`: the next request starts it again. Then run `uio models refresh local` after connecting the provider below.

## Connect uio

```sh
uio settings set providers.local.protocol openai-chat providers.local.base_url unix://~/run/oiu.sock providers.local.api_key_env '' providers.local.chat.cache_key standard
uio models local
```

A Unix base URL uses `/v1` as its API root by default. uio sends no API key over the socket, because the file permissions of the socket are the access control. You can also connect uio over the OpenAI Responses API (`providers.local.protocol openai-responses`, with a non-empty dummy `api_key_env` because uio requires a key variable for that protocol) or the Anthropic Messages API (`providers.local.protocol anthropic`). See [HTTP API](reference/api.md).

uio reads the `max_model_len` of `/v1/models` as both the context window and the output limit. It always keeps room for a compaction summary (8,192 tokens), the answer and tool output, so it needs a window of at least about 24k tokens. With a local window of 32,768 tokens, lower uio's own limits so its reserves fit:

```sh
uio settings set limits.max_output_tokens 2048 tools.output_tokens 2048
```

For vision-capable checkpoints (such as Qwen3.5, Qwen3.8, Qwen4 or Muse Glimmer), the vision encoder loads on demand on the first image request, so text-only sessions keep their usual memory footprint. To let uio send attached images and screenshots printed with `cat`, enable `image_input` on the model record in uio:

```sh
uio settings set 'models."local/Qwen3.5-4B-OptiQ-4bit".context_window' 32768 'models."local/Qwen3.5-4B-OptiQ-4bit".max_output_tokens' 32768 'models."local/Qwen3.5-4B-OptiQ-4bit".image_input' supported
```

## Run on demand

`oiu serve` runs until you stop it. After 5 minutes without requests, it unloads the model, and the next request loads it again ([`unload_after`](reference/configuration.md#idle-times-exit_after-and-unload_after)). `oiu install` lets launchd (the macOS service manager) start the daemon when a request arrives instead. That daemon unloads the model in the same way, and exits after 10 minutes without requests (`exit_after`).

```sh
oiu install
```

`install` takes the same settings as `serve` and checks them first. It also saves where the Hugging Face cache is, so run it again after you move the cache. It then does the following:

- It copies the program and its resource bundles (with the Metal shaders) to `~/Library/Application Support/oiu/bin`. A later `make build` does not change the installed program, so run `oiu install` again after a build.
- It writes the LaunchAgent `~/Library/LaunchAgents/local.oiu.plist` and loads it. A LaunchAgent is a launchd job that runs in your login session (see [serve while you are away](#serve-while-you-are-away)).
- launchd creates the socket and keeps it open. The first connection starts the daemon. Requests that arrive while the daemon starts or exits wait in the socket's queue, so none is lost.

launchd starts the daemon once right after the installation. That daemon exits after the idle time like any other.

The daemon writes its operational log to the macOS unified log (subsystem `local.oiu`), which macOS rotates automatically. Read it with `oiu logs` or `oiu logs --follow`. A daemon started by hand with `oiu serve` also writes each log line to its terminal, and never exits on its own. Under launchd, it exits after the time in `exit_after`, such as `"10m"`.

Before an idle exit, a model switch, or a graceful stop, the daemon writes its prompt caches to disk under `prompts` in the cache directory. The next request can reuse the saved work. `disk_cache` sets the disk space that all models share (`"5GB"` by default). Stopping a foreground daemon with `SIGINT` or `SIGTERM` writes the prompt caches and removes its socket. Use `oiu cache list` to see disk usage and `oiu logs --follow` to follow the installed service.

To remove the LaunchAgent and the installed program:

```sh
oiu uninstall
```

The cache directory stays. It holds the prompt caches, which contain conversation content. To remove them, run `oiu cache clear` before `oiu uninstall`, or delete the `prompts` folder in the cache directory.

### Connect other clients (`oiu env` and `endpoint.json`)

Every daemon start and `oiu install` write `~/Library/Application Support/oiu/endpoint.json` (mode `0600`) with the Unix socket path, enabled HTTP/HTTPS URLs, API key file paths (never the key itself) and supported APIs. `oiu uninstall` removes it.

Shell scripts can load the socket and optional loopback HTTP base URLs without parsing `config.toml`:

```sh
eval "$(oiu env)"
curl --unix-socket "$OIU_SOCKET" http://localhost/v1/models
```

When loopback HTTP is enabled (`http.port` in `config.toml`), `oiu env` also exports `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL`:

```sh
eval "$(oiu env)"
export OPENAI_API_KEY="$(cat ~/.config/oiu/api-key)"
python3 -c 'from openai import OpenAI; print(OpenAI().models.list())'
```

```js
// Node: read endpoint.json directly when loopback HTTP is enabled.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const endpoint = JSON.parse(
  fs.readFileSync(path.join(os.homedir(), "Library/Application Support/oiu/endpoint.json"), "utf8")
);
const apiKey = fs.readFileSync(endpoint.http.api_key_file, "utf8").trim();
const response = await fetch(`${endpoint.http.url}/v1/models`, {
  headers: { Authorization: `Bearer ${apiKey}` },
});
console.log(await response.json());
```

### Serve while you are away

The LaunchAgent only runs while you are logged in, and only while the Mac is awake. So when you leave a Mac to serve uio or other devices, do not log out and do not let it sleep. Instead, keep it awake with `caffeinate` and lock the screen:

1. Open a terminal and run `caffeinate -i`. It keeps the Mac from going to sleep when nobody uses it. The display can still turn off, which saves power.
2. Leave that terminal window open. `caffeinate` stops when you close the window, press Ctrl-C, or log out.
3. Lock the screen with Ctrl-Command-Q.

What happens to oiu in each situation:

| Situation | What oiu does | What a client sees |
|---|---|---|
| The screen is locked | Nothing changes. Your login session goes on, and launchd starts the daemon on the next request as usual. | Normal answers. |
| The Mac sleeps (idle sleep, the lid closes, or you choose Sleep) | No program runs, oiu included. When the Mac wakes, oiu goes on where it stopped. | A request from another device fails or times out. It does not wake the Mac. |
| You log out | macOS stops the LaunchAgent. A running daemon writes its prompt caches to disk and exits, and launchd closes the socket. | Requests fail until you log in again. |
| You log in again | launchd loads the LaunchAgent again, because it is still installed. You do not need to run `oiu install` again. | The first request starts the daemon, which loads the model first. |
| The Mac starts up or restarts | Nothing runs until you log in. With FileVault on, macOS keeps the disk locked until you log in, so this is true even for system jobs. | Requests fail until you log in. After a power failure, someone has to log in at the Mac. |

A MacBook sleeps when you close its lid, also with `caffeinate`, unless it is connected to power and to an external display. To keep a Mac awake on power for good, without a terminal window, run `sudo pmset -c sleep 0`. Undo this with `sudo pmset -c sleep 10` (or another number of minutes).

## Common problems

- **`no models to serve in FOLDER`.** oiu found no model that it can load in that folder. Download one with the command in the message. When the message lists skipped models, [the reasons](reference/configuration.md#models-that-oiu-skips) say what to do. When your models are in another folder, [set that folder](#use-a-folder-of-your-own).
- **The program stops at start because it cannot find the Metal shaders.** It was built with `swift build`, or it was moved without the rest of the `Release` folder. Build with `make build` and run it from its folder.
- **uio runs out of room in the context window.** Raise `context_window`, or lower uio's `limits.max_output_tokens` and `tools.output_tokens` as shown above. On an 8 GB Mac, a larger window may not fit in memory.
- **Requests fail with 503 `insufficient_memory`.** The model, the prompt and the prompt caches together do not fit in memory. See [when the GPU runs out of memory](#when-the-gpu-runs-out-of-memory).
- **uio reports 429 errors.** All waiting places are taken, including those reserved while streaming starts. The request log separates time waiting for the model (`queue`) from time preparing the prompt (`prepare`). uio retries a 429 only twice. Raise `queue_size` when you run many subagents at once.
- **Requests wait a long time.** The daemon runs one request at a time. Subagents of uio take turns, and the queue order is the arrival order. uio stops a Bash command after 60 seconds by default, and that includes a subagent that waits for its turn. On a slow Mac, raise the limit with `uio settings set tools.timeout_seconds 600`.
- **`another oiu daemon uses the cache directory`.** Two daemons cannot share a cache directory. Another daemon runs already, perhaps the one launchd started. Stop it, or give the second daemon its own `cache_directory`.
- **`something already listens on SOCKET`.** The LaunchAgent probably owns this socket. Use another `--socket` for a daemon you start by hand, or run `oiu uninstall` first.

### When the GPU runs out of memory

macOS lets the GPU use only a part of the Mac's memory, about 27 GB on a 32 GB Mac. The model's weights, the running prompt and the prompt caches of earlier conversations share that part. A large model leaves little room, and an agent with subagents keeps several conversations at once. A long prompt can then fail after minutes of work. Try these steps in order:

1. **Measure what fits.** Run `oiu calibrate` while no daemon runs. It saves a context window that fits this Mac, so the daemon refuses a prompt that is too long at once. It takes a few minutes, and longer for a large model.
2. **Keep fewer conversations in memory.** Lower `memory_cache`. Older conversations then move to the disk cache, and continue from there. For most models that costs little time.
3. **Store the conversation in 8 bits.** A longer prompt then fits. On M5 and newer, this is the default for every model except Mistral 5. On M1 to M4 and for Mistral 5, set `kv_bits = 8` for the model. M1 to M4 can read prompts more slowly then ([8-bit KV cache](reference/configuration.md#8-bit-kv-cache-kv_bits)).
4. **Give the GPU more memory.** Choose a limit that leaves at least 4 GB for macOS, in MB. For example, `sudo sysctl iogpu.wired_limit_mb=28672` allows 28 GB on a 32 GB Mac. Close other large programs while the model runs. The limit is lost at a restart, and `0` brings the default back.
5. **Use a smaller model**, or the same model with fewer bits per weight.

Run `oiu calibrate` again after step 3 or 4, because the saved window belongs to the old settings.
