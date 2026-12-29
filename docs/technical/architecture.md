# Architecture

```text
uio ──HTTP over Unix socket────┐
uio on another Mac ──HTTPS─────┤
                               ▼
                launchd holds both sockets, starts the daemon
                               ▼
                ┌──────────── daemon ─────────────┐
                │ HTTP layer (SwiftNIO, TLS)      │
                │ request queue                   │
                │ engine (mlx-swift-lm)           │
                └─────────────────────────────────┘
```

One daemon exposes a fixed model or a directory of models through the same socket and optional HTTPS listener. Both modes use one lazy-loading path: listeners attach after cheap checkpoint and TLS checks without loading weights (unless `preload = true`), so metadata requests (`/health`, `/v1/models`, `count_tokens`) never allocate GPU memory. One queue serializes generation across all model IDs.

## Parts

| Target | Job |
|---|---|
| `oiu` | The command-line program, without MLX or Metal. It runs the management commands itself, and replaces itself with the sibling `oiud` (`execv`) for `serve` and `calibrate`. |
| `oiud` | The daemon, linked to MLX. It takes over launchd's sockets when there are any, locks the cache directory and starts the server. The first `SIGINT` or `SIGTERM` stops it cleanly, a second one at once ([start and exit](#start-and-exit)). |
| `OIUProtocol` | Wire types and parsers, with Foundation only, so fuzzing builds in a second. It parses requests and keeps the JSON key order, checks structured outputs and `tool_choice`, streams tool-call arguments, checks and hashes inline images, and builds the responses of the four generation APIs. |
| `OIUConfig` | Settings, model folders and per-model profiles, API key files, the cache lock, checkpoint fingerprints, memory tiers, `daemon.json`, metrics, bind addresses and the log. |
| `OIUNetwork` | Small SwiftNIO clients for the management commands, and the TLS checks that `OIUCommands` and `OIUServer` share. No MLX. |
| `OIUPrompt` | Renders chat templates with swift-jinja, tokenizes prompts [in pieces](#prompts-in-pieces), derives a tokenizer from `tiktoken.model` when `tokenizer.json` is missing, expands image placeholders, and finds the [snapshot points](#snapshot-points). No MLX. |
| `OIUEngine` | The only target that imports MLX. `EngineActor` runs on its own serial executor and owns the model, the drafter, the turn cache and the SSD cache. `MLXProcessSettings` alone sets MLX's memory limits. `EngineMemoryGovernor` makes every decision to admit a request or to move a cache out of memory. `ModelHost` loads, switches and unloads models. |
| `OIUServer` | The HTTP and TLS server, authentication, routing, the queue (`Scheduler`), the idle clock and launchd's sockets. `RequestCoordinator` owns everything a request holds and releases it through one path, so a cancelled request in the queue never loads a model. |
| `OIUCommands` | The management commands, the self-signed certificates of `oiu remote`, and the installation of the LaunchAgent. |

## Life of a request

1. The HTTP layer reads the whole body, up to 32 MiB. On the TLS port, it checks the API key first.
2. `ChatRequest` parses the body. `PromptRenderer` renders and tokenizes the prompt. The server checks the model ID and the prompt length, refuses a prompt that can never fit in memory (`Server.refuseWhatCanNeverFit`), and takes a place in the queue. None of this waits for the model lock, which the running request holds for its whole length.
3. Only then does the server send the status line. So every error up to this point gets a proper status code, which uio needs to recognise errors such as `context_length_exceeded`.
4. A streaming response sends its headers and the role chunk at once. The request task group sends `: waiting` after 15 seconds of silence. It cancels and joins this task on completion or disconnect. The response sends text as it arrives and keeps only the tool count for indices and the finish reason. The engine counts reasoning tokens incrementally in bounded chunks for models that omit the reasoning token count.
5. The request waits for its turn. Then the exact memory check runs (`Server.checkMemory`, below). On a model change, the host persists the previous cache if enabled, drops the old engine, clears free MLX buffers and loads the selected checkpoint. The engine takes the best entry from its own turn cache, reads the remaining prompt in chunks and generates. Afterwards it hands the entry back to the cache.
6. Another task watches the connection. When the client leaves, it cancels the work, which stops between prefill chunks or between tokens. Cancellation and completion release the same reservation. The scheduler records the handoff time so queue time excludes preparation and initial writes.
7. The server sends the finish chunk, the usage and `[DONE]`, closes the connection, and writes the log line.

## Model selection

The host prepares the selected template and tokenizer before admission so an oversized prompt can still receive HTTP 400. Concurrent requests share a pending tokenizer load for the same ID. The host retains the active engine and at most one extra prepared renderer after those loads finish. An unknown ID never becomes a filesystem path. A switch only happens after the scheduler grants the model slot. If weight loading fails after streaming starts, the client receives an error event.

In directory mode, new checkpoint folders under `models_directory` appear automatically on the next `/v1/models` call or request without restarting the daemon or unloading the active model. `SIGHUP` (`oiu reload`) reloads the settings file, API keys, TLS certificates, and live settings without interrupting an active request. Disk fingerprints follow symbolic links to include the underlying checkpoint files. Each fingerprint has a separate cache folder under the shared disk budget.

## Turn cache

A coding agent sends the whole conversation on every step, and each step repeats the previous one plus a few new messages. The turn cache keeps the model's work (the per-layer caches) on earlier prompts, so a request reads only the part it does not share with one of them.

The match is by tokens alone. The daemon renders and tokenizes the prompt, and then looks for the entry that shares the longest start with those tokens. For prompts with images, each expanded image placeholder position uses a deterministic negative cache key derived from the SHA-256 digest of the image bytes and the patch index (`InlineImage.cacheKey`), so two prompts with identical text and different images never share an entry past the start of the image. Snapshot intervals never cut inside an image's expanded token span, and each snapshot point also keeps the model's persistent `LMOutput.State` (such as Qwen3.5's multimodal rotary position deltas) so multi-turn image conversations and SSD reloads resume at the right positions. An entry resumes only at a length where it has that state. For a model whose layers can all be cut back, which could otherwise resume at any length, that means the points where the state was kept. This needs no session state from the client and is correct for any model and any template: equal tokens give equal caches.

### Layers that can and cannot go back

An entry can only be reused from a length that every layer can return to. The cache decides this per layer, from what mlx-swift-lm reports about it, not from the model's name:

- A layer whose cache can be trimmed and has no size limit (`KVCacheSimple`, the attention cache) keeps one entry per token. It goes back to any length by cutting off the end. Qwen4 keeps each attention layer's keys and its indexer keys together in a `CacheList`. A `CacheList` reports an offset of 0, because its children hold the lengths, so the cache reads the length of such a layer from `maxTrimCount` instead (`PromptCache.Entry.heldTokens`). A trim from the offset would be negative, and the layer would grow instead of going back.
- Every other layer needs a snapshot: a copy taken while the prompt is read. This covers recurrent layers such as Gated DeltaNet in Qwen3.5 and Qwen4 (`MambaCache`), which only describe the end of what they have read, and sliding-window layers (`RotatingKVCache`), which have forgotten the start. These two, and convolution states, say that they can be trimmed, but only by the few positions they still hold. So the cache asks whether they can go back by more positions than any prompt has (`PromptCache.Entry.canGoBackToAnyLength`).
- One layer can combine both kinds in a `CacheList`. An example is a layer with attention keys and convolution states. Its snapshot copies only the part that cannot be cut back, and the attention keys of a full layer are cut back as usual (`Entry.snapshotCopy` and `Entry.restored`).

So a model with attention layers only can resume at any length and takes no snapshots. A mixed model resumes only at a snapshot. A snapshot copies only the layers that need it, about 48 MiB for Qwen3.5-4B, whatever the length of the prompt.

### Snapshot points

The renderer finds the points where the next request is likely to diverge, by rendering parts of the conversation with the same template. No point depends on Qwen's tokens.

| Point | Where | Why |
|---|---|---|
| End of the last message | Just before the generation prompt. A template without one ends with the last message, and then the point is one token earlier, because the model must read a token to answer | The next step of the same conversation repeats everything up to here. The generated answer comes back in another form (without reasoning, tool calls rendered from JSON), so the shared part ends here, not after the answer. |
| End of the last user message | Only when tool results or assistant turns follow it | Some templates render earlier turns differently once a new user message arrives. Qwen3.5 shows reasoning only in assistant turns after the last user message, so a new user message, such as a uio notice, changes every turn since the previous one. The cache can then go back to this point. |
| End of the stable start | Where the system message ends and the first user message begins | Subagents and new conversations in the same project share the system prompt and the tools. The renderer finds this point by rendering the system message with a placeholder user message and comparing the tokens. |
| Start of the last line of raw text | Only for `/v1/completions`, which has no messages. With a `suffix`, this is the line with the cursor | An editor sends the text before the cursor again after each change, and most changes are in the last line. |
| Every `snapshot_interval` tokens | During a long prefill | A cancelled or changed long prompt keeps most of its work. |

### Prompts in pieces

When a rendered chat prompt is tokenized in one pass, a file or tool result that contains `<|im_end|>`, `<think>` or `<|image_pad|>` turns into real control tokens, so untrusted text can end a tool result early, spoof an image placeholder or start a fake turn. Qwen4 was also trained on prompts whose encoder (`encoding_qwen4.py`) tokenizes protocol and data pieces separately so a tool result ending with a newline keeps two separate `\n` tokens before `<|im_end|>`.

For every model whose tokenizer declares added or special tokens (`SegmentedEncoder`), the renderer works in three steps:

1. The Jinja template renders the text as before. The text stays the source of truth.
2. `PromptSegmenter` renders the template a second time with unique random markers in place of message data strings (content, reasoning and tool-call argument strings, leaving image items intact so template image placeholders stay in control pieces) and aligns the real text against the control pieces and expected data values (exact, trimmed or JSON-escaped) without ever scanning inside data. For models that write Qwen XML tool calls, the body of each call becomes one data piece (`joiningToolCallBodies`), because Qwen4's own encoder reads it in one go: a cut around each argument would give two newline tokens after a value that ends with a newline, instead of the one that the model wrote. If a template alters content in an unexpected way, the renderer logs the fallback once per model, increments `segmentation_fallbacks` in `daemon.json` (reported by `oiu status`), and encodes in one pass.
3. `SegmentedEncoder` tokenizes control pieces with the normal tokenizer and data pieces with added tokens disabled: when a data piece would emit an added token ID, it encodes through a second plain tokenizer built without `added_tokens` on first use.

An agent sends the whole conversation on every turn, so the renderer remembers earlier work (`PieceTokenCache`, `ScaledImageSizes`). It keeps the tokens of each data piece, for the last one to two million tokens. It also keeps the scaled size of each image, by the SHA-256 hash of its bytes. A known image is only decoded when the model must read it again. Both live in memory only, and go away at an unload or when another model takes the place of this one.

Snapshot points (`resumeLength`, `lastQueryEnd`, `stableStart`) are computed on the pre-expansion tokens (using piece boundaries when segmented) and then mapped into post-expansion token indices via `PromptRenderer.expandedPosition`, so conversations with images inside tool results keep their `lastQueryEnd` snapshot point. Core Image decoding of new images and pure-Swift patch-grid sizing (`ImagePlaceholderGeometry`) run on the preparation queue. A known image that the model must read again is decoded while the request holds the model. MLX image arrays (`PendingPromptImages.buildPayload`) are built strictly inside `ModelContainer.perform` and skipped when every image lies in the reused prefix.

### Lookup and eviction

- For each entry, the usable length is the longest length that the entry can return to and that the prompt shares. At least one prompt token always stays unread, because the model must read a token to predict the next one. The longest usable length wins. On a tie, the entry with the same `prompt_cache_key` wins.
- When the usable length reaches the point where the entry's own conversation will resume, the request takes the entry itself and cuts it back (`hit`). Otherwise the entry is still needed by its own conversation, so the request gets a copy of its start and the entry stays (`branch`). A copy of the attention layers costs memory, but the alternative throws away work the other conversation will need.
- After the request, the entry goes back to the cache with the new prompt's tokens. Its live layers also hold the answer, which the next reuse cuts off.
- A request that is cancelled during its prefill keeps its entry up to its last snapshot. The same request sent again continues that entry, because the entry holds nothing past that point that another request would need. An entry that was cancelled before it reached any point it can resume from is dropped, because nothing can continue it.
- After each request, an entry keeps only the snapshots at the snapshot points of its new prompt. Each snapshot of a mixed model costs a copy of its recurrent layers (about 48 MiB for Qwen3.5-4B), and an agent conversation would otherwise keep one for every step it took. The model state at the entry's own length (the M-RoPE position offset of a Qwen3.5 model, and the MTP head's boundary) always stays, even when its snapshot goes. The request goes on from the live layers at that length, and a Qwen3.5 model refuses to continue a cache without its position state (`missingState`). This also holds with no memory for optional snapshots, as in `oiu calibrate`.
- The entry of the last request always stays. Older entries stay while their total size fits `cache_memory_mb`, most recently used first. A branch source does not count as used, so it is dropped before its copy.
- The presence penalty (a sampler setting that makes repeated tokens less likely, 1.5 in Qwen3.5's `generation_config.json`) looks at the last tokens of the prompt. The engine gives it the whole prompt, also when most of it came from the cache, so a cache hit samples the same way as a fresh read.

## MTP

Some checkpoints, such as Qwen4-35B-A3B and OptiQ Qwen3.5/Qwen3.8 checkpoints, have an MTP head: one extra layer that guesses the token after the next one. When `mtp` is on, `Engine.loadDrafter` loads the drafter set by `models."FOLDER".draft_model`, or else the checkpoint's own head from top-level weight files or `optiq/mtp.safetensors` (`qwen35/mtp-shared-optiq-and-chunked-prefill`), using `MTPDrafterModelFactory` and checking it with `validateCompatibility`. Each step then gives the model two tokens: the token it predicted in the last step, and the head's guess for the one after. The model checks both in one forward pass. When the guess matches what the model itself predicts, the step yields two tokens. Otherwise the model's own token replaces the guess and the cache drops the extra position. At temperature 0 the answer is the model's greedy answer. At other temperatures, the guess is kept with the probability-ratio rule, so the tokens follow the model's own distribution.

The head has its own cache. It reads each token together with the target model's hidden representation for the token before it (Qwen4's hyper-connection streams, or Qwen3.5/Qwen3.8's final-normed hidden state). So after `n` tokens of a prompt, the head's cache holds `n - 1` tokens, and continuing needs the boundary hidden state of token `n - 1`. The turn cache keeps both with each entry (`PromptCache.Drafter`):

- While the prompt is read up to each snapshot point, the model also returns its streams (`Engine.prefillWithStreams`), and the head reads the same part (`Engine.extend`). The head reads the streams of several chunks at once (`Engine.drafterGroupTokens`): a group holds up to 1/64 of the GPU working set. The turn cache keeps the bytes of the streams per token that the last prefill measured (`PromptCache.drafterStreamBytesPerToken`). Until a prefill has measured them, the first group is one chunk. Feeding the head after every chunk would make each chunk wait for the GPU, and the n-gram rows of the next chunk could not be read ahead. The entry keeps the streams of the last token at each snapshot point: a few kilobytes each, or 67 KB with the draft model of Muse Glimmer.
- The rest of the prompt and the answer go through mlx-swift-lm's `MTPSpeculativeTokenIterator`, which continues the head from the state at the last snapshot point. At the end it hands back the head's state, which the entry keeps.
- Going back to a snapshot point cuts the head's cache back to one token before it, or takes the copy of the [window](#a-draft-model-that-writes-a-whole-block) at that point. When the entry has no streams for that point, it drops the head's cache, and the conversation continues without the head until a new conversation starts. It can still copy.

### A draft model that writes a whole block

Muse Glimmer has no head. Meta's draft model for it is a DFlash 2 model (`common/dflash2-drafts`): five layers that read the outputs of layers 1, 13, 25, 37 and 49 of Muse Glimmer, and guess 15 tokens in a single pass. It shares the token embeddings and the vocabulary head of Muse Glimmer, and its own weights are quantised to 4 bits at load. It fits the interface of the other heads. Its state stays one token behind the target, and the outputs of the last token are the streams that the turn cache keeps at each snapshot point. So the turn cache and the SSD cache treat it like an MTP head.

- **Number of guesses.** The guesses of a block depend on each other, so the draft model always runs the whole block, and the step checks the first ones. When `mtp_drafts` is not set, the maximum is the whole block, which oiu reads from the `config.json` of the draft model (`ModelCatalog.declaredDraftsPerBlock`).
- **Rejected guesses.** 39 of the 52 layers of Muse Glimmer keep a sliding window of 2,048 tokens, which cannot be cut back once it is full. mlx-swift-lm checks the guesses on a staged view of the cache (`beginRound`), and only accepted tokens reach the cache.
- **Copies.** A copy from the conversation replaces the block, up to 15 tokens. The draft model has no first guess to compare it with. A match of 6 tokens is still long enough: the model accepts nearly all copied tokens ([performance](performance.md#muse-glimmer-with-a-draft-model)).
- **Memory.** The five layers read only the last 2,047 tokens, so their cache keeps that window (`DFlash2ContextCache`), and it does not grow with the conversation. The window takes 42 MB for all layers. A window that moved on cannot be cut back, so the entry keeps a copy of it at each snapshot point. Going back to a point cuts the cache by up to 64 tokens, or takes the copy.

### More than one guess per step

The linear attention layers of Qwen4 and Qwen3.5/Qwen3.8 keep a recurrent state, which cannot be cut back. So a step that checks several guesses keeps a copy of that state after each of its tokens (`common/mamba-speculative-checkpoints`, and `mtp-wide-verify` in `qwen35/` and `qwen4/`). When the model rejects a guess, the cache takes the copy after the last accepted token, and the attention caches drop the rest. A step can check up to 15 guesses, from one of two sources:

- **The head.** With `mtp_drafts` above 1 (an MTP head stops at 7), the head reads its own first guess and guesses again. After the step it reads the accepted tokens again with the model's output. Upstream's `MTPBlockSizer` chooses the number of guesses for each step: it compares the measured time of each step width with the share of guesses that passed. A fixed number is slower on Qwen3.8 ([performance](performance.md#choosing-the-number-of-drafts-per-step)).
- **A copy from the conversation.** `ContextCopyProposer` indexes every three tokens in a row of the prompt and the answer so far, and looks for the longest earlier match of the end of the text, up to 64 tokens. With a match of at least 6 tokens, the step checks up to 7 tokens that followed it, but only when the head's guess is the copy's first token. A copy whose first token is wrong costs a wide step for a single token. Right after a copy that was accepted whole, a match of at least 16 tokens gives a copy of 15, because text that is being written out, such as an edited file, repeats verbatim. After four copies in a row whose first token was rejected, it pauses for eight steps. A copy never contains an image key. Without a head or draft model, `PromptLookupTokenIterator` checks the copies (`Engine.copyIterator`). After a normal step, the next token of the model takes the place of the head's guess. Directly after a copy, the next copy is checked without it. This iterator keeps one copy of the recurrent state per step. After a rejection it goes back to that copy and reads the accepted tokens again, which costs one more step.

When an engine with a head or draft model loads, it runs a short prompt and then steps of several widths, so the first copy does not wait for its kernels to compile. The prompt comes first, because a step of several tokens on an empty cache changes the later answers of Qwen4. The reason is not known.

Requests with a repetition or presence penalty still use the head: `WholePromptProcessor` shows the penalty the whole prompt, so a verify step applies the same penalties as single-token decoding. It also passes on `supportsDraftReplay`, so all drafts of a step are checked with one read from the GPU. Without a head, copies under a penalty or at a temperature above 0 are checked one by one. A thinking budget does not support this, and then each draft is checked on its own. The SSD cache stores the head's cache too. Requests with a forced tool call or JSON output use drafts too. Their processors must see each kept token before they can judge the next one, so those drafts are checked one by one. After the forced opening of a call without a schema, nothing is left to limit, and the drafts are checked together again.

## SSD cache

The turn cache only lives in memory. When the daemon exits after its idle time, or an entry no longer fits in `cache_memory_mb`, the SSD cache keeps the entry in `prompts` in the cache directory. When a request has both an in-memory match and a longer SSD match, `PromptCache.shouldPreferDisk` compares the predicted SSD load time (`diskBytes / ssdReadBytesPerSecond + 0.03s`, using block and point byte totals read directly from SQLite without opening `.safetensors` files) against the predicted time to prefill the extra tokens from memory (`(diskLength - memoryLength) / prefillTokensPerSecond`), updating both rates from observed prefills (`>= 64` tokens) and SSD loads. Both `PromptCache.plan` and `PromptCache.lease` share that helper so admission estimates and actual cache leases agree. When memory has no match (`memoryLength == 0`), any usable SSD match is loaded, and the log shows `cache=disk`.

### Files

```text
prompts/index.sqlite
prompts/FINGERPRINT/blocks/BLOCKHASH.safetensors
prompts/FINGERPRINT/points/POINTID.safetensors
```

- **Fixed blocks.** Token-segmentable attention layers are cut into fixed blocks of 1,024 tokens plus a short tail block. Each block is named by a chained SHA-256 hash of the previous block's hash, its own cache keys (including negative image-hash keys), layout hash, drafter flag and resumable flag. Conversations that share a prefix share immutable block files without re-hashing earlier tokens. A growing conversation adds only its new full blocks and tail.
- **Points.** A point file holds the copies of non-trimmable layers (recurrent or sliding-window caches), persistent `LMOutput.State` arrays (such as VLM rotary position deltas), the MTP drafter boundary stream, and the window of a draft model that keeps only its last tokens. Prefill writes points only at meaningful resume positions (`stableStart`, `lastQueryEnd` and conversation end), skipping intermediate interval snapshots. Loading at a length joins the fixed blocks covering `0..<length`, trims any excess tokens from the final loaded block, and restores non-trimmable layers from the point file at `length`. The entry then holds only that point. So when a longer conversation replaces the one it continues, it keeps the first point of that conversation, which is normally the stable start.
- **SQLite WAL index.** One shared database (`prompts/index.sqlite` in WAL mode, using macOS's built-in `SQLite3`) tracks models, blocks, points, reference counts, running byte totals and conversations across all models. Startup opens the database without loading conversation token lists into memory and deletes any orphaned files on disk that the index does not name. Lookups hash full blocks of the prompt once and query by `first_block_hash`, decoding binary `tokens_blob` only for matching candidates. A cache hit updates a single `last_use` row without rewriting any files.
- **Durable writes.** Each block and point file is written to a temporary name, set to mode `0600`, synced with `fsync`, and renamed atomically. The SQLite index transaction commits only after all block and point files exist on disk. Each write logs bytes written by kind (`blocks`, `points`, `index`), and `DaemonState` tracks SSD bytes read and written both as totals (`ssd_bytes_read`, `ssd_bytes_written`) and split by kind (`ssd_io_by_kind`).
- **Fingerprint.** The folder name is a meaning-based hash of the checkpoint: weight files (`.safetensors`) by name, size, safetensors header and three 64 KB content samples (without modification times), plus semantic model, tokenizer, chat template and vision processor files, any external `chat_template` override, and any active drafter directory or auxiliary MTP file. Unrelated files such as `README.md` are ignored. The hash also covers the vendor code that computes the saved numbers: the pinned commits of mlx-swift-lm, mlx-swift and MLX, and the patched source files that the model's family can use. So a change in the code of one model keeps the caches of the others, and a change in shared code or a vendor update starts new caches for all ([the list of files](development.md#dependencies)).

### Writes and limits

- Pending SSD writes run one entry per exclusive turn of `EngineActor`, freeing each entry's memory immediately and yielding between entries so waiting requests acquire the model lock without waiting behind multiple SSD writes. Until its write, an entry can still be found: a request that continues it takes it back, and it is then not written.
- Before an idle exit, the daemon writes every entry in memory. Under a tight stop deadline, point files are written newest-first so the latest resumable state lands before older points.
- One `ssd_cache_gb` budget covers tracked blocks and points across all models via SQLite's running byte total without walking folders. Over the budget, untracked dormant folders go first, then unshared middle points (keeping each chain's first point and newest four), then oldest conversations across all models in one LRU query. Shared blocks and points stay on disk until their reference count reaches zero.
- On the first start with format 2, legacy format-1 `entries/` and `segments/` folders are removed automatically.
- Files and folders are readable by the user only (`0600` and `0700`), because they hold conversation content.

### Which models it supports

The SSD cache stores the layers that need snapshots whole, through each cache type's own `state`, `metaState` and `restore` in mlx-swift-lm. It cuts the layers that can be cut back into token ranges, and joins each array again along its second-to-last axis. That only works for cache types that state it, through `TokenSegmentableKVCache` ([common/token-segmentable-caches](../../patches/mlx-swift-lm/common/token-segmentable-caches.md)): plain `KVCacheSimple`, `QuantizedKVCache`, Qwen4's indexer keys, and a `CacheList` whose children all qualify. So it checks the model's cache layers at start: the snapshot layers must have a type that can restore itself, and the other layers must be token segmentable. Qwen3.5 and Qwen4 both qualify. A model whose layers combine both kinds in one `CacheList` does not, because the SSD cache stores a layer in only one of the two ways. For a model that does not qualify, it logs that it is off. Qwen4's indexer does not save its pooled blocks. It pools them again from the raw keys on the next request. It never writes a file it cannot read back correctly. A model with attention layers only takes snapshots without copies, which mark where the segments end.

## Memory pressure

`MemoryPressure.swift` listens for the system's memory pressure events. The [`memory_guard`](../reference/configuration.md#memory-guard) setting decides what each event does. With the default `balanced`:

- **Warning.** Every cache entry except the most recent one leaves memory, to the SSD when that cache is on. Then the experts shrink, if the model [streams them](#the-gpu-working-set). A running request does this itself (see below), and its own entry stays too. MLX's buffer cache is cleared. The most recent entry stays, because the next step of that conversation is the most likely next request.
- **Critical, under launchd.** The daemon stops accepting connections. The running request stops after its current prefill chunk or token and ends with a `memory_pressure` error (503 before the headers go out), so clients such as uio drop the partial turn and try again. The daemon writes its newest prompt caches within 5 seconds and exits. Writing gigabytes would make the pressure worse. launchd starts it again on the next request.
- **Critical, started by hand.** Nothing would start the daemon again, so it handles the event like a warning.

`Server.watch` reads the events in order and never waits for the model. On a warning it sets a flag (`Engine.requestRelief`). `RunningRequestMemory` looks at this flag before each token and before each part of a prompt, on the thread that runs the model, and frees the memory there. A prompt is read in parts that end at the snapshot points, so a part has at most `snapshot_interval` tokens, and a warning can wait that long. With `snapshot_interval = 0`, only the ends of messages split a prompt. The last part has no check of its own, and the first token follows it. When no request runs, a separate task frees the memory in a turn of its own. Whoever comes first clears the flag, so a warning never shrinks the experts twice. Two warnings before the next check count as one. A critical event sets the stop flags without the lock, so it takes effect at once.

### The memory check of a request

The check runs twice. Before a request takes a place in the queue, `Server.refuseWhatCanNeverFit` refuses only a prompt that would not fit even if every cached prompt left memory. It uses a copy of the cache facts (`MemoryFacts`), because the model lock may be held for minutes. While the image encoder is in memory it refuses nothing, because it does not know the size of the encoder. Once the request has its turn, the exact check runs under the lock. A refusal there can come after the stream started.

The exact check compares what the new tokens need with what is left. The need follows from the attention layers of the most recent entry, so the check starts after the first request of a model. What is left is the free, inactive, purgeable and speculative pages, a share of other programs' memory, and MLX's buffer cache, minus the reserve of the tier and 512 MiB for temporary arrays. When the tokens do not fit, `EngineActor.checkSystemHeadroom` frees memory in steps, the cheapest to get back first, and checks after each step. The daemon:

1. moves the image encoder out of memory, unless the request holds an image that is not in the prompt cache. The next new image loads it again;
2. moves the cold entries out: all but the one that the request continues, or else the most recent one;
3. moves the last entry out too, unless the request is the next turn of that conversation. A request that only shares a start with it reads that start again, and does so only when it then fits;
4. shrinks the experts of a model with expert streaming, as often as needed;
5. refuses with 503 `insufficient_memory` and `Retry-After: 30`.

macOS counts freed GPU memory late, 0.4 to 1.0 s on a Mac mini (M6, 32 GB). So after each step the daemon reads the counters for up to 2 s (`EngineActor.freedMemoryDelay`) before it takes the next one. A cancelled request or a stopping daemon ends the steps.

### The GPU working set

A large model can run out of the GPU's working set before the system runs out of memory. Six measures keep a step within it:

- **Step reserve.** The warm-up runs the widest step. Its peak above what it leaves behind is the reserve that a step needs (`Engine.stepReserve`), 3.0 GB for Qwen3.8-27B. The warm-up reads only a few tokens, and a full prompt step needs more: 1.8 to 2.0 GB instead of 0.4 GB on Qwen4 with a Mac mini (M6, 32 GB). So each finished prompt with at least one full step also reports its peak (`EngineMemoryGovernor.recordPromptPeak`). Later requests make room for the largest one, or for a part of it when they read less than one step. Prompts with a new image have their own peak, because the image encoder runs too. With streamed experts, a request can take longer prompt steps than the warm-up. `EngineMemoryGovernor.promptStep` checks the room for those separately, for each request.
- **Experts that leave memory.** With `expert_memory_gb`, the experts of a model can shrink when moving other conversations out is not enough. `ExpertPlan` holds the limits and the arithmetic, the governor counts what is missing (`missingBytesForRequest`) or free (`expertsToGrowTo`), and `ExpertStreaming.resize` changes the slots of all layers. `EngineActor.resizeExperts` calls it between requests, and `RunningRequestMemory` between two tokens or two parts of a prompt. Both hold the exclusive turn. The change first waits for the GPU. Work that MLX has not started yet keeps the old arrays, so it still finds its experts. The number of slots never changes the output. The load starts with the fewest experts a token can use, so that the memory it finds free is measured and not estimated, and then grows them before the warm-up. With all experts in memory, the model runs with its normal traces. A request can shrink the experts twice: once for the free memory of the system, and once for the GPU working set. A prompt with at least 65,536 new tokens also gets room for the longest prompt step when experts are on the SSD anyway. For shorter prompts, more experts are worth more than longer steps ([performance](performance.md#expert-streaming-on-qwen4)).
- **Room before each request.** `PromptCache.plan` adds up what the request will add: its new tokens, the room for its answer, a branch copy, an entry from the SSD and new snapshots. When active memory plus that need and the reserve passes 95% of the working set, the image encoder leaves first when the request has no new image. Then `PromptCache.makeRoom` moves the least recently used entries out. The entry that the request continues stays, unless the request only shares a start with it and does not fit otherwise. Tables that stay in the checkpoint file do not count, although MLX counts them as active memory. If they did, every switch between two Qwen4 conversations would move one of them out ([performance](performance.md#alternating-qwen4-conversations)).
- **Room for the answer.** Clients such as uio send the whole context window as `max_tokens`, and room for all of it would push every other conversation out of memory. So `EngineMemoryGovernor.reservedAnswerTokens` reserves the longest of the last 8 answers, with a minimum of 4,096 tokens and a maximum of `max_tokens`. When an answer comes within 512 tokens of the end of its reservation, `makeRoomForAnswer` reserves 4,096 more, and moves the least recently used entries out when they no longer fit. When that is not enough, the experts shrink (`missingBytesForAnswer`). That happens on the thread that generates the answer, between two tokens. The request holds the exclusive turn of `EngineActor`, so nothing else uses the cache then, and its own entry is on lease and cannot leave. A branch shares snapshots with the entry it came from, so the daemon measures memory again after each move.
- **Computed entries.** MLX computes an array only when something needs it, and until then the array keeps all of its inputs in memory. After an MTP step that goes back, the recurrent states are such arrays, and for Qwen3.8-27B they can hold about 2 GB that no array reports. So `PromptCache.store` computes every array of an entry before it keeps it (`Entry.materialize`). That waits for the GPU once per request and does not change the values.
- **Buffer pool cap.** `Engine.limitBufferCache` caps MLX's pool of freed buffers (see [mlx-swift-lm](mlx-swift-lm.md#things-to-know)).

After `oiu calibrate`, `makeRoom` also keeps the total number of tokens in memory within the measured limit.

### When MLX fails

MLX's default error handler ends the process. So `Engine.generate` installs a handler for each request, which records the first message in an `MLXFailure` and logs it (`MLX error: ...`). MLX goes on with broken arrays after an error, and a read of an array without a buffer would crash. `mlx/zeros-for-arrays-without-a-buffer` gives zeros instead, so the loop reaches its next check of the failure.

The request then ends with 503 `insufficient_memory`, or with 500 for any other MLX error. Its cache entry is dropped. Every other entry leaves memory too, without a write to the SSD, because the daemon cannot tell which arrays the failed work reached. `PromptCache.finish` evaluates an entry before it stores it, because that can be the first work that fails. If the other entries stayed, every later request could run out of GPU memory too. The keep-warm kernel ignores errors. An MLX error anywhere else still ends the process, because it means that the daemon itself is broken.

## Start and exit

**Start.** launchd creates the sockets when the LaunchAgent is loaded, and starts `oiud serve` on the first connection. That connection waits in the socket's queue while the model loads. The daemon gets the sockets with `launch_activate_socket`, through a C wrapper, because Swift cannot import `launch.h`. When the settings name an IP address that the Mac does not have, launchd still creates the other sockets, but hands over an unbound socket for the missing one. For this reason `oiu remote enable --lan` binds wildcard addresses and filters by subnet.

**Idle.** The idle clock counts generation work, from admission until the caches are written, and not open connections. So polling `/health` or `/v1/models` never keeps the weights loaded. After `model_idle_seconds`, the daemon writes the prompt caches to the SSD and drops the engine. Under launchd, it exits after `idle_seconds`. A daemon started by hand never exits on its own, because nothing would start it again. All timers use `ContinuousClock`, so a change of the system time cannot trigger a false exit. While there is no work, the process has background priority. A request for an answer, an embedding or a token count raises it to normal from the parsing until the last frame is sent, and so does the write of the caches at shutdown.

**Stop.** Every way to stop shares one path with a deadline (`Server.beginStop`, `finishStop` and `ModelHost.persist(until:)`): idle exit, signals, critical memory pressure and a model switch. It closes admission, stops the running request when asked, waits for open connections, and writes the prompt caches newest first until the deadline. The deadline is 15 seconds, or 5 under critical pressure. A file write that has started always finishes, so every file stays whole.

**Signals.** The first `SIGTERM` lets the running request finish. Waiting and new requests get 503 `server_shutting_down` with `Retry-After: 1`. `oiu unload` sends `SIGTERM` and waits up to `--timeout` seconds (60 by default). Then it sends `SIGUSR1`, which cuts the running request short at its next chunk or token. A second `SIGINT` or `SIGTERM` exits at once with status 130 or 143. The LaunchAgent sets `ExitTimeOut` to 120 seconds. `launchctl bootout` returns before the daemon has exited, and loading the job again too early fails with `Bootstrap failed: 5`, so `install` and `uninstall` wait until launchd no longer knows the job.

**Stalled clients.** `ResponseWriter` closes a connection when a write makes no progress for 60 seconds, and cancels its generation, so the next request can start.

**State.** The daemon keeps its state in `daemon.json` in the cache directory: its PID, the model and its state, the last load error, the queue, and the running request. It removes the file at exit. `oiu status` reads this file and asks launchd, so it never connects to the socket and never starts the daemon.

**Keep warm.** For `keep_warm_seconds` after a load or a request, a kernel of one element every 0.5 s keeps the GPU awake (`Engine.startKeepingWarm`). When the GPU sleeps, macOS may compress the model's buffers, and the next request then waits seconds for them ([performance](performance.md#keeping-the-gpu-awake)). It stops on memory pressure and on an unload, and skips battery power with `keep_warm_on_battery = false`.

## Design decisions

- **Ordered JSON and own rendering.** swift-jinja sorts the keys of plain Swift dictionaries. Python keeps the key order of the request. The template prints each tool schema with `tojson`, so sorted keys change the prompt. The daemon therefore parses requests into ordered values and renders the template itself, instead of passing Foundation dictionaries to mlx-swift-lm. [Performance](performance.md#chat-templates) has the comparison with Python.
- **Later system messages become user messages.** Qwen templates refuse a `system` message that is not first. uio sends such notices, for example after an interrupted run, and refusing them would break the whole conversation.
- **`max_tokens` is cut down, not refused.** uio reads `max_model_len` as the output limit too, so it may send the whole context window as `max_tokens`. Only a prompt that alone does not fit is refused.
- **Sampling defaults from the checkpoint.** Qwen models repeat themselves with plain greedy decoding. A request without `temperature` or `top_p` gets the values of `generation_config.json`. A `temperature` in the settings wins over the file. `ModelCatalog` resolves it, together with the context window and the model's names, once per checkpoint at start, so single-model and directory mode share one rule and a model switch never mixes the values of two checkpoints.
- **Names stay compatible.** The catalog lists the folder name or an alias, but routes the lowercase folder name too, because clients such as uio can have saved that name. A name that matches two checkpoints stops the start, because routing would otherwise depend on folder order.
- **A large queue.** uio runs subagents in parallel, and one turn can take minutes. A waiting request costs only its body. uio retries a 429 only twice, so a small queue would make subagents fail during normal use.
- **`Connection: close` on every response.** A client could otherwise hold an idle connection to a daemon that has exited, and Go's HTTP client does not retry a POST on such a connection. A new connection is cheap. Over HTTPS, it also costs a TLS handshake, which takes milliseconds and does not matter next to a model turn.
- **No pipelining assistance.** SwiftNIO's pipelining helper stops reading while a response is open. That would hide a client that closes the connection during a long prompt, and each connection carries one request anyway.
- **The API key is compared in constant time,** so it cannot be guessed one byte at a time.
- **No prompt or answer text in the log.** The log line holds only sizes and times. `record_requests` writes request bodies, but only to the cache directory, which belongs to the user only.
- **The turn cache uses only public mlx-swift-lm interfaces.** mlx-swift-lm has its own prompt cache and checkpoint code, but it is internal to the package. The daemon builds on `newCache`, `prepare`, the model call and `TokenIterator` instead, so a new pin does not break it.
- **The cache needs no lock.** `PromptCache`, `DiskCache`, `EngineMemoryGovernor`, `MTPDepthController` and the loaded drafter are non-Sendable types isolated inside `EngineActor`, which executes on `MLXSerialExecutor`'s single serial dispatch queue with a FIFO exclusive turn guard. During a request, its prefill task and its token loop use them one after the other, while the request holds the turn. Swift 6 strict concurrency enforces that no other task touches them, except where the [boxes](#types-that-swift-cannot-check) hand them over. Only the SSD byte counts of `DiskCache` have a lock, because the server reads them between turns. Batching will need copies of entries.
- **No `EnablePressuredExit`.** With this key, launchd may stop the idle daemon under memory pressure. But launchd sends `SIGKILL` at once to a job without an open XPC transaction, so the daemon could not write its caches. With an open transaction, the daemon counts as active, and macOS does not choose it. The daemon's own critical-pressure exit already writes the latest cache, and the idle exit frees the memory after `idle_seconds`.
- **One daemon per cache directory.** Two daemons with the same caches would overwrite each other's files. The `flock` lock ends with the process, even after a crash, so a stale lock file never blocks a start.
- **A hand-started daemon does not replace a live socket.** Before it binds, it tries to connect to its socket path. If something answers, the socket may belong to launchd, and replacing the file would leave launchd's socket out of reach. The daemon refuses to start instead. The test connection starts launchd's daemon when the socket is launchd's, which is harmless.
- **An accept error does not stop the server.** On macOS, setting up a connection that the client closed while it waited in the queue can fail with `NIOFcntlFailedError`, and listeners can also hit transient accept errors (`ECONNABORTED`, `ECONNRESET`, `EMFILE`, `ENFILE`). SwiftNIO keeps the listener open, but its async stream ends on any error. `AcceptErrorFilter` drops transient errors in front of the stream, and on `EMFILE` or `ENFILE` pauses `autoRead` for 100 ms so the event loop does not spin.
- **Bounded HTTP connections, deadlines and upload memory.** `Server.accept` caps concurrent open connections at `max(64, 2 * queue_size)` and closes excess connections cleanly. Each connection enforces a 30 s per-part inactivity timeout plus monotonic total deadlines of 60 s for the head and 5 minutes for the body. Loopback plain HTTP requires exactly one loopback `Host` header. Oversized `Content-Length` headers receive HTTP 413 at the head, valid `Expect: 100-continue` requests receive `100 Continue` immediately, and `BodyByteBudget` bounds total in-flight request body bytes across all connections (4 times the 32 MiB body limit by default) until prompt preparation replaces the raw body. Private files (`daemon.json`, `calibration.json`, derived tokenizer caches, fetched templates, TLS keys and API keys) are created atomically with mode `0600`, and both the LaunchAgent (`SoftResourceLimits.NumberOfFiles`) and `oiu serve` raise the soft open-file limit to 4,096.
- **The program is copied at installation.** The LaunchAgent runs a copy in `~/Library/Application Support/oiu/bin` with its resource bundles, because MLX loads its shaders from a bundle next to the program. A rebuild or a cleaned build folder then never changes or removes the program launchd runs.
- **The generation stream is read in its own task.** An `AsyncStream` ends at once when the task that reads it is cancelled. mlx-swift-lm sends the token counts and times as the last event, also after a cancel, so the engine reads the stream in a separate task and cancels only the generation. Otherwise the log line of a client that left would show zeros.

## Types that Swift cannot check

The code has no `nonisolated(unsafe)` globals. A few types are `@unchecked Sendable`, for one of these reasons:

- **A lock protects the state:** `MLXFailure` and `PlainTokenizerState`.
- **The state never changes after its creation:** `MemoryPressureMonitor`.
- **Only the generation that uses it reads or changes it, one step at a time:** `VocabularyTokenTable` and `AutomatonTokenMaskCache`.
- **Only the channel's event loop touches it:** the response handlers in `LiveListenerProbe`.
- **It hands one value from one task to another, and never to both at once:** `NonSendableClosureBox`, `DrafterExtractionBox`, `DrafterHandoff`, `PrefillWorkBox` and `RequestPartsBox`.

A new one needs a reason from this list, or a new entry.

## Not in scope

- Several models in memory at once.
- Training, fine-tuning, or converting checkpoints.
- A web interface.
