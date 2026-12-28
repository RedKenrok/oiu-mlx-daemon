# Feature requests and open ideas

The requests describe proposed behaviour, not implemented features. The [documentation index](README.md) describes the current daemon.
## Deferred

These ideas are not prioritised. Each one keeps its open questions until it is picked up again.

### Batching

The daemon runs one request at a time. Batching runs several requests in one forward pass, which helps when uio runs several subagents at once.

Deferred until upstream `mlx-swift-lm` adds native batching support. Checking `vendor/mlx-swift-lm` showed that batching is not a small change:

- `mlx-swift-lm` has no `BatchGenerator`, `BatchKVCache` or `BatchRotatingKVCache` (only `ArraysCache` implements `filter(batchIndices:)` and `extend(other:)`, and `RoPEApplication.swift` defines a `BatchPositionedKVCache` protocol). Building continuous batching today would require a multi-thousand-line patch to `mlx-swift-lm` plus major scheduler and turn-cache changes in `oiu`.
- Qwen4's fused decode, sparse attention and PLE kernels (`Qwen4Exp.swift` and `Qwen4ExpKernels.swift`) assume batch size 1 (`B == 1`), and MTP wide-verify checkpoints (`MambaCache`, `common/mamba-speculative-checkpoints`, `qwen35/mtp-wide-verify`, `qwen4/mtp-wide-verify`) also run on batch size 1 only. Batching on Qwen4 would bypass those fast paths and disable MTP drafting unless they were rewritten too.

One request at a time was fast enough for a uio task with two parallel subagents on Qwen4: a subagent waited at most 18 s ([performance](technical/performance.md#uio-with-qwen4-on-the-mac-mini-m6-32-gb)). Revisit this once `mlx-swift-lm` gains native batched KV caches and generation.

### Drafts for Muse Glimmer 1.5

The model decodes at 6.5 to 9.6 tokens per second, and drafts are the only way to make it clearly faster, because memory bandwidth limits single tokens. Meta publishes a drafter (`Muse-Glimmer-1.5-30B-assistant`, 2.8B parameters, DFlash-2), and oMLX supports it.

Deferred until upstream `mlx-swift-lm` has a DFlash-2 drafter to use or build on. Open question: rejected drafts must be taken back from sliding-window layers of 2,048 tokens.

### INT8 prefill by default

`int8_prefill` reads long prompts faster on M5 and newer ([INT8 prefill](reference/configuration.md#int8-prefill-int8_prefill--true)). It is off by default, because it rounds the activations and so changes the numbers of the model a little. The drift checks compare numbers and not the quality of real work. Qwen3.5-9B also misses one drift limit, for unlikely alternatives ([performance](technical/performance.md#int8-prefill-with-mlxs-dense-products)). Before the default can change, uio's evaluation tasks should run with the setting off and on for each model family, several rounds each, because one attempt per task says little.

### Several models in memory

oiu keeps one model in memory. On a Mac with 64 GB or more, two programs that use different models force a reload of 10 to 30 s on every switch. A memory-budgeted pool of engines (`max_loaded_models`, default 1) would keep more than one model when they fit, and drop the least recently used one when memory is needed. Open questions: how to count the memory of a second model before loading it, how the wired-memory ticket and MLX's process-wide limits work with two engines, and whether the scheduler should then prefer requests for a loaded model. The daemon already allows one small embedding model to stay loaded next to the active chat model (see [API reference](reference/api.md#post-v1embeddings)).

### Offering patches upstream

oiu does not offer its patches to mlx-swift-lm or MLX for now. mlx-swift-lm's policy asks the contributor to understand and own every line and to open each pull request by hand. Candidates, if that changes: `common/copy-conv-state-out-of-prompt-chunk` (the conv-state leak), `common/qwen-xml-literal-parameter-close` (the XML parameter close), `common/rejected-tool-call-preview-limit` as a setting, `common/token-segmentable-caches` (`TokenSegmentableKVCache`), and a small hook protocol so `ContextCopyProposer` (`common/mtp-context-copy`) could live in oiu.

### A LaunchDaemon install

`oiu install` writes a LaunchAgent, which runs only while the user is logged in. A LaunchDaemon in launchd's system domain also runs after a logout. A test on the Mac mini (M6, 32 GB) showed that such a daemon, running as the user, gets the GPU with nobody logged in ([performance](technical/performance.md#without-a-login-session)). The user guide recommends staying logged in with a locked screen for now. Three questions are open:

- **Is it worth it?** With FileVault on, neither kind of job starts after a restart until someone logs in. So a LaunchDaemon only helps after a logout, and it needs `sudo` to install and remove.
- **Sleep.** The Mac sleeps at the login window, because sleep settings of the user's own programs stop at logout. Should `install` check `pmset` and warn, or leave sleep to the user?
- **Commands.** `status`, `unload`, `logs` and `uninstall` look in the user's `gui/UID` domain. A system job needs them to look in `system` too, and `install` would write to `/Library/LaunchDaemons`, which belongs to root.

### Loading the tokenizer and the model at the same time

The first Qwen4 request loads the tokenizer for about 0.7 s, and then the model for about 5 s ([performance](technical/performance.md#loading-and-unloading-qwen4)). Side by side, the tokenizer would add no time. Open questions: a request that is refused after rendering, for example because its prompt is too long, would then load the model for nothing, and the tokenizer could instead stay in memory after an idle unload.

### Bonjour TXT records

Clients on the network could read the version, the APIs and whether TLS is on from the Bonjour advertisement. launchd advertises the socket (`tls.bonjour`) while no daemon runs, but its `Bonjour` key only takes service names, not TXT records. A daemon that registers its own record is only visible while it runs, which hides oiu exactly when it is idle. So this waits for a way to attach TXT records to launchd's advertisement, or for a reason to accept the gap.
