# Development

## Build, test and lint

| Command | What it does |
|---|---|
| `make build` | Builds the Release program with `xcodebuild` into `.build/xcode/Build/Products/Release/oiu`. |
| `make docs` | Regenerates `completions/_oiu`, `completions/oiu.bash`, `man/oiu.1`, and the generated settings tables in `docs/reference/configuration.md` from `SettingDescriptor.all`. |
| `make smoke` | Runs `scripts/smoke.sh` against the Release binary to verify shaders, version, settings, offline doctor output, `/health`, `/v1/models`, `SIGTERM` shutdown, and (when `OIU_SMOKE_MODEL` or `.build/tiny-checkpoints/tiny-qwen35` is present locally) a live chat completion. |
| `make package` | Packages the Release binary, MLX `.bundle` shader resources, licences, completions and docs into `dist/oiu-VERSION-darwin-arm64.tar.gz`, `dist/oiu-VERSION-darwin-arm64.manifest.json`, `dist/SHA256SUMS` and (with `BASE_URL`) `dist/oiu.rb`, after verifying `--version --json` and `default.metallib`. |
| `make test` | Runs `make test-scripts`, then the unit tests with `xcodebuild test` (including HTTP contract tests with a fake engine, random-sequence turn cache tests, parser parity tests and speculative sampling invariance tests). They need no model. With `TEST_RUNNER_OIU_TEST_MODEL=DIR`, the [turn cache check](correctness.md#tools) runs too. Add `PATCH_SET=required` to test with only the `required` patches. |
| `make test-engine` | Generates tiny random-weight Qwen3.5 (text only, and with a vision tower), Qwen4, Mistral 5 and Gemma3 checkpoints into `.build/tiny-checkpoints/` (`scripts/make-tiny-checkpoints.sh`) and runs `PromptCacheCorrectnessTests` and `ModelSegmentTokenTests` on each without needing a downloaded model. Run this before every commit that touches the engine, the caches or the patches. |
| `make fuzz` | Runs parser fuzzing against the six parsers in Foundation-only `OIUProtocol` (`OrderedJSON.parse`, `ChatRequest.parse`, `AnthropicRequest.parse`, `ResponsesRequest.parse`, `InlineImage.parseDataURL`, and `StreamingToolCallParser`) for `FUZZ_SECONDS` seconds each (10 s by default). Uses `-sanitize=fuzzer` when supported by the toolchain and falls back to an ASan-instrumented standalone mutation driver (`scripts/fuzz/FuzzRunner.swift`) on Apple Xcode toolchains. |
| `make check-docs` | Checks every relative Markdown file link in `README.md`, `docs/`, and `patches/` (`scripts/check-docs-links.sh`). |
| `make check` | Runs the full local verification suite: `lint`, `check-docs`, `verify-vendor`, `test`, `test-engine`, `test-vendor`, `build`, `smoke`, and 3-second parser fuzzing. |
| `make test-scripts` | Checks the patch script and the script for the disk cache keys on throwaway fixtures, and that `patches/mlx-swift-lm/model-files` is right. |
| `make test-vendor` | Runs the tests of the patched mlx-swift-lm that guard oiu's patches (`scripts/test-vendor.sh --patched-mlx`), linked to the patched `vendor/mlx-swift`, the MLX that oiu ships. It fails when a selected test did not run. Without `--patched-mlx`, the script links upstream mlx-swift instead, to check that the patches still work there. |
| `make hooks` | Turns on the Git hook in `.githooks/pre-commit`, which runs `make lint` and `make test` before each commit. A commit of only Markdown files gets `make check-docs` instead. |
| `make publish` | Checks, builds and publishes a release (see [releases](#releases)). |
| `make publish-tap` | Repeats only the Homebrew tap update of a published release. |
| `make vendor` | Checks out the submodules and applies the patches (see [dependencies](#dependencies)). |
| `make verify-vendor` | Checks, without changing anything, that each submodule is at its pinned commit and holds exactly its commit plus its patches. |
| `make lint` | Checks the Swift sources with `swift-format` and the rules in `.swift-format`. |
| `make format` | Rewrites the Swift sources in place to fix most lint findings. |

The `Makefile` uses `xcodebuild` everywhere, because `swift build` does not compile MLX's Metal shaders. The program finds the shaders next to itself, so move the whole `Release` folder, not only the program.

Since Xcode 26 the Metal compiler is a separate download. Install it once with `xcodebuild -downloadComponent MetalToolchain`. `make build`, `make test` and `make test-vendor` check for it first and stop with that command when it is missing.

### Which tests to run

| Change | Run |
|---|---|
| Any code | `make lint` and `make test` |
| The engine, the caches or the patches | `make test-engine` too |
| `patches/` or `vendor/` | `make test-vendor` too |
| A release | Nothing by hand: `make publish` runs `make check` |

- **The tests build MLX's C++ code with optimisation.** They are Debug builds, so MLX checks its memory bookkeeping on every operation (`CommandEncoder::verify_graph`). Without optimisation, those checks take most of the time. `GCC_OPTIMIZATION_LEVEL=2` keeps the checks and makes the model-backed tests 4 to 7 times faster.
- **`make test` and `make test-engine` must use the same build settings.** They share `.build/xcode-tests`. With different settings, Xcode compiles all of MLX again each time they take turns.
- **Release builds and tests have separate build folders,** `.build/xcode` and `.build/xcode-tests`. In one folder, they make each other compile most Swift code again each time they take turns. On the Mac mini (M6, 32 GB), a Release build after the tests takes 5 s with two folders and 80 s with one. The second folder takes 2.9 GB.
- **Only the target `CLaunch` gets the build metadata,** such as the Git revision. The revision changes with every commit, and each change compiles every C and C++ file again that sees it. A Release build after a new commit takes 13 s this way, and 133 s when all targets get the metadata.
- **A test that cannot run must show up as skipped.** Put the reason in an `.enabled(if:)` condition, as `PromptCacheCorrectnessTests` does with `TestCheckpoint`. A test that returns early counts as passed.
- **Tests never write `Qwen4PromptKernels.enabled`.** It belongs to the whole process, and Swift Testing runs suites in parallel. Use `Qwen4PromptKernels.withEnabled`, which only changes the current task.

## Releases

A release is made on a Mac, with one command on a clean and pushed `main`:

```sh
make publish VERSION=0.1.0
```

There is no CI, because the GPU and timing tests need a real Mac. `scripts/publish.sh` works in this order, so nothing reaches GitHub before every check has passed:

1. It checks the version, the branch, the working tree, the tag and the write access to GitHub. The version is `X.Y.Z`, or `X.Y.Z-rc.N` for a prerelease.
2. It runs `make check` and `make package` with the version and the full commit ID, so the archive holds the program that passed the checks.
3. It runs `brew audit --strict` on the formula. It then installs and tests a copy of the formula that points to the local archive. The copy is called `oiu-release-check`, is not linked, and is removed again, so an installed oiu stays as it is.
4. It writes the notes with `scripts/release-notes.sh`, and creates the tag and the GitHub release together. The release holds the archive, its manifest, `SHA256SUMS` and `oiu.rb`.
5. `scripts/publish-tap.sh` commits the formula to `RedKenrok/homebrew-tap`. A final version updates `oiu` and `oiu-rc`. A prerelease updates only `oiu-rc`, which people install by choice. `oiu-rc` never moves to an older version, so a patch release leaves testers of a later candidate alone.

After a failure in steps 1 to 4, fix the cause and run the same command again. If only step 5 failed, run `make publish-tap VERSION=X.Y.Z`. Never move or delete the tag of a published final release: publish a new patch version instead.

The release needs Homebrew, `jq` and the GitHub CLI, signed in with write access to both repositories. Release binaries are not signed with an Apple Developer ID and have no build attestation (a proof from GitHub of where a file was built). The Homebrew formula installs `oiu` and every `*.bundle` folder together in `libexec` and exposes `bin/oiu` via `bin.write_exec_script`, so MLX always locates `mlx-swift_Cmlx.bundle` next to the executed binary.

Nothing proposes dependency updates automatically. Check the Swift packages by hand before a release. mlx-swift and mlx-swift-lm move only through the [vendor routine](#routine-for-updating-a-vendor-submodule-or-patch).

## Source layout

- `Sources/oiu/`: the lightweight command-line entry point (zero MLX or Metal linkage; dispatches `serve` and `calibrate` to sibling `oiud`).
- `Sources/oiud/`: the MLX-linked daemon entry point for `serve` and `calibrate`.
- `Sources/CLaunch/`: C bridge for `launch_activate_socket` and compile-time version strings.
- `Sources/CMLXConfiguration/`: C++ bridge to MLX's run-time settings.
- `Sources/OIUProtocol/`: Foundation-only request/response parsers and wire types (zero external dependencies).
- `Sources/OIUConfig/`: configuration loading, settings editing, model catalog, daemon state and logging.
- `Sources/OIUNetwork/`: SwiftNIO Unix-socket probes, streaming `oiu bench` timing, and TLS context validation (no MLX).
- `Sources/OIUPrompt/`: chat template rendering, prompt segmentation, offline `tiktoken` derivation and pure-Swift image geometry (no MLX).
- `Sources/OIUEngine/`: the engine actor, MLX process settings, memory governor, model host, turn cache, disk cache, calibration and pressure monitoring (the only library target that imports MLX).
- `Sources/OIUServer/`: SwiftNIO HTTP/TLS server, request coordinator, scheduler, idle monitor and launchd socket activation.
- `Sources/OIUCommands/`: CLI subcommands, `oiu remote` certificate management and LaunchAgent installation.
- `Tests/`: one Swift Testing target per library (`OIUProtocolTests`, `OIUConfigTests`, `OIUPromptTests`, `OIUEngineTests`, `OIUServerTests` and `OIUCommandsTests`).
- `Tests/Fixtures/`: made-up uio requests and tool-call cases, shared by the tests and the comparisons.
- `comparisons/`: tools that compare oiu with mlx-lm, `transformers` and oMLX, separate from the daemon.
- `.agents/skills/`: step-by-step procedures for coding agents. `.claude/skills` is a symlink to it.

## Dependencies

mlx-swift-lm is a git submodule in `vendor/mlx-swift-lm`, pinned to a commit on upstream `ml-explore/mlx-swift-lm` `main`, so a change in the library never arrives by accident. `Package.swift` uses it as a local package. The file `patches/mlx-swift-lm/series` lists the patches in order. Each one is in the set `required` (changes oiu needs to compile and run) or `speed` (optional speed patches and fused prompt kernels, with every Qwen4 prompt kernel in its own file behind `Qwen4PromptKernels` runtime switches). `make build` and `make test` first run `make vendor`, which checks out the submodule when it is missing and applies the series via `scripts/apply-vendor-patches.sh`. Running `make PATCH_SET=required test` applies only the `required` patches and passes `-DOIU_REQUIRED_PATCHES_ONLY`, proving oiu still compiles and passes tests even if a speed kernel waits on a rebase. Each tree keeps a stamp in `.oiu-patches` with its commit, a checksum of the patch series, and a checksum of every patched file. Every series is rehearsed in a temporary worktree before any tree changes. The [patches README](../../patches/README.md) explains the folders, and [mlx-swift-lm](mlx-swift-lm.md) explains the pin history.

mlx-swift is a submodule in `vendor/mlx-swift`, pinned to the release that mlx-swift-lm requires, with its own submodules MLX and mlx-c. `Package.swift` overrides mlx-swift as a local package. SwiftPM prints a `Conflicting identity for mlx-swift` warning because `vendor/mlx-swift-lm/Package.swift` references `github.com/ml-explore/mlx-swift` by URL while `oiu` references `vendor/mlx-swift` locally; watch this warning on every Xcode update in case SwiftPM escalates it to an error. The patches in `patches/mlx-swift/` apply in `vendor/mlx-swift`, and those in `patches/mlx/` in `vendor/mlx-swift/Source/Cmlx/mlx`, each with their own `.oiu-patches` stamp. mlx-swift compiles a generated copy of MLX's kernel text, so a kernel change in `patches/mlx/` needs a partner in `patches/mlx-swift/`. The vendor commits and patch hashes are compiled into `oiu --version --json`, the startup log banner and the release manifest.

`make build` also compiles in one checksum per model family, for `DiskCache.fingerprint`. `scripts/model-code-keys.sh` makes them from the stamps and from `patches/mlx-swift-lm/model-files`, which lists the source files that only some families use. Add a source file there when only one family uses it. A file without a line counts for every family. `scripts/model-code-keys.sh --check` runs in `make test` and refuses a list that is too narrow. `make test` builds without the checksums, and the fingerprint then says `unknown`.

### Routine for updating a vendor submodule or patch

1. Never edit `vendor/mlx-swift-lm` or `vendor/mlx-swift/Source/Cmlx/mlx` in place without regenerating the patch, because `scripts/apply-vendor-patches.sh` refuses to overwrite unexpected local changes.
2. Check whether the target `mlx-swift-lm` commit requires a newer `mlx-swift` version in `vendor/mlx-swift-lm/Package.swift`, and move `vendor/mlx-swift` (and its nested submodules) first if needed.
3. Open a detached temporary worktree at the target commit: `tmp=$(mktemp -d /tmp/vendor-patch.XXXXXX) && git -C vendor/mlx-swift-lm worktree add --detach "$tmp" <commit>`.
4. Rebase the `required` patches of `patches/mlx-swift-lm/series` first, one patch per commit in the temporary worktree, dropping anything upstream now provides. Stage new files with `git add -N` and export each patch with `git diff > "$REPO/patches/mlx-swift-lm/FAMILY/NAME.patch"`. `FAMILY` is the folder of a model family, or `common`. Add a line for a new patch to `series`, below the patches it needs. Put new code and tests in files of their own, and check with `scripts/patch-dependencies.sh` that no patch depends on the text of another without a reason.
5. Remove the temporary worktree (`git -C vendor/mlx-swift-lm worktree remove --force "$tmp"`), run `make PATCH_SET=required test`, and confirm the required set builds and passes tests on its own.
6. Repeat in a fresh temporary worktree for the `speed` patches on top of the `required` ones, keeping each prompt kernel in its own file.
7. Update each changed patch's paired `.md` note.
8. Run `make vendor`, `make verify-vendor`, `make test-vendor`, `make test`, `make build`, and `make smoke`. Run `TEST_RUNNER_OIU_TEST_MODEL=<dir> make test` when any change can alter model output.

To run mlx-swift-lm's own tests on a patched clone directly, run `xcodebuild test -scheme mlx-swift-lm-Package -destination platform=macOS -skipPackagePluginValidation -skipMacroValidation -only-testing:MLXLMTests/Qwen4MoETests`. Swift Testing functions outside a suite need their full name with argument labels, such as `-only-testing:MLXLMTests/testStoppingEarlyLeavesTheTimelineAtWhatWasEmitted(stopAfter:)`. A selector that matches nothing is ignored without a warning, which is why `scripts/test-vendor.sh` checks the result bundle. A copy of the project without `.git` keeps the patched files and trusts `.oiu-patches`.

## Comparison tools

`comparisons/` compares oiu with Python mlx-lm, `transformers` and oMLX. It is not part of the daemon. [Correctness checks](correctness.md#tools) explains the scripts that compare answers, and these measure speed:

- `readme-bench.sh MODEL oiu|oiu-baseline|omlx [RUNS]` measures decode, the second turn of an agent session, a cold prompt of about 21,000 tokens and the footprint after each request. With `MEASURE=context`, it finds the longest prompt that gets an answer instead. It starts a fresh server for each run and writes JSON lines to `comparisons/out/readme-bench/`. For oMLX it starts a temporary server with a random API key, gives the model only the settings of `OMLX_MODEL_SETTINGS` (by default INT8 prefill off) and not the ones that the user saved, gives it an empty prompt cache, and restores oMLX's settings at the end. `SERVER_LOG_FILE` keeps the log lines about memory and experts. `oiu-baseline` needs `make PATCH_SET=required build` first, and `make vendor` afterwards puts the full patch set back.
- `readme-table.sh all|speed|answers|context|table` measures the comparison in the README, and prints that section. It holds the settings of every row. `speed` runs `readme-bench.sh` for each row. `answers` counts how often the optimised settings put the same token first as the default settings. `context` finds the longest prompt that gets an answer. `all` builds both programs, runs everything and writes the section to `comparisons/out/readme-table/table.md`. Run it on a Mac that runs nothing else.
- `load-bench.sh MODEL [RUNS]` measures the first request after a start and after an unload, and the footprint around them. To compare two builds, set `OIU_BINARY` for each, and the same `CACHE_DIRECTORY` for both. The first run of a build takes several seconds longer, so leave it out.
- `source-prompt.sh OFFSET CHARACTERS MAX_TOKENS` writes a chat request with a slice of MLX's C++ source text. About 3,400 characters give 1,000 Qwen4 tokens. The same offset gives the same text, until MLX is updated.
- `alternate-conversations.sh MODEL MAX_TOKENS [CONVERSATIONS] [TURNS]` lets long conversations take turns on one oiu server. It prints the time to the first token of every turn, and the log lines about prompts that left memory.
- `expert-cache.swift EXPERTS LAYERS PICKS DIRECTORY NAME...` replays recorded expert picks against a simulated expert memory, without a model. The start of the file describes the format of a recording. No tool in the repository writes recordings: a temporary change to the router of the model has to do that. Compile it with `swiftc -O`, and expect about 6 minutes for 43,000 tokens of Qwen4.
- `stream-time.sh BODY TARGET` sends one streamed request to oiu (`unix:SOCKET`) or to an oMLX URL. It prints the token counts, the prefill time and the decode speed, from curl's own timestamps, so both servers are measured in the same way.
- `engine/` is the Swift program `oiu-compare`, a package of its own. Its commands `render`, `sequence` and `logits` write what mlx-swift-lm renders and predicts. `logits --backed-gb 16 --expert-memory-mb 4540` reads the experts of Qwen4 from the SSD, as `expert_memory` does. Its command `products` times every dense product of some layers (`--layers 0,3 --rows 512,2048`) and reads only their tensors. `ssd-read` times random reads of a file past the file cache (`--file PATH --block-kb 1770`), `gpu-wait` times what a wait for the GPU after each step costs, and `event-wait` compares that with Metal shared events. `cache-attention` times the attention of short steps over a long cache, with 16 and with 8 bits (`--heads 32 --key-heads 2 --head-dim 128 --tokens 30000,120000 --steps 1,8`), and needs no model. It uses the patched submodules, so run `make vendor` first and build it with `xcodebuild`:

```sh
cd comparisons/engine
xcodebuild build -scheme oiu-compare -configuration Release -destination platform=macOS -derivedDataPath .build/xcode -skipPackagePluginValidation -skipMacroValidation
```

Its `logits` and `sequence` commands take `--factory vlm` for a model that only MLXVLM has, such as Muse Glimmer.

To see what fewer bits in the cache do to the predictions, `logits` takes `--kv-bits 8`, or `--rounded-bits 4` for a size that has no kernel yet (with `--rotate yes`, it rotates each row first). `--sixteen-bit-layers last` keeps some layers in 16 bits.

`sequence` and `logits` load the tokenizer with swift-transformers, which needs a `tokenizer.json` and a known `tokenizer_class`. The Qwen4 checkpoint has neither. Give them a folder with a copy of the checkpoint (`cp -c` makes an APFS clone, which takes no space), the `tokenizer.json` that oiu writes to `tokenizers/` in its cache directory, and `"tokenizer_class": "PreTrainedTokenizer"` in `tokenizer_config.json`.

For a quick measurement of a running daemon, use `oiu bench`.

### Rules for a measurement

- **Run only one program that loads a model at a time.** Two Qwen4 servers do not fit in 32 GB, and an overlap crashed the Mac once. oMLX renames its process to `omlx-server`, so stop it by the process ID that `lsof -ti tcp:PORT` gives, and wait until that process has exited.
- **Measure memory as `phys_footprint`** (`footprint -p PID`, or the "Memory" column of Activity Monitor). The resident size also counts the pages of the n-gram table, which macOS can drop at any time. Watch swap with `sysctl vm.swapusage`.
- **Use a new offset for each prompt,** because the turn cache answers a repeated prompt from memory.
- **Record the Mac, the commits and the versions** with the numbers, and put the full results in the pull request. Raw output stays in `comparisons/out/`.

### Finding where a decode step goes

- `xcrun xctrace record --template 'Metal System Trace' --attach PID --time-limit 3s` records the GPU. Export the `metal-gpu-intervals` table with `xctrace export`. The busy share and the gaps between intervals show whether the GPU waits.
- `sample PID 3` shows where the generation thread spends its time. Time in `Scheduler::wait_for_capacity` means that MLX is over its memory limit or has 10 command buffers in flight. Compare `Memory.activeMemory` with `Memory.memoryLimit` to tell which.
- To time each round, a temporary line at the start of `speculateRound` in `MTPSpeculativeTokenIterator` can print the width and the kept drafts of the round before it, and its time. It prints counts only, never tokens. Remove it before a commit.
