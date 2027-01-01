`oiu` is a local model server for Apple silicon, written in Swift on mlx-swift-lm and made alongside the coding agent uio. It serves MLX models, one in memory at a time, through the OpenAI Chat Completions, OpenAI Responses and Anthropic Messages APIs, on a Unix socket and optionally over HTTPS or loopback HTTP.

These documentation files describe the application and its current state:
- `docs/README.md`: user guides for available behaviour and workflows.
- `docs/reference/README.md`: the exact HTTP API, settings, flags and log line.
- `docs/technical/README.md`: implementation, development, correctness checks and advice on performance.
- `docs/feature_request.md`: ideas and open questions that still need a design.

Update user guides for visible behaviour, reference pages for public contracts, and technical pages for internals. Plans for unfinished work live outside this repository, because they would differ per branch. Do not add plan files, and do not refer to plans in code or documentation. When a part of a plan is finished, move what it teaches into these docs.

Rules:
- Work on a branch from `origin/main` after `git fetch`, and open a pull request. Do not push to `main` unless explicitly asked. The maintainer merges. Sign off every commit with `git commit -s`. Use the `stacked-prs` skill when a pull request builds on another one, or has a conflict.
- Run only one program that loads a model at a time: oiu, oMLX, mlx-lm or a test with a real checkpoint. Two of them can fill the memory and crash the Mac. Stop a program by its process ID, and wait until that process has exited. Use the `benchmark` skill for measurements.
- Other work can share the Mac. Ask before a heavy model run when another agent or a heavy job may be active. When the user says that the Mac is free, start at once, and do not add waiting logic or time limits to the script.
- Only use Python in `comparisons/`, where it is the reference side of comparisons with mlx-lm and `transformers`. For everything else, use the built-in tools you have access to.
- Never create or push a tag, or publish a release, unless explicitly asked.
- Build and test with `make`, never with `swift build` alone: it does not compile MLX's Metal shaders, and the program then fails at run time. Use `make smoke` after `make build` to verify the Release binary.
- Never log prompt or answer text, and never write it anywhere except the cache directory.
- A change that can alter the model's output (prompt rendering, prefill, cache reuse, the disk cache, the n-gram offload) must pass the checks in `docs/technical/correctness.md`.
- Each fact about speed or memory has one place. The full results of an experiment go into its pull request. The relative gain of a patch goes into the note next to the patch. What a setting gains and costs goes into its section of `docs/reference/configuration.md`, also in relative terms. The table in `README.md` holds the only absolute speeds, and changes only when all of it is measured again with `comparisons/readme-table.sh`. `docs/technical/performance.md` says which settings to choose, and changes only when that advice does. Name a machine by model and memory, such as "Mac mini (M6, 32 GB)" or "MacBook Air (M1, 8 GB)", never "the target Mac" or "this Mac". Raw output goes into `comparisons/out/`, which git ignores.
- After a mistake that can happen again in other work, add its rule to "Lessons from mistakes" in the skill that an agent reads before that work. When a script or a test can catch the mistake, build that instead.
- Releases are made on a Mac with `make publish`, as `docs/technical/development.md` describes. GitHub runs no checks.
- After every code change, run `make lint` and `make test`. Also run `make test-engine` after a change to the engine, the caches or the patches, and `make test-vendor` after a change in `patches/` or `vendor/`. `make check` runs everything: run it once per pull request, before you push, and before a long measurement. The `testing` skill says what to run at which moment, also after a rebase. Fix what they report in code you touched before reporting the work as done, and state any remaining failures with their output. `make format` fixes most lint findings.
