`oiu` is a local model server for Apple silicon, written in Swift on mlx-swift-lm and made alongside the coding agent uio. It serves MLX models, one in memory at a time, through the OpenAI Chat Completions, OpenAI Responses and Anthropic Messages APIs, on a Unix socket and optionally over HTTPS or loopback HTTP.

These documentation files describe the application and its current state:
- `docs/README.md`: user guides for available behaviour and workflows.
- `docs/reference/README.md`: the exact HTTP API, settings, flags and log line.
- `docs/technical/README.md`: implementation, development and measurement evidence.
- `docs/plans/README.md`: plans in recommended implementation order, with the project goals and acceptance criteria.
- `docs/feature_request.md`: ideas and open questions that still need a design.

Update user guides for visible behaviour, reference pages for public contracts, and technical pages for internals. Keep unfinished work in plans. After a part of a plan has been implemented, move what it teaches into the other docs and remove that part from the plan. If the plan has been implemented in full, remove the plan file and any references to it.

Rules:
- Only use Python in `comparisons/`, where it is the reference side of comparisons with mlx-lm and `transformers`. For everything else, use the built-in tools you have access to.
- Comments explain why, for a junior reading the code months later. No change history, dates or names in comments.
- Do not commit or push unless explicitly asked.
- Never create or push a tag, or publish a release, unless explicitly asked.
- Build and test with `make`, never with `swift build` alone: it does not compile MLX's Metal shaders, and the program then fails at run time. Use `make smoke` after `make build` to verify the Release binary.
- Never log prompt or answer text, and never write it anywhere except the cache directory.
- A change that can alter the model's output (prompt rendering, prefill, cache reuse, the SSD cache, the n-gram offload) must pass the checks in `docs/technical/correctness.md`.
- New measurements go into `docs/technical/performance.md` with their setup (Mac, commits, versions). Name the machine by model and memory, such as "Mac mini (M6, 32 GB)" or "MacBook Air (M1, 8 GB)", never "the target Mac" or "this Mac". Raw output goes into `comparisons/out/`, which git ignores; the docs hold the numbers and the setup. Replace a number that is out of date instead of adding a section next to it.
- After a change in `.github/workflows/`, run `go run github.com/rhysd/actionlint/cmd/actionlint@latest .github/workflows/*.yml`.
- After every code change, run `make lint` and `make test`. Also run `make test-engine` after a change to the engine, the caches or the patches, and `make test-vendor` after a change in `patches/` or `vendor/`. `make check` runs everything and is meant for releases. Fix what they report in code you touched before reporting the work as done, and state any remaining failures with their output. `make format` fixes most lint findings.
