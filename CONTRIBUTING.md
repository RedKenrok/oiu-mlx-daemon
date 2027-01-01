# Contributing to oiu

Thank you for contributing to oiu. Please read the rules below before opening a pull request.

## Build and test

oiu runs on Apple silicon Macs with macOS 26 (Tahoe) or later and Xcode 27. The Swift compiler of Xcode 26 cannot compile the pinned mlx-swift-lm. Always build and test with `make`, never with `swift build` alone, because `swift build` does not compile MLX's Metal shaders and the binary fails at run time.

The project has no CI: every check runs on a Mac. Run `make hooks` once after cloning. Git then runs `make lint` and `make test` before each commit, or only `make check-docs` when the commit changes nothing but Markdown files. Run these checks before opening a pull request:

```sh
make format
make lint
make test
make build
make smoke
```

- Run `make docs` whenever you change CLI commands, help text or settings descriptors so the generated man page, shell completions and configuration reference stay in sync.
- Run `FUZZ_SECONDS=3 make fuzz` when changing protocol parsers, SSE parsers or tool-call parsers.
- Keep `make verify-vendor` and `make test-vendor` passing when touching patches in `patches/`.

## Correctness checks

Any change that can alter model output (prompt rendering, prefill, cache reuse, the disk cache, embeddings or MTP drafting) must pass the checks in [docs/technical/correctness.md](docs/technical/correctness.md). Put new measurements in the pull request, with the exact setup (Mac, commits and versions). When a patch causes the gain, also put the relative gain in the note next to that patch. Raw benchmark output goes in `comparisons/out/`, which git ignores.

## Privacy rule

Never log prompt text, image bytes or answer text, and never write them anywhere outside the user's cache directory.

## Documentation and spelling

- Update user guides under `docs/` for visible behaviour, `docs/reference/` for public contracts, and `docs/technical/` for internals.
- The documentation describes the current state. Do not add plans to the repository. Ideas without a design go into `docs/feature_request.md`.
- Code (identifiers, comments, messages and help text) uses American English. Documentation uses British English. Values that form a contract keep their spelling.

## Licence and Developer Certificate of Origin (DCO)

Contributions to oiu are licensed under `AGPL-3.0-or-later` (see [LICENSE](LICENSE)). Contributions under `patches/` are licensed under the MIT License (see [patches/LICENSE-MIT](patches/LICENSE-MIT)) so MLX and mlx-swift-lm can adopt them upstream without a licence change. A patch that adapts code from oMLX is licensed under the Apache License, Version 2.0 (see [patches/LICENSE-APACHE](patches/LICENSE-APACHE)), and its markdown file states its licence and attribution in its Licence section.

Every commit must carry a `Signed-off-by` trailer matching the commit author, certifying the [Developer Certificate of Origin 1.1](https://developercertificate.org/):

```text
Signed-off-by: Your Name <you@example.com>
```

Add it automatically with `git commit -s`. The maintainer checks the lines before merging, and does not merge a pull request with a commit that lacks a matching `Signed-off-by` line.
