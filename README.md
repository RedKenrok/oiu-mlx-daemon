# oiu

oiu is a local model server for Apple silicon Macs. It serves one MLX checkpoint or a directory of checkpoints through the OpenAI Chat Completions, Completions and Responses APIs and the Anthropic Messages API, over a Unix socket on the same Mac or over HTTPS from another Mac. When nobody uses the model, launchd keeps the socket open and the daemon exits, giving all of the model's memory back to macOS. oiu was created alongside [uio](https://github.com/RedKenrok/uio-coding-agent) and can be used with it as a coding-agent harness, or with any OpenAI-compatible or Anthropic-compatible client.

It is built on [mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm) and includes prompt caching in memory and on SSD. Through [patches](patches/README.md) applied to mlx-swift-lm and MLX, it also adds file-backed sharded lookup tables for large checkpoints, multi-token prediction (MTP) drafting across turns with wide verification and context copying, and custom Metal kernels for faster prefill and decoding.

## Get started

Install oiu with Homebrew on macOS 26 (Tahoe) or newer (Apple silicon only) and serve a local MLX checkpoint directory:

```sh
brew tap RedKenrok/tap
brew trust --formula RedKenrok/tap/oiu
brew install RedKenrok/tap/oiu
oiu serve --models-directory ~/Models
```

To run on demand with launchd so the daemon starts on the first request and exits when idle:

```sh
oiu install --models-directory ~/Models
oiu status
```

All inference runs locally on your Mac. The Unix socket uses mode `0600` inside a `0700` directory, and oiu never logs prompt or answer text. See [privacy](docs/privacy.md) for what is stored on disk.

- [Getting started](docs/getting-started.md) walks through building from source, settings, on-demand installation, and connecting clients such as uio.
- [Remote access](docs/remote-access.md) explains how to serve over HTTPS with an API key to another Mac.

## Performance

Each cell holds two runs on the Mac mini (M6, 32 GB) at temperature 0. Higher is better for decode and prefill, lower is better for the agent turn and memory:

| Model | Program | Decode: story (tok/s) | Decode: paragraph (tok/s) | Decode: edit (tok/s) | Prefill, about 21,000 tokens (tok/s) | Agent turn (s) | Memory |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B-oQ4e-mtp | oiu | 54.5 / 56.5 | 57.9 / 61.3 | 109.7 / 109.5 | 1,586 / 1,581 | 0.76 / 0.88 | 22 GB |
| | oiu without speed patches | 56.0 / 55.8 | 52.1 / 53.6 | 62.3 / 62.1 | 1,155 / 1,162 | 1.10 / 1.07 | 22 GB |
| | oMLX | 57.4 / 57.1 | 57.9 / 58.0 | 100.2 / 103.2 | 1,640 / 1,625 | 0.99 / 1.00 | 23 GB |
| Qwen3.8-27B-OptiQ-4bit | oiu | 12.7 / 12.7 | 13.9 / 14.1 | 44.0 / 44.1 | 248 / 249 | 4.74 / 4.80 | 21 GB |
| | oiu without speed patches | 12.0 / 12.0 | 12.2 / 12.2 | 13.6 / 13.6 | 245 / 246 | 4.98 / 4.95 | 21 to 22 GB |
| | oMLX | 8.1 / 8.1 | 8.0 / 8.0 | 8.0 / 7.9 | 283 / 278 | 4.20 / 4.22 | 22 GB |

- **Where oiu is ahead.** Qwen3.8 decodes 1.6 to 5.5 times as fast. On Qwen4, file edits are 6 to 10% faster and agent turns 11 to 24% shorter. oMLX does not load the draft head of this Qwen3.8 checkpoint.
- **Where oMLX is ahead.** It reads long prompts faster on both models, and agent turns on Qwen3.8.
- **Settings.** Both programs use their default model settings, except that INT8 prefill is off in oMLX.
[Performance](docs/technical/performance.md#comparison-table-for-the-readme) has the setup and more measurements.

## Learn more

- [User guides](docs/README.md) cover directory mode, commands, on-demand running, and remote access.
- [Reference](docs/reference/README.md) covers the exact HTTP API, settings, CLI flags, and log line format.
- [Technical documentation](docs/technical/README.md) covers architecture, memory management, correctness checks, development, and measurements, including [building from source](docs/technical/development.md).
- [Patches](patches/README.md) documents every change applied to mlx-swift-lm and MLX.
- [Feature requests](docs/feature_request.md) describe ideas for future work.
- [Privacy](docs/privacy.md) explains what stays on disk and what never reaches the logs.
- [Security policy](SECURITY.md) explains how to report a vulnerability privately.

## Licence

Copyright (C) 2026 Ron Dekker \<rondekker.nl\>

oiu is free software under the [GNU Affero General Public License](LICENSE), version 3 or (at your option) any later version (`AGPL-3.0-or-later`). [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) holds the licences of the libraries built into oiu; regenerate it with `sh scripts/notices.sh` after a dependency changes.

Running oiu creates no obligation for the programs that call it or for the model's answers. The licence obligations apply when you distribute oiu, or when you change oiu and offer it to others over a network.

The patches in [`patches/`](patches/) and their markdown files are an exception. Most use the [MIT License](patches/LICENSE-MIT), the same licence as MLX and mlx-swift-lm, so the projects can take them upstream without a licence change. A patch that adapts code from oMLX uses oMLX's [Apache License, Version 2.0](patches/LICENSE-APACHE) instead. Each patch's markdown file names its licence and any third-party attribution. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
