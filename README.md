# oiu

oiu is a local model server for Apple silicon Macs. It serves one MLX checkpoint or a directory of checkpoints through the OpenAI Chat Completions API, the OpenAI Responses API and the Anthropic Messages API, over a Unix socket on the same Mac or over HTTPS from another Mac. When nobody uses the model, launchd keeps the socket open and the daemon exits, giving all of the model's memory back to macOS. oiu was created alongside [uio](https://github.com/RedKenrok/uio-coding-agent) and can be used with it as a coding-agent harness, or with any OpenAI-compatible or Anthropic-compatible client.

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

## Learn more

- [User guides](docs/README.md) cover directory mode, commands, on-demand running, and remote access.
- [Reference](docs/reference/README.md) covers the exact HTTP API, settings, CLI flags, and log line format.
- [Technical documentation](docs/technical/README.md) covers architecture, memory management, correctness checks, development, and measurements, including [building from source](docs/technical/development.md).
- [Patches](patches/README.md) documents every change applied to mlx-swift-lm and MLX.
- [Plans](docs/plans/README.md) and [feature requests](docs/feature_request.md) describe future work.
- [Privacy](docs/privacy.md) explains what stays on disk and what never reaches the logs.
- [Security policy](SECURITY.md) explains how to report a vulnerability privately.

## Licence

Copyright (C) 2026 Ron Dekker \<rondekker.nl\>

oiu is free software under the [GNU Affero General Public License](LICENSE), version 3 or (at your option) any later version (`AGPL-3.0-or-later`). [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) holds the licences of the libraries built into oiu; regenerate it with `sh scripts/notices.sh` after a dependency changes.

Running oiu creates no obligation for the programs that call it or for the model's answers. The licence obligations apply when you distribute oiu, or when you change oiu and offer it to others over a network.

The patches in [`patches/`](patches/) and their markdown files are an exception. Most use the [MIT License](patches/LICENSE-MIT), the same licence as MLX and mlx-swift-lm, so the projects can take them upstream without a licence change. A patch that adapts code from oMLX uses oMLX's [Apache License, Version 2.0](patches/LICENSE-APACHE) instead. Each patch's markdown file names its licence and any third-party attribution. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
