# oiu

oiu is a local model server for Apple silicon Macs. It serves one MLX checkpoint or a directory of checkpoints through the OpenAI Chat Completions, Completions and Responses APIs and the Anthropic Messages API, over a Unix socket on the same Mac or over HTTPS from another Mac. When nobody uses the model, launchd keeps the socket open and the daemon exits, giving all of the model's memory back to macOS. oiu was created alongside [uio](https://github.com/RedKenrok/uio-coding-agent) and can be used with it as a coding-agent harness, or with any OpenAI-compatible or Anthropic-compatible client.

It is built on [mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm) and includes prompt caching in memory and on disk. Through [patches](patches/README.md) applied to mlx-swift-lm and MLX, it also adds file-backed sharded lookup tables for large checkpoints, multi-token prediction (MTP) drafting across turns with wide verification and context copying, and custom Metal kernels for faster prefill and decoding.

## Get started

Install oiu with Homebrew on macOS 26 (Tahoe) or newer (Apple silicon only). Also install `hf`, the command-line tool of Hugging Face that downloads models:

```sh
brew tap RedKenrok/tap
brew trust --formula RedKenrok/tap/oiu
brew install RedKenrok/tap/oiu
brew install hf
```

Then download a model and start the server. This model is a download of about 4 GB:

```sh
hf download mlx-community/Qwen3.5-4B-OptiQ-4bit
oiu serve
```

oiu serves every supported MLX model in the Hugging Face cache, the folder where `hf download` puts models. It needs no settings for this, and a later download appears without a restart. `oiu models` lists the models. Your models can also be [in another folder](docs/getting-started.md#use-a-folder-of-your-own).

To run on demand with launchd so the daemon starts on the first request and exits when idle:

```sh
oiu install
oiu status
```

All inference runs locally on your Mac. The Unix socket uses mode `0600` inside a `0700` directory, and oiu never logs prompt or answer text. See [privacy](docs/privacy.md) for what is stored on disk.

- [Getting started](docs/getting-started.md) walks through building from source, settings, on-demand installation, and connecting clients such as uio.
- [Remote access](docs/remote-access.md) explains how to serve over HTTPS with an API key to another Mac.

## Performance

Measured on a Mac mini (M6, 32 GB) at temperature 0, and tps means tokens per second. The rows of oiu and oMLX without a note use settings that match as closely as possible: the same checkpoint, prompts read in 16 bits, a 16-bit cache, and the same way of drafting (guessing several tokens ahead). In oiu, the 16-bit cache of Qwen4 and Muse Glimmer and the draft model of Muse Glimmer are set by hand. On this Mac, the default for both is an 8-bit cache. One difference remains: oiu also drafts by copying repeated text from the conversation, which helps with file edits. The long prompt has 31,600 to 35,000 tokens, depending on the model, and each speed is the mean of two runs.

**Qwen4-35B-A3B** (mixture of experts, fits in memory, drafts with its own MTP head)

| Program | Answer | File edit | Prompt of 32k tokens | Next agent turn | Max. context | Memory |
|---|---|---|---|---|---|---|
| oiu | 56.2 tps | 109.7 tps | 23.1s | 0.90s | ≈126k tokens | 21GB to 23GB |
| oiu, optimised <sup>[1]</sup> | 54.6 tps | 107.5 tps | 18.7s | 0.80s | ≈173k tokens | 21GB to 22GB |
| oMLX | 50.7 tps | 109.1 tps | 22.7s | 0.97s | ≈71k tokens | 22GB to 24GB |
| oMLX, optimised <sup>[2]</sup> | 48.6 tps | 103.6 tps | 20.1s | 0.91s | ≈79k tokens | 22GB to 24GB |

**Muse Glimmer 1.5 30B** (dense, fits in memory, drafts with Meta's draft model)

| Program | Answer | File edit | Prompt of 32k tokens | Next agent turn | Max. context | Memory |
|---|---|---|---|---|---|---|
| oiu | 26.2 tps | 60.6 tps | 107.7s | 4.69s | ≥262k tokens | 18GB to 20GB |
| oiu, optimised <sup>[1]</sup> | 27.1 tps | 58.8 tps | 82.3s | 3.58s | ≥262k tokens | 18GB to 20GB |
| oMLX | 15.5 tps | 57.0 tps | 123.6s | 4.29s | ≥262k tokens | 20GB |
| oMLX, optimised <sup>[2]</sup> | 21.1 tps | 55.5 tps | 73.5s | 2.82s | ≥262k tokens | 21GB to 22GB |

**Mistral 5 Nano 95B** (mixture of experts, larger than the memory, draft head off)

| Program | Answer | File edit | Prompt of 32k tokens | Next agent turn | Max. context | Memory |
|---|---|---|---|---|---|---|
| oiu | 17.0 tps | 21.9 tps | 59.8s | 4.43s | ≈159k tokens | 17GB to 23GB |
| oMLX | 15.6 tps | 14.6 tps | 93.6s | 4.53s | ≥267k tokens | 22GB |

Not all experts of Mistral 5 Nano fit in memory, so both programs read the others from the SSD. In oMLX, the share in memory is a setting, here 35%, and oMLX only frees some of it while it reads a prompt. In oiu, the share changes by itself (26% to 39% in these runs): oiu keeps as many experts as fit, frees some to read a long prompt in fewer steps, and takes them back after the answer. So its memory changes too.

<sup>[1]</sup> Reads prompts in 8 bits (`prefill_bits = 8`), and stores the conversation in 8 bits (`kv_bits = 8`). This changes the answers of oiu a little. To show how much, oiu reads the same text twice, with the settings of its two rows, and the list counts at how many places it expects another next token. These numbers do not compare oiu with oMLX, and do not say which token is better:

- **Qwen4** expects another token at 8 of 512 places. Part of that is rounding: when only the length of the prompt steps changes, it is 6 of 512.
- **Muse Glimmer** expects another token at 3 of 512 places. Part of that is rounding: when only the length of the prompt steps changes, it is 2 of 512.

<sup>[2]</sup> The same two choices in oMLX: `a8_prefill_enabled`, and `turboquant_kv_enabled` with the scheme `affine8` and 8 bits. oMLX keeps the last layer of the cache in 16 bits. How much its answers change was not measured.

- **Where oiu is ahead.** With matching settings, it writes answers faster on all three models, most of all on Muse Glimmer (1.7 times as fast). Qwen4 fits a context of about 1.8 times the length, and Mistral 5 Nano writes file edits 1.5 times as fast and reads the long prompt in 36% less time.
- **Where oMLX is ahead.** Agent turns on Muse Glimmer start sooner, and with the optimised settings it also reads the long prompt faster there. Mistral 5 Nano fits a much longer context.
- **One speed is uncertain.** The two answers of Muse Glimmer in the optimised row of oMLX ran at 16.7 and 25.6 tps, so their mean says little.

[Performance](docs/technical/performance.md) has the setup, and says which settings suit which model.

## Learn more

- [User guides](docs/README.md) cover serving several models, commands, on-demand running, and remote access.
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
