# Patches

oiu keeps its changes to its dependencies as patch files. `make` applies them to the submodules in `vendor/` before every build. Each patch has a markdown file with the same name that explains what it changes, why, how it was checked, and what it gained.

## Licence

The patches and their markdown files do not use the AGPL of the rest of oiu. This folder holds both licences, and every patch's markdown file ends with a Licence section that links to the licence for that patch and its note:

- [MIT License](LICENSE-MIT): used by every patch that is not based on oMLX. MLX and mlx-swift-lm use the MIT License, so their maintainers can merge these patches without a licence change.
- [Apache License, Version 2.0](LICENSE-APACHE): used by patches that adapt code from oMLX, which uses the Apache License, Version 2.0. Each such patch's markdown file holds the oMLX attribution, and the modified Swift files carry the same copyright and modification notice.

## Layout

There is one folder per patched source tree. `mlx-swift-lm/` splits its patches into two ordered folders so oiu can build and pass tests with `required/` alone (`make PATCH_SET=required test`) as a clean no-speed-patches baseline:

| Folder | Source tree | Purpose |
|---|---|---|
| `mlx-swift-lm/required/` | `vendor/mlx-swift-lm` (`ml-explore/mlx-swift-lm` `main` `0566fdf`) | Features and bug fixes oiu needs to compile, fit, and serve accurately (`PATCH_SET=required`). Generic library patches come first, followed by model-specific patches. |
| `mlx-swift-lm/speed/` | `vendor/mlx-swift-lm` (`ml-explore/mlx-swift-lm` `main` `0566fdf`) | Optional speed patches: multi-model MTP wide verify and context copy first, then Qwen4 decode, lookahead, and per-file prompt kernels (`PATCH_SET=all`, the default). |
| `mlx-swift/` | `vendor/mlx-swift` (0.33.1) | The generated kernel text that belongs to a kernel change in `mlx/`. |
| `mlx/` | `vendor/mlx-swift/Source/Cmlx/mlx` (`cfc675e9`) | MLX C++ fixes for file-backed tables and out-of-memory safety, and upstream's INT8 products. |

A patch may depend on earlier patches in the same series, so `scripts/apply-vendor-patches.sh` applies `required/` in order and then `speed/` in order. When the series changes, `make` resets the tree and applies every patch again. [Development](../docs/technical/development.md#dependencies) explains how to update and rebase patches.

## mlx-swift-lm/required

| Patch | Licence | What it does |
|---|---|---|
| [0001](mlx-swift-lm/required/0001-public-state-and-mtp-continuation.md) | [MIT](LICENSE-MIT) | Makes `LMOutput.State` serialization, `persistentTargetState`, `MTPDrafterContinuation`, and the warm-cache `MTPSpeculativeTokenIterator` initializer public. |
| [0002](mlx-swift-lm/required/0002-token-segmentable-caches.md) | [MIT](LICENSE-MIT) | Adds `TokenSegmentableKVCache` for `KVCacheSimple`, `QuantizedKVCache` (fixing `restore` offset on joined segments), `CacheList`, and `Qwen4ExpIndexerKeyCache`. |
| [0003](mlx-swift-lm/required/0003-vlm-on-demand-optiq-vision-and-image-prompt.md) | [MIT](LICENSE-MIT) | Adds on-demand `optiq_vision.safetensors` loading for `MLXVLM.Qwen35` and `ImagePromptPreparing` for direct image prompt preparation. |
| [0004](mlx-swift-lm/required/0004-qwen-xml-literal-parameter-close.md) | [MIT](LICENSE-MIT) | Allows a literal `</parameter>` inside a Qwen XML tool-call parameter value. |
| [0005](mlx-swift-lm/required/0005-rejected-tool-call-preview-limit.md) | [MIT](LICENSE-MIT) | Raises the rejected tool-call preview cap to 16 MB so clients receive unparsed tool text uncut. |
| [0006](mlx-swift-lm/required/0006-copy-conv-state-out-of-prompt-chunk.md) | [MIT](LICENSE-MIT) | Copies linear-attention conv state out of prompt chunks via `copyRows` so cached states do not pin large prompt buffers. |
| [0007](mlx-swift-lm/required/0007-tiled-quantized-prefill-attention.md) | [MIT](LICENSE-MIT) | Tiles long prefill queries into 64-row blocks inside `quantizedScaledDotProductAttention` so `kv_bits = 8` prefill on `head_dim = 256` models does not materialize multi-gigabyte score matrices. |
| [0008](mlx-swift-lm/required/0008-qwen4-ngram-shards-file-backed.md) | [MIT](LICENSE-MIT) | Keeps Qwen4's 12.8 GB n-gram table as 128 file-backed row shards with flat shard-indexed CPU grouping. |
| [0009](mlx-swift-lm/required/0009-qwen4-mtp-resume.md) | [MIT](LICENSE-MIT) | Conforms Qwen4 LLM and VLM MTP drafters to `ResumableMTPDrafterModel` for cross-turn drafting. |
| [0010](mlx-swift-lm/required/0010-qwen4-ngram-hash-check-on-cpu.md) | [MIT](LICENSE-MIT) | Evaluates Qwen4 n-gram hash constants on CPU inside `withError` so GPU memory errors during load report the MLX error instead of a false constant mismatch. |
| [0011](mlx-swift-lm/required/0011-qwen4-multimodal-mtp-prefill.md) | [MIT](LICENSE-MIT) | Threads `embeddings` and `positions` through `Qwen4ExpModelInner.prefillStreams` so `MLXVLM.Qwen4MoE.prepare` emits full-prompt MTP streams on image and video turns. |
| [0012](mlx-swift-lm/required/0012-qwen35-mtp-shared-optiq-and-chunked-prefill.md) | [MIT](LICENSE-MIT) | Deduplicates Qwen3.5 MTP into `Qwen35MTPShared.swift` with `asyncEval`, adds safe OptiQ `optiq/mtp.safetensors` loading, and adds chunked MTP prefill. |
| [0013](mlx-swift-lm/required/0013-mtp-prefill-memory-and-last-token-logits.md) | [MIT](LICENSE-MIT) | Evaluates Qwen3.5 VLM emitted hidden chunks during MTP prefill, keeps `lastTokenOnly` logits projection during prefill, and copies/frees full-prompt hidden buffers after drafter preparation. |
| [0014](mlx-swift-lm/required/0014-inkling2-omlx-layout.md) | [Apache-2.0](LICENSE-APACHE) | Based on oMLX: loads Inkling 2 checkpoints that oMLX quantised, by splitting their stacked projections and message gates in `Inkling2FusedCheckpoint.swift`. |
| [0015](mlx-swift-lm/required/0015-inkling2-dspark-resume.md) | [MIT](LICENSE-MIT) | Conforms the Inkling 2 DSpark draft to `ResumableMTPDrafterModel` for cross-turn drafting. |
| [0016](mlx-swift-lm/required/0016-muse-glimmer-image-prompt.md) | [MIT](LICENSE-MIT) | Conforms `MuseGlimmerProcessor` to `ImagePromptPreparing` for direct image prompt preparation. |

## mlx-swift-lm/speed

| Patch | Licence | What it does |
|---|---|---|
| [0001](mlx-swift-lm/speed/0001-mamba-speculative-checkpoints.md) | [MIT](LICENSE-MIT) | Adds stacked recurrent checkpoints (`MambaCache.saveSpeculativeCheckpoints`) with `.take(...)` restore copies and `MTPDrafterState.chainedAppended`. |
| [0002](mlx-swift-lm/speed/0002-qwen35-mtp-wide-verify.md) | [MIT](LICENSE-MIT) | Enables 15-token wide verify and 8-token chained MTP drafting on Qwen3.5 LLM and VLM. |
| [0003](mlx-swift-lm/speed/0003-qwen4-mtp-wide-verify.md) | [MIT](LICENSE-MIT) | Enables 15-token wide verify, 16-row decode kernels, and 8-token chained MTP drafting on Qwen4 LLM and VLM. |
| [0004](mlx-swift-lm/speed/0004-mtp-context-copy.md) | [MIT](LICENSE-MIT) | Adds persistent `ContextCopyProposer` (`copy`, `trim`, `resetRoundState`, 21-bit key guard) to `MTPSpeculativeTokenIterator`. |
| [0005](mlx-swift-lm/speed/0005-mtp-round-pipelining.md) | [MIT](LICENSE-MIT) | Pipelines stateful MTP drafter commits with `asyncEval` and batches sampled verification for draft-replay processors in `MTPSpeculativeTokenIterator.swift`. |
| [0006](mlx-swift-lm/speed/0006-qwen4-decode-kernels-8-bit.md) | [MIT](LICENSE-MIT) | Enables fused Qwen4 decode kernels on mixed-precision 8-bit projections. |
| [0007](mlx-swift-lm/speed/0007-qwen4-decode-layer-groups.md) | [MIT](LICENSE-MIT) | Submits Qwen4 decode layers to the GPU in groups of 8. |
| [0008](mlx-swift-lm/speed/0008-qwen4-ple-lookahead.md) | [MIT](LICENSE-MIT) | Prefetches first-step and next-step n-gram rows on 32 background threads and reuses hashed rows via `shardedLookup(globalRows:)`. |
| [0009](mlx-swift-lm/speed/0009-qwen4-prompt-kernel-switches.md) | [MIT](LICENSE-MIT) | Adds `Qwen4PromptKernels` runtime switches and shared Metal 4 tensor-unit helpers. |
| [0010](mlx-swift-lm/speed/0010-qwen4-prompt-hyper-connection-kernels.md) | [MIT](LICENSE-MIT) | Runs Qwen4 prompt hyper-connections as three fused kernels in `Qwen4ExpPromptHyperConnections.swift`. |
| [0011](mlx-swift-lm/speed/0011-qwen4-prompt-expert-kernels.md) | [MIT](LICENSE-MIT) | Runs Qwen4 prompt route sort, fused gate+up+SiLU, and 64-row tiled down projection in `Qwen4ExpPromptExperts.swift` (tensor units on M5 and newer, `simdgroup_matrix` on M1 to M4 at `>= 64` routes per expert). |
| [0012](mlx-swift-lm/speed/0012-qwen4-prompt-gated-delta-net-kernels.md) | [MIT](LICENSE-MIT) | Runs shared prompt Gated DeltaNet pre- and post-recurrence kernels in `Qwen4ExpPromptGatedDeltaNet.swift` (sigmoid gate for Qwen4, SiLU gate for Qwen3.5). |
| [0013](mlx-swift-lm/speed/0013-qwen4-prompt-attention-kernels.md) | [MIT](LICENSE-MIT) | Portable prompt attention, fused Q/K RMSNorm + partial RoPE, indexer scoring, and power-of-two top-k kernels in `Qwen4ExpPromptAttention.swift` with `Qwen4ExpPromptKernelTests.swift`. |
| [0014](mlx-swift-lm/speed/0014-qwen4-prompt-attention-simdgroup.md) | [MIT](LICENSE-MIT) | Clean-room M1 to M4 `simdgroup_matrix` block scores, atomic-free 4-bit radix top-k with exact-boundary early exit, 8-simdgroup block attention, and MLX-matching Q/K norm + rotary in `Qwen4ExpPromptAttentionSimdgroup.swift`. |
| [0015](mlx-swift-lm/speed/0015-qwen35-vlm-verify-rope-and-kv8.md) | [MIT](LICENSE-MIT) | Adds Qwen3.5 grouped decode submission, VLM elementwise decode conv and compiled `verifyStep`, unbounded `kv_bits = 8` compiled decode/verify, and VLM 1D `RoPE` fast path. |
| [0016](mlx-swift-lm/speed/0016-qwen35-fused-projections.md) | [MIT](LICENSE-MIT) | Fuses Qwen3.5 MLP (`gate_proj + up_proj`) and attention (`q_proj + k_proj + v_proj`) quantized projections with storage-sharing views. |
| [0017](mlx-swift-lm/speed/0017-qwen35-shared-gated-delta-net-kernels.md) | [MIT](LICENSE-MIT) | Shares the Gated DeltaNet prompt (`speed/0012`) and fused decode/verify (`speed/0006`) Metal kernels with Qwen3.5 and Qwen3.8 using SiLU gating and float32 `aLog`. |
| [0018](mlx-swift-lm/speed/0018-qwen35-mtp-draft-head.md) | [MIT](LICENSE-MIT) | Slices Qwen3.5 and Qwen3.8 MTP draft-head projections to 65,536 common tokens plus special tokens (`DraftHeadCache`). |
| [0019](mlx-swift-lm/speed/0019-qwen4-prompt-attention-nax.md) | [Apache-2.0](LICENSE-APACHE) | Based on oMLX: tensor-unit indexer scores, top-k, and block attention in `Qwen4ExpPromptAttentionNAX.swift`, used on M5 and newer. |
| [0020](mlx-swift-lm/speed/0020-qwen4-int8-prefill-experts.md) | [Apache-2.0](LICENSE-APACHE) | Based on oMLX: opt-in 8-bit activations for the routed expert products of long Qwen4 prompt steps in `Qwen4ExpPromptInt8.swift`, on M5 and newer (`Qwen4PromptKernels.int8Experts`). |
| [0021](mlx-swift-lm/speed/0021-qwen4-decode-hot-path.md) | [MIT](LICENSE-MIT) | Reads Qwen4 n-gram rows of decode and verify steps directly from the file-backed shards on the CPU, and prepares the Qwen4 MTP head's fused projections through the `MTPDrafterPreparing` hook. |
| [0022](mlx-swift-lm/speed/0022-qwen4-8-bit-key-value-cache.md) | [Apache-2.0](LICENSE-APACHE) | Lets the Qwen4 prompt and decode attention kernels read 8-bit keys and values from a `QuantizedKVCache`, and adds `quantizeQwen4KeyValueCaches` to give the attention layers such a cache (`kv_bits = 8`). |

## mlx

| Patch | Licence | What it does |
|---|---|---|
| [0001](mlx/0001-reuse-buffers-beside-file-backed-tables.md) | [MIT](LICENSE-MIT) | Keeps MLX's buffer cache working when a file-backed table counts as active memory. |
| [0002](mlx/0002-zeros-for-arrays-without-a-buffer.md) | [MIT](LICENSE-MIT) | Returns read-only zeros from one shared mapping instead of a null pointer when a caller reads an array left without a buffer after an error. |
| [0003](mlx/0003-int8-dense-products.md) | [MIT](LICENSE-MIT) | Adds upstream MLX's INT8 path for dense quantized products on M5 and newer GPUs, off by default (`int8_prefill`). |

## mlx-swift

| Patch | Licence | What it does |
|---|---|---|
| [0001](mlx-swift/0001-int8-dense-products.md) | [MIT](LICENSE-MIT) | Adds the kernels of MLX patch 0003 to the generated kernel text of mlx-swift. |
