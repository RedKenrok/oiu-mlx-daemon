# Patches

oiu keeps its changes to its dependencies as patch files. `make` applies them to the submodules in `vendor/` before every build. Each patch has a markdown file with the same name that explains what it changes, why, how it was checked, and what it gained.

## Licence

The patches and their markdown files do not use the AGPL of the rest of oiu. This folder holds both licences, and every patch's markdown file ends with a Licence section that links to the licence for that patch and its note:

- [MIT License](LICENSE-MIT): used by every patch that is not based on oMLX. MLX and mlx-swift-lm use the MIT License, so their maintainers can merge these patches without a licence change.
- [Apache License, Version 2.0](LICENSE-APACHE): used by patches that adapt code from oMLX, which uses the Apache License, Version 2.0. Each such patch's markdown file holds the oMLX attribution, and the modified Swift files carry the same copyright and modification notice.

## Layout

There is one folder per patched source tree:

| Folder | Source tree | Purpose |
|---|---|---|
| `mlx-swift-lm/` | `vendor/mlx-swift-lm` (`ml-explore/mlx-swift-lm` `main` `0566fdf`) | Features, fixes and speed for the models that oiu serves. |
| `mlx-swift/` | `vendor/mlx-swift` (0.33.1) | The generated kernel text that belongs to a kernel change in `mlx/`. |
| `mlx/` | `vendor/mlx-swift/Source/Cmlx/mlx` (`cfc675e9`) | MLX C++ fixes for file-backed tables and out-of-memory safety, upstream's INT8 products, and faster large products. |

`mlx-swift-lm/` has one folder per model family (`qwen4/`, `qwen35/` for Qwen3.5 and Qwen3.8, `muse-glimmer/`, `mistral/`), and `common/` for code that is not tied to one family. A patch has a name and no number, so two branches can each add a patch without a rename.

The file `series` in each source tree folder lists its patches in the order in which they apply. Each line holds the set and the file, such as `speed qwen4/ple-lookahead.patch`. There are two sets:

- `required`: features and bug fixes that oiu needs to compile, fit in memory and answer correctly. They come first.
- `speed`: optional patches that make a model faster. `make PATCH_SET=required test` leaves them out, and shows that oiu works without them.

A patch may depend on every patch above it in `series`. To keep that rare, a patch puts new code and new tests in files of their own, and changes an upstream file only where it calls them. A test for an upstream test class goes into an extension of that class in a new file. `scripts/patch-dependencies.sh vendor/mlx-swift-lm patches/mlx-swift-lm` leaves out each patch in turn, and prints which later patches then no longer apply.

`scripts/apply-vendor-patches.sh` stops when a patch file is missing from `series`, when a listed file does not exist, or when a patch has no markdown file. When the series changes, `make` resets the tree and applies every patch again. [Development](../docs/technical/development.md#dependencies) explains how to add, update and rebase patches.

The file `mlx-swift-lm/model-files` lists the source files that only some model families use. `scripts/model-code-keys.sh` turns it into one checksum per family, which is part of the [SSD cache fingerprint](../docs/technical/architecture.md#ssd-cache). So a patch for Qwen3.5 does not empty the saved conversations of Qwen4. A file that is not listed counts for every family, so forgetting one is safe. `make test-scripts` fails when a file uses the code of a file that is listed for fewer families.

## mlx-swift-lm, required

| Patch | Licence | What it does |
|---|---|---|
| [common/public-state-and-mtp-continuation](mlx-swift-lm/common/public-state-and-mtp-continuation.md) | [MIT](LICENSE-MIT) | Makes `LMOutput.State` serialization, `persistentTargetState`, `MTPDrafterContinuation`, and the warm-cache `MTPSpeculativeTokenIterator` initializer public. |
| [common/token-segmentable-caches](mlx-swift-lm/common/token-segmentable-caches.md) | [MIT](LICENSE-MIT) | Adds `TokenSegmentableKVCache` for `KVCacheSimple`, `QuantizedKVCache` (fixing `restore` offset on joined segments), `CacheList`, and `Qwen4ExpIndexerKeyCache`. |
| [common/vlm-on-demand-optiq-vision-and-image-prompt](mlx-swift-lm/common/vlm-on-demand-optiq-vision-and-image-prompt.md) | [MIT](LICENSE-MIT) | Adds on-demand `optiq_vision.safetensors` loading for `MLXVLM.Qwen35` and `ImagePromptPreparing` for direct image prompt preparation. |
| [common/qwen-xml-literal-parameter-close](mlx-swift-lm/common/qwen-xml-literal-parameter-close.md) | [MIT](LICENSE-MIT) | Allows a literal `</parameter>` inside a Qwen XML tool-call parameter value. |
| [common/rejected-tool-call-preview-limit](mlx-swift-lm/common/rejected-tool-call-preview-limit.md) | [MIT](LICENSE-MIT) | Raises the rejected tool-call preview cap to 16 MB so clients receive unparsed tool text uncut. |
| [common/copy-conv-state-out-of-prompt-chunk](mlx-swift-lm/common/copy-conv-state-out-of-prompt-chunk.md) | [MIT](LICENSE-MIT) | Copies linear-attention conv state out of prompt chunks via `copyRows` so cached states do not pin large prompt buffers. |
| [common/tiled-quantized-prefill-attention](mlx-swift-lm/common/tiled-quantized-prefill-attention.md) | [MIT](LICENSE-MIT) | Tiles long prefill queries into 64-row blocks inside `quantizedScaledDotProductAttention` so `kv_bits = 8` prefill on `head_dim = 256` models does not materialize multi-gigabyte score matrices. |
| [qwen4/ngram-shards-file-backed](mlx-swift-lm/qwen4/ngram-shards-file-backed.md) | [MIT](LICENSE-MIT) | Keeps Qwen4's 12.8 GB n-gram table as 128 file-backed row shards with flat shard-indexed CPU grouping. |
| [qwen4/test-helpers](mlx-swift-lm/qwen4/test-helpers.md) | [MIT](LICENSE-MIT) | Opens the helpers of `Qwen4MoETests`, so that each Qwen4 patch keeps its tests in a file of its own. |
| [qwen4/mtp-resume](mlx-swift-lm/qwen4/mtp-resume.md) | [MIT](LICENSE-MIT) | Conforms Qwen4 LLM and VLM MTP drafters to `ResumableMTPDrafterModel` for cross-turn drafting. |
| [qwen4/ngram-hash-check-on-cpu](mlx-swift-lm/qwen4/ngram-hash-check-on-cpu.md) | [MIT](LICENSE-MIT) | Evaluates Qwen4 n-gram hash constants on CPU inside `withError` so GPU memory errors during load report the MLX error instead of a false constant mismatch. |
| [qwen4/multimodal-mtp-prefill](mlx-swift-lm/qwen4/multimodal-mtp-prefill.md) | [MIT](LICENSE-MIT) | Threads `embeddings` and `positions` through `Qwen4ExpModelInner.prefillStreams` so `MLXVLM.Qwen4MoE.prepare` emits full-prompt MTP streams on image and video turns. |
| [qwen35/mtp-shared-optiq-and-chunked-prefill](mlx-swift-lm/qwen35/mtp-shared-optiq-and-chunked-prefill.md) | [MIT](LICENSE-MIT) | Deduplicates Qwen3.5 MTP into `Qwen35MTPShared.swift` with `asyncEval`, adds safe OptiQ `optiq/mtp.safetensors` loading, and adds chunked MTP prefill. |
| [common/mtp-prefill-memory-and-last-token-logits](mlx-swift-lm/common/mtp-prefill-memory-and-last-token-logits.md) | [MIT](LICENSE-MIT) | Evaluates Qwen3.5 VLM emitted hidden chunks during MTP prefill, keeps `lastTokenOnly` logits projection during prefill, and copies/frees full-prompt hidden buffers after drafter preparation. |
| [muse-glimmer/image-prompt](mlx-swift-lm/muse-glimmer/image-prompt.md) | [MIT](LICENSE-MIT) | Conforms `MuseGlimmerProcessor` to `ImagePromptPreparing` for direct image prompt preparation. |

## mlx-swift-lm, speed

| Patch | Licence | What it does |
|---|---|---|
| [common/mamba-speculative-checkpoints](mlx-swift-lm/common/mamba-speculative-checkpoints.md) | [MIT](LICENSE-MIT) | Adds stacked recurrent checkpoints (`MambaCache.saveSpeculativeCheckpoints`) with `.take(...)` restore copies and `MTPDrafterState.chainedAppended`. |
| [qwen35/mtp-wide-verify](mlx-swift-lm/qwen35/mtp-wide-verify.md) | [MIT](LICENSE-MIT) | Enables 15-token wide verify and 8-token chained MTP drafting on Qwen3.5 LLM and VLM. |
| [qwen4/mtp-wide-verify](mlx-swift-lm/qwen4/mtp-wide-verify.md) | [MIT](LICENSE-MIT) | Enables 15-token wide verify, 16-row decode kernels, and 8-token chained MTP drafting on Qwen4 LLM and VLM. |
| [common/mtp-context-copy](mlx-swift-lm/common/mtp-context-copy.md) | [MIT](LICENSE-MIT) | Adds persistent `ContextCopyProposer` (`copy`, `trim`, `resetRoundState`, 21-bit key guard) to `MTPSpeculativeTokenIterator`. |
| [common/copies-without-a-drafter](mlx-swift-lm/common/copies-without-a-drafter.md) | [MIT](LICENSE-MIT) | Lets `PromptLookupTokenIterator` copy from the context with a `ContextCopyProposer`, for models without an MTP head or draft model. |
| [common/mtp-round-pipelining](mlx-swift-lm/common/mtp-round-pipelining.md) | [MIT](LICENSE-MIT) | Pipelines stateful MTP drafter commits with `asyncEval` and batches sampled verification for draft-replay processors in `MTPSpeculativeTokenIterator.swift`. |
| [qwen4/decode-kernels-8-bit](mlx-swift-lm/qwen4/decode-kernels-8-bit.md) | [MIT](LICENSE-MIT) | Enables fused Qwen4 decode kernels on mixed-precision 8-bit projections. |
| [qwen4/decode-layer-groups](mlx-swift-lm/qwen4/decode-layer-groups.md) | [MIT](LICENSE-MIT) | Submits Qwen4 decode layers to the GPU in groups of 8. |
| [qwen4/ple-lookahead](mlx-swift-lm/qwen4/ple-lookahead.md) | [MIT](LICENSE-MIT) | Prefetches first-step and next-step n-gram rows on 32 background threads and reuses hashed rows via `shardedLookup(globalRows:)`. |
| [common/tensor-units](mlx-swift-lm/common/tensor-units.md) | [MIT](LICENSE-MIT) | Adds `TensorUnits.isAvailable`, one public check for the tensor units of M5 and newer GPUs, by the same rule as MLX. |
| [qwen4/prompt-kernel-switches](mlx-swift-lm/qwen4/prompt-kernel-switches.md) | [MIT](LICENSE-MIT) | Adds `Qwen4PromptKernels` runtime switches and a shared Metal 4 tensor-unit helper. |
| [qwen4/prompt-hyper-connection-kernels](mlx-swift-lm/qwen4/prompt-hyper-connection-kernels.md) | [MIT](LICENSE-MIT) | Runs Qwen4 prompt hyper-connections as three fused kernels in `Qwen4ExpPromptHyperConnections.swift`. |
| [qwen4/prompt-expert-kernels](mlx-swift-lm/qwen4/prompt-expert-kernels.md) | [MIT](LICENSE-MIT) | Runs Qwen4 prompt route sort, fused gate+up+SiLU, and 64-row tiled down projection in `Qwen4ExpPromptExperts.swift` (tensor units on M5 and newer, `simdgroup_matrix` on M1 to M4 at `>= 64` routes per expert). |
| [common/gated-delta-net-prompt-kernels](mlx-swift-lm/common/gated-delta-net-prompt-kernels.md) | [MIT](LICENSE-MIT) | Adds two kernels around the Gated DeltaNet recurrence of a prompt step, with a sigmoid gate (Qwen4) or a SiLU gate (Qwen3.5 and Qwen3.8). |
| [qwen4/prompt-gated-delta-net-kernels](mlx-swift-lm/qwen4/prompt-gated-delta-net-kernels.md) | [MIT](LICENSE-MIT) | Uses these kernels for Qwen4. |
| [qwen4/prompt-attention-kernels](mlx-swift-lm/qwen4/prompt-attention-kernels.md) | [MIT](LICENSE-MIT) | Portable prompt attention, fused Q/K RMSNorm + partial RoPE, indexer scoring, and power-of-two top-k kernels in `Qwen4ExpPromptAttention.swift` with `Qwen4ExpPromptKernelTests.swift`. |
| [qwen4/prompt-attention-simdgroup](mlx-swift-lm/qwen4/prompt-attention-simdgroup.md) | [MIT](LICENSE-MIT) | Clean-room M1 to M4 `simdgroup_matrix` block scores, atomic-free 4-bit radix top-k with exact-boundary early exit, 8-simdgroup block attention, and MLX-matching Q/K norm + rotary in `Qwen4ExpPromptAttentionSimdgroup.swift`. |
| [qwen35/vlm-verify-rope-and-kv8](mlx-swift-lm/qwen35/vlm-verify-rope-and-kv8.md) | [MIT](LICENSE-MIT) | Adds Qwen3.5 grouped decode submission, VLM elementwise decode conv and compiled `verifyStep`, unbounded `kv_bits = 8` compiled decode/verify, and VLM 1D `RoPE` fast path. |
| [qwen35/fused-projections](mlx-swift-lm/qwen35/fused-projections.md) | [MIT](LICENSE-MIT) | Fuses Qwen3.5 MLP (`gate_proj + up_proj`) and attention (`q_proj + k_proj + v_proj`) quantized projections with storage-sharing views. |
| [qwen35/shared-gated-delta-net-kernels](mlx-swift-lm/qwen35/shared-gated-delta-net-kernels.md) | [MIT](LICENSE-MIT) | Shares the Gated DeltaNet prompt (`common/gated-delta-net-prompt-kernels`) and fused decode/verify (`qwen4/decode-kernels-8-bit`) Metal kernels with Qwen3.5 and Qwen3.8 using SiLU gating and float32 `aLog`. |
| [qwen35/mtp-draft-head](mlx-swift-lm/qwen35/mtp-draft-head.md) | [MIT](LICENSE-MIT) | Slices Qwen3.5 and Qwen3.8 MTP draft-head projections to 65,536 common tokens plus special tokens (`DraftHeadCache`). |
| [qwen4/prompt-attention-nax](mlx-swift-lm/qwen4/prompt-attention-nax.md) | [Apache-2.0](LICENSE-APACHE) | Based on oMLX: tensor-unit indexer scores, top-k, and block attention in `Qwen4ExpPromptAttentionNAX.swift`, used on M5 and newer. |
| [qwen4/int8-prefill-experts](mlx-swift-lm/qwen4/int8-prefill-experts.md) | [Apache-2.0](LICENSE-APACHE) | Based on oMLX: opt-in 8-bit activations for the routed expert products of long Qwen4 prompt steps in `Qwen4ExpPromptInt8.swift`, on M5 and newer (`Qwen4PromptKernels.int8Experts`). |
| [qwen4/decode-hot-path](mlx-swift-lm/qwen4/decode-hot-path.md) | [MIT](LICENSE-MIT) | Reads Qwen4 n-gram rows of decode and verify steps directly from the file-backed shards on the CPU, and prepares the Qwen4 MTP head's fused projections through the `MTPDrafterPreparing` hook. |
| [common/eight-bit-list-caches](mlx-swift-lm/common/eight-bit-list-caches.md) | [MIT](LICENSE-MIT) | Gives the keys and values in a `CacheList` 8-bit caches when the other caches in it declare that they stay 16-bit (`kv_bits = 8`). |
| [qwen4/8-bit-key-value-cache](mlx-swift-lm/qwen4/8-bit-key-value-cache.md) | [Apache-2.0](LICENSE-APACHE) | Lets the Qwen4 prompt and decode attention kernels read 8-bit keys and values from a `QuantizedKVCache`, and marks the indexer keys as 16-bit. |
| [common/map-unaligned-tables](mlx-swift-lm/common/map-unaligned-tables.md) | [MIT](LICENSE-MIT) | Keeps the Qwen4 lookup tables in the checkpoint file at any byte offset, instead of copying 7.5 GB of them to a temporary file on every load. |
| [common/top-k-from-best-blocks](mlx-swift-lm/common/top-k-from-best-blocks.md) | [MIT](LICENSE-MIT) | Finds the `top_k` best tokens in a few blocks of the vocabulary, instead of sorting all tokens twice per row. |
| [common/expert-streaming](mlx-swift-lm/common/expert-streaming.md) | [MIT](LICENSE-MIT) | Keeps only some routed experts of a mixture-of-experts model in memory and reads the others from the checkpoint file when a step needs them (`expert_memory_gb`), in `ExpertStreaming.swift`. |
| [qwen4/expert-streaming](mlx-swift-lm/qwen4/expert-streaming.md) | [MIT](LICENSE-MIT) | Uses it for Qwen4: ends the decode traces at the router, and runs a prompt chunk in groups of experts. |
| [common/tensor-unit-attention-over-quantized-cache](mlx-swift-lm/common/tensor-unit-attention-over-quantized-cache.md) | [MIT](LICENSE-MIT) | Reads prompt steps of at least 512 tokens over an 8-bit cache with MLX's fused attention on M5 and newer GPUs, for models with a head size of 256 (Qwen3.5 and Qwen3.8). |
| [common/decode-attention-over-quantized-cache](mlx-swift-lm/common/decode-attention-over-quantized-cache.md) | [MIT](LICENSE-MIT) | Decodes 1 to 8 tokens over an 8-bit cache in one kernel that reads the 8-bit rows directly, for models with a head size of 256 (Qwen3.5 and Qwen3.8). |
| [common/fused-attention-for-short-prompt-steps](mlx-swift-lm/common/fused-attention-for-short-prompt-steps.md) | [MIT](LICENSE-MIT) | Reads prompt steps of 64 to 511 tokens with MLX's fused attention on M5 and newer GPUs, for models with a head size of 256 (Qwen3.5 and Qwen3.8). |
| [common/dflash2-drafts](mlx-swift-lm/common/dflash2-drafts.md) | [MIT](LICENSE-MIT) | Adds the DFlash 2 draft model of mlx-swift-lm#909, which drafts a whole block of tokens at once, with Meta's configuration format, sliding draft layers, and a state that the turn cache can keep. |
| [muse-glimmer/dflash2-target](mlx-swift-lm/muse-glimmer/dflash2-target.md) | [MIT](LICENSE-MIT) | Returns the layer outputs of Muse Glimmer that its DFlash 2 draft model reads. |
| [qwen4/checkpoint-names](mlx-swift-lm/qwen4/checkpoint-names.md) | [MIT](LICENSE-MIT) | Compiles no regular expression for each tensor name when Qwen4 loads, which saves about 0.2 s. |
| [qwen4/prompt-kernels-after-image](mlx-swift-lm/qwen4/prompt-kernels-after-image.md) | [MIT](LICENSE-MIT) | Lets the prompt kernels read the text after an image, which makes such a prompt of 20,000 tokens about 5% faster. |
| [common/qwen-vision-attention-inputs](mlx-swift-lm/common/qwen-vision-attention-inputs.md) | [MIT](LICENSE-MIT) | Prepares the attention of the vision encoder of Qwen3.5, Qwen3.8 and Qwen4 in one kernel, which makes the encoder 11 to 19% faster on an M6. |
| [muse-glimmer/norm-kernel](mlx-swift-lm/muse-glimmer/norm-kernel.md) | [Apache-2.0](LICENSE-APACHE) | Based on oMLX: normalises an output of Muse Glimmer, adds it, and normalises the sum in one kernel. |
| [mistral/model](mlx-swift-lm/mistral/model.md) | [MIT](LICENSE-MIT) | Adds Mistral 5 Nano (`mistral_large5`) with mlx-swift-lm#944. |
| [mistral/expert-streaming](mlx-swift-lm/mistral/expert-streaming.md) | [MIT](LICENSE-MIT) | Uses `common/expert-streaming` for Mistral 5 Nano. |
| [mistral/index-key-token-ranges](mlx-swift-lm/mistral/index-key-token-ranges.md) | [MIT](LICENSE-MIT) | Lets the SSD cache store the index keys of Mistral 5 Nano in blocks of tokens. |
| [mistral/reasoning-tags](mlx-swift-lm/mistral/reasoning-tags.md) | [MIT](LICENSE-MIT) | Splits the reasoning of Mistral 5 Nano from its answer. |
| [mistral/convolution-history-copy](mlx-swift-lm/mistral/convolution-history-copy.md) | [MIT](LICENSE-MIT) | Frees the input of a prompt step after each recurrent layer of Mistral 5 Nano, about 2 MB per token. |
| [qwen35/symbolic-causal-mask](mlx-swift-lm/qwen35/symbolic-causal-mask.md) | [MIT](LICENSE-MIT) | Passes the causal mask of the vision versions of Qwen3.5 and Qwen3.8 by name, so the attention kernel does not read an array. |

## mlx

| Patch | Licence | What it does |
|---|---|---|
| [reuse-buffers-beside-file-backed-tables](mlx/reuse-buffers-beside-file-backed-tables.md) | [MIT](LICENSE-MIT) | Keeps MLX's buffer cache working when a file-backed table counts as active memory. |
| [zeros-for-arrays-without-a-buffer](mlx/zeros-for-arrays-without-a-buffer.md) | [MIT](LICENSE-MIT) | Returns read-only zeros from one shared mapping instead of a null pointer when a caller reads an array left without a buffer after an error. |
| [int8-dense-products](mlx/int8-dense-products.md) | [MIT](LICENSE-MIT) | Adds upstream MLX's INT8 path for dense quantized products on M5 and newer GPUs, off by default (`int8_prefill`). |
| [int8-large-products-only](mlx/int8-large-products-only.md) | [MIT](LICENSE-MIT) | Keeps small products out of that path, because rounding their input costs more than they gain. |
| [bound-expert-matrix-columns](mlx/bound-expert-matrix-columns.md) | [MIT](LICENSE-MIT) | Stops the product of sorted experts from reading past the end of a matrix whose width is not a multiple of 64, which could give NaN. |
| [large-products-in-row-passes](mlx/large-products-in-row-passes.md) | [MIT](LICENSE-MIT) | Runs large quantised products in passes of rows whose input fits in the cache of the GPU, with the same result. |


## mlx-swift

| Patch | Licence | What it does |
|---|---|---|
| [int8-dense-products](mlx-swift/int8-dense-products.md) | [MIT](LICENSE-MIT) | Adds the kernels of `mlx/int8-dense-products` to the generated kernel text of mlx-swift. |
| [bound-expert-matrix-columns](mlx-swift/bound-expert-matrix-columns.md) | [MIT](LICENSE-MIT) | Makes the change of `mlx/bound-expert-matrix-columns` in the generated kernel text of mlx-swift. |
