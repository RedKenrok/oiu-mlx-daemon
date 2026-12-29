# Clean-room MIT `simdgroup_matrix` prompt attention and MLX-matching prep for Qwen4

Adds `Libraries/MLXLMCommon/Models/Qwen4ExpPromptAttentionSimdgroup.swift`, `Libraries/MLXLMCommon/Models/Qwen4ExpPromptAttention.swift`, `Tests/MLXLMTests/Qwen4ExpPromptKernelTests.swift`, `Tests/MLXLMTests/Qwen4ExpPromptAttentionSimdgroupTests.swift`, and `Tests/MLXLMTests/Qwen4ExpPromptAttentionBenchmarkTests.swift`, and changes `Qwen4Exp.swift` and `Qwen4ExpPromptKernels.swift`. `Qwen4PromptKernels.attention` controls it.

## Why

MLX's sparse attention for Qwen4 does more work than needed on Apple M1 to M4 GPUs (without Metal 4 tensor units). It scores the blocks and picks the best ones in several operations, and its 16-row `Qwen4ExpSparseAttention` wastes half of its `simdgroup_matrix` compute on idle rows for Qwen4's 8:1 GQA.

## The change

For bfloat16 and float16, head dim 256, compression ratio 4, up to 8,192 blocks (32,768 tokens), and 1 to 16 query heads per kv head, a prompt step longer than the kernel row limit runs five clean-room MIT kernels. A longer cache reads the picked blocks with MLX's `Qwen4ExpSparseAttention`.

- **Norms and rotary (`qwen4ExpAttentionPrep`).** One threadgroup of 64 threads per (token, head) runs the q and k RMS norms and partial rotary, and writes `[1, heads, tokens, dims]` directly while leaving the output gate as a strided view of the q projection. It repeats MLX's `rms_single_row` and `rope` kernels step for step, so its output matches MLX bit for bit on M5 and newer and on all norm dimensions on M1 to M4 (within 1 ULP on a few high-frequency rotary pairs).
- **Indexer block scores (`qwen4ExpSimdgroupBlockScores`).** Four simdgroups (2×2) compute a 32×64 tile with `simdgroup_matrix<float, 8, 8>`, staging 16-dim slices of `q` and `k` in threadgroup memory with coalesced vector loads and summing `relu(q . k)` across all heads in registers into float32 `[rows, blocks]`.
- **Indexer queries (`qwen4ExpPromptAttentionPrepK`).** One kernel runs the RMS norm and the partial rotary of the indexer queries, and transposes the heads. The tensor-unit path of `qwen4/prompt-attention-nax` uses it too.
- **Atomic-free 4-bit radix top-k (`qwen4ExpSimdgroupBlockTopK`).** Each thread keeps its own conflict-free `uchar` histogram column in threadgroup memory and unrolls over register-resident keys (`256` or `512` threads, `PER <= 16`, covering up to 8,192 blocks while staying within M1's `maxTotalThreadsPerThreadgroup` limit of 640), avoiding threadgroup atomic serialization on M1 to M4. The radix loop exits early as soon as a 4-bit boundary nibble satisfies `need == count` (every key in the nibble enters the top-k, so lower bits cannot change the selection), skipping the remaining passes. Picks are written in ascending block order with ties resolved toward the highest block indices.
- **Block attention (`qwen4ExpSimdgroupBlockAttention`).** Eight simdgroups (256 keys per step) run `simdgroup_matrix<float, 8, 8>` online-softmax attention over the sorted picked blocks and each query's own causal tail block. Sizing the head tile to `TM = (GQA + 7) / 8` eliminates idle head rows for Qwen4's 8:1 GQA and halves `pbuf` threadgroup memory (8 KB instead of 16 KB), exits early once all visible keys are processed, and writes `[1, rows, heads, dims]` directly so no post-attention transpose is needed.

`Qwen4PromptKernels.recommended` includes `.attention` on GPUs without tensor units (M1 to M4), and `qwen4/prompt-attention-nax` enables `.attention` on M5 and newer as well.

## Checks

`Qwen4ExpPromptAttentionSimdgroupTests` runs on every Apple Silicon GPU (M1 to M4 and M5+) and verifies the kernels of `Qwen4ExpPromptAttentionSimdgroup.swift` against MLX references across small shapes, non-zero offsets, exact score ties, early-exit boundaries, clustered ties, large block counts (5,500 blocks covering the 512-thread path), GQA ratios 8, 12, and 16, `simdgroup_matrix` routed experts (`qwen4/prompt-expert-kernels`), and an end-to-end two-layer Qwen4 model with Qwen4's head dimensions (`head_dim = 256`, `heads = 16`, `kv_heads = 2`). `Qwen4ExpPromptAttentionBenchmarkTests` (`QWEN4_ATTENTION_BENCHMARK=1`) times each part against MLX's `Qwen4ExpSparseAttention`. `Qwen4ExpPromptKernelTests` checks the kernel of the indexer queries, and also the kernels of the hyper-connections, the experts and Gated DeltaNet.

The end-to-end test does not ask for equal top tokens. Its repeating weights give exact ties and near-ties: on the Mac mini (M6, 32 GB), MLX's bfloat16 logits tie two tokens at one position, which float32 separates by only 0.003, and the kernels round to the other one. Both this patch's kernels and the tensor-unit kernels of `qwen4/prompt-attention-nax` do so. Their logits are as close to a float32 run as MLX's are (mean difference 0.0126 against 0.0144, largest 0.463 against 0.459). So the test allows a top token that is within one bfloat16 step of the best logit of the other path.

## Results

On the MacBook Air (M1, 8 GB, `applegpu_g13g`) at 2,048 rows with 20,000 cached tokens:

- **Prep (norm + RoPE):** 2.07 to 2.62 ms against 3.03 to 4.33 ms for MLX.
- **Indexer (scores + top-k):** 10.78 + 11.84 = 22.62 ms against 47.61 + 7.43 = 55.04 ms for MLX (2.10x faster on scores + top-k alone).
- **Block attention:** 82.54 to 84.28 ms on clustered picks (62.74 ms shared, 102.08 ms random) against 96.16 to 98.04 ms (104.97 ms shared, 136.84 ms random) for MLX's `Qwen4ExpSparseAttention` (1.17x to 1.67x faster).
- **Total (clustered 0.1):** 107.78 ms against 154.23 ms for MLX (1.43x faster).

Kernels of the same kind for longer caches, without the radix top-k, are slower than MLX: with these M1 to M4 kernels forced on the Mac mini (M6, 32 GB), the last 31,000 tokens of a prompt of 47,000 took 57 s with them and 32 to 34 s with `Qwen4ExpSparseAttention`.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
