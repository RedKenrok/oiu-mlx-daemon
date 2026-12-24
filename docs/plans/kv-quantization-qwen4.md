# An 8-bit KV cache for Qwen4

`kv_bits = 8` works on Qwen4 ([reference](../reference/configuration.md#8-bit-kv-cache-kv_bits--8)). The kernels read the 8-bit keys and values directly (`speed/0022`, [note](../../patches/mlx-swift-lm/speed/0022-qwen4-8-bit-key-value-cache.md)). Tests on small generated models pass. No real checkpoint has run with it, so this plan holds the measurements that decide whether to recommend it, for work that needs a longer window than the calibrated 122,880 tokens.

## Expected gains

- **41.4% less KV memory per token.** The cache goes from 23,200 to 13,600 bytes per token, of which 2,720 bytes are the 16-bit indexer keys. The 16-bit window of 122,880 tokens takes 2.85 GB. The same memory holds about 209,000 tokens in 8 bits, but buffers that grow with the prompt also take their part, so calibration must show the real window.
- **Less memory traffic in attention.** Each attention call of 2,048 rows reads about 8.6 GB of keys and values in 16 bits, and memory bandwidth limits it ([performance](../technical/performance.md#tensor-unit-attention-based-on-omlx)). In 8 bits it reads about 4.6 GB. Long prompts should not get slower, unlike on Qwen3.8, where they take 11% longer.

## Checks on the Mac mini (M6, 32 GB)

1. **Kernels.** Teacher forcing with `oiu-compare logits --kv-bits 8`, once with `--prompt-kernels all` and once with `none`. The difference between the two must stay within the noise, because both read the same 8-bit numbers.
2. **Drift.** Teacher forcing at 8 against 16 bits on 4,000 and 24,000 prompt tokens, with answer steps of one and two tokens. Report the mean and largest difference and the changed top tokens, and compare them with the drift of the other models in the reference. If the drift is clearly larger, count how often the indexer picks other blocks than with the 16-bit cache. A changed block changes the answer more than rounding does.
3. **Speed.** Prefill and decode of prompts from about 1,000 to 100,000 tokens at both widths, on the same build.
4. **Context window.** `oiu calibrate --dry-run` at both widths, with the MTP head on.
5. **Task.** The uio acceptance task at both widths.

## Decision

Recommend `kv_bits = 8` for Qwen4 in the reference when the window grows by at least 25%, the task still passes, and long prompts and decoding are at most 5% slower. Keep 16 bits as the default. Move the numbers to [performance](../technical/performance.md) and the drift table to the reference, and remove this plan.

The `simdgroup_matrix` kernel for M1 to M4 has the same 8-bit version and passes its tests on an M6, but its speed is not measured on those GPUs. That needs an older Mac with enough memory for the checkpoint.
