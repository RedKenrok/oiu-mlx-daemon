# Performance review

These reports describe 26 performance problems in oiu and in the patched `vendor/` code, with possible solutions. One more file lists [smaller costs](smaller-costs.md). None of the problems is solved by a current [plan](../plans/README.md) or [feature request](../feature_request.md). Each report names the plans that touch the same code.

**The evidence comes from reading code, not from running models.** Each number says whether it is measured (from [performance](../technical/performance.md), a patch note or an upstream pull request), calculated, or a guess. Measure a problem before you build a solution for it. Line numbers refer to commit `ac1c064` with all patches applied.

## Recommended order

1. **[Remove the coverage counters](coverage-in-release-builds.md), and then measure again.** They slow all CPU work, so they change the starting point of every other report.
2. **Small changes with a clear effect:** [the priority during preparation](preparation-at-background-priority.md), [the penalty wrapper](penalty-disables-batched-verification.md), [the branch copy](branch-copies-whole-conversation.md), [the tokenizer cache](qwen4-tokenizer-cache-decoder.md) and [the JSON parser](json-parser-copies-at-escapes.md).
3. **Small fixes to the caches:** [the stable start](ssd-cache-drops-stable-start.md) and [the waiting entries](evicted-entries-cannot-be-found.md). Both can be tested without a model.
4. **Larger work with a wide effect:** [sampling](sampling-sorts-the-vocabulary-twice.md) and [the reserved answer](answer-reservation-evicts-conversations.md).
5. **One update to MLX 0.33.0**, once mlx-swift has it. It covers [the overhead per operation](mlx-overhead-per-operation.md) in large part and [the Gated DeltaNet kernel](gated-delta-kernel-is-outdated.md).

The other reports matter mainly for one model, one setting or one kind of request.

## Reports

### Build and start of a request

| Report | Expected impact | Change |
| --- | --- | --- |
| [Release builds contain code-coverage counters](coverage-in-release-builds.md) | High for CPU work, low to medium for decode | Small |
| [Requests are prepared at background priority](preparation-at-background-priority.md) | High | Small |
| [The Qwen4 tokenizer cache is read with a slow decoder](qwen4-tokenizer-cache-decoder.md) | High for the first answer after a load | Small |
| [The whole conversation is tokenised again on every turn](conversation-is-tokenised-every-turn.md) | Medium to high on long conversations | Medium |
| [The chat template is rendered four to five times per request](chat-template-is-rendered-repeatedly.md) | Medium | Small to medium |
| [Every image is decoded and scaled again on every turn](images-are-decoded-every-turn.md) | Medium with many screenshots, none otherwise | Medium |
| [The JSON parser copies the whole string at every escape](json-parser-copies-at-escapes.md) | Low for normal files, medium for very large strings | Small |

### Prompt caches and memory

| Report | Expected impact | Change |
| --- | --- | --- |
| [A branch copies the whole conversation instead of the shared start](branch-copies-whole-conversation.md) | High for memory | Small |
| [The longest possible answer is reserved, which pushes other conversations out](answer-reservation-evicts-conversations.md) | High with a calibrated limit and on Qwen3.8, low on Qwen4 without calibration | Medium |
| [Inkling 2 loses every conversation that leaves memory](inkling2-has-no-ssd-cache.md) | High for Inkling 2 | Large |
| [The SSD cache deletes the stable start after a resume](ssd-cache-drops-stable-start.md) | Medium, low for uio | Small |
| [A conversation that waits for its SSD write cannot be found](evicted-entries-cannot-be-found.md) | Rare, but high when it happens | Small |
| [An embedding batch runs as one padded pass without a limit](embedding-batch-without-limit.md) | High for embedding batches, none for chat | Small to medium |

### Decode

| Report | Expected impact | Change |
| --- | --- | --- |
| [A penalty makes MTP check its drafts one by one](penalty-disables-batched-verification.md) | Medium to high on Qwen3.5 | Small |
| [Default sampling sorts the whole vocabulary twice per row](sampling-sorts-the-vocabulary-twice.md) | Medium to high for sampled requests | Medium |
| [Forced tool calls, JSON output and log probabilities turn drafts off](constrained-requests-lose-drafts.md) | High per affected request, low to medium overall | Small to large, per solution |
| [Copying from the conversation works only with an MTP head](copies-need-a-draft-head.md) | High for edits on Inkling 2, none for prose | Medium |
| [JSON constraints do much CPU work per token](json-constraint-cost-per-token.md) | Low to medium | Medium |
| [The pinned MLX has a known slowdown per operation](mlx-overhead-per-operation.md) | Low to medium for decode | Medium |

### Prompt reading on the GPU

| Report | Expected impact | Change |
| --- | --- | --- |
| [One image turns off the Qwen4 prompt kernels for the rest of the conversation](qwen4-images-disable-prompt-kernels.md) | Medium for conversations with images | Medium |
| [The 8-bit cache waits for the GPU after every 64 rows on Qwen3.5 and Qwen3.8](kv8-prefill-waits-per-tile.md) | Medium with `kv_bits = 8` | Small to medium |
| [Short prompt steps write the full score matrix on Qwen3.5 and Qwen3.8](short-prompt-steps-write-score-matrix.md) | Medium for memory, low for speed | Small to medium |
| [A faster Gated DeltaNet kernel exists upstream](gated-delta-kernel-is-outdated.md) | Low, about 1 to 2% of prefill | Medium |
| [MLX frees all pooled buffers after every prompt chunk](buffer-pool-cleared-per-chunk.md) | Low, at most about 2% of prefill | Small |
| [The vision encoder pads each block, and MLX pads again](vision-encoder-pads-twice.md) | Low to medium for requests with new images | Small |
| [Inkling 2 writes a large position table for every layer of a prompt chunk](inkling2-writes-position-bias.md) | Low to medium, at most about 5% of prefill | Medium |

## Left out

**Covered by a plan or feature request:**

- Rounding the dense projections and the shared expert to 8-bit, and a fused `gate + up + SiLU` kernel for Qwen3.8 ([INT8 plan](../plans/int8-prefill-more.md)).
- Loading the tokenizer and the model at the same time, or keeping the tokenizer after an unload ([feature request](../feature_request.md#loading-the-tokenizer-and-the-model-at-the-same-time)).
- Decode kernels for several tokens on Inkling 2 ([feature request](../feature_request.md#decode-kernels-for-several-tokens-on-inkling-2)).

**Already possible:** a smaller Qwen4 cache, with `kv_bits = 8` ([performance](../technical/performance.md#qwen4-with-an-8-bit-cache)).

**Measured earlier and rejected** ([slower alternatives](../technical/performance.md#slower-alternatives)): more drafts on Qwen4, larger command buffers, and loading weights past the file cache.

**Needs a count first:** the model reads its own answer again on the next turn. Continuing from the end of the answer helps only when the client sends it back unchanged, and uio does not send reasoning back by default. First count how many turns match in full.

**Not reviewed:** the code of the Gemma models, and the bodies of most Metal kernels.
