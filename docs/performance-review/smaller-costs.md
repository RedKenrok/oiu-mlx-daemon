# Smaller costs

Each item below is real, but its expected gain is low. The reviewers estimate each at about 1% or less of a prompt or a decode step, or at a short, single delay. Take them along when the code around them changes.

## Caches copy all their content on every prompt chunk

**Problem.** A cache grows only enough for the next chunk, rounded up to 256 tokens (`vendor/mlx-swift-lm/Libraries/MLXLMCommon/KVCache.swift:501-538`). A chunk of 2,048 tokens therefore copies the whole cache each time. A Qwen4 prompt of 100,000 tokens copies about 58 GB in total, roughly 1% of its time (calculated). During the copy, the old and the new buffers of a layer are both in memory.

**Solutions.** Reserve the known prompt length before the prompt starts, plus some room for the answer. The memory plan must then count the reserved size. Growing by a factor such as 1.25 is simpler, but wastes memory.

## `tokenizer.json` is parsed twice at load

**Problem.** `Sources/OIUPrompt/SegmentedEncoder.swift:53-61` parses the whole file again to read the added tokens. The files are 12.8 to 36.3 MB. A guess is 0.1 to 0.4 s per load. Qwen4 has no such file and is not affected.

**Solutions.** Parse once and share the result, or read only the `added_tokens` part.

## The streaming decoder decodes the current line again for each token

**Problem.** `vendor/mlx-swift-lm/Libraries/MLXLMCommon/Tokenizer.swift:147` decodes all tokens since the last newline for every new token. The cost grows with the square of the line length. It matters only for long lines, such as compact JSON or minified code. A line of 2,000 tokens costs about 0.8 s in total (guess).

**Solutions.** Write a decoder that keeps only the incomplete bytes. Or start a new segment after a fixed number of tokens, at a complete character. The second option is safe only for tokenizers that work on bytes.

## MLX is compiled for size instead of speed

**Problem.** The Release build compiles the C++ code of MLX with `-Os`. `make test` sets `GCC_OPTIMIZATION_LEVEL=2`, but `make build` does not. The effect is probably small, because it touches only CPU work.

**Solutions.** Set `GCC_OPTIMIZATION_LEVEL` to 2 or 3 in `make build`. CPU arithmetic can round differently, so the checks in [correctness](../technical/correctness.md) apply.

## Each custom kernel call copies its source text

**Problem.** `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/common/custom_kernel.cpp:334-376` caches the source of a kernel, but copies the text into every call. The text is needed only for the first compilation. With an assumed 300 calls of 10 to 15 KB, a Qwen4 step copies 3 to 4.5 MB, or about 0.1 to 0.3 ms of 28.5 ms (calculated).

**Solutions.** Share one text through a shared pointer. This is a patch in MLX.

## The MTP heads read prompts in steps of 512

**Problem.** The heads ignore `prefill_step_size` (`vendor/mlx-swift-lm/Libraries/MLXLMCommon/Models/Qwen4Exp.swift:3450, 3552` and `vendor/mlx-swift-lm/Libraries/MLXLMCommon/Models/Qwen35MTPShared.swift:16`). On Qwen4, this costs about 0.1 s per 21,000 tokens (calculated).

**Solutions.** Pass the step size of the model to the head. Check the peak memory and the drafts afterwards.

## Long text prompts on Qwen3.5 and Qwen3.8 miss the fast rotary path

**Problem.** The chunked prompt path always passes position numbers (`vendor/mlx-swift-lm/Libraries/MLXVLM/Models/Qwen35.swift:2495`). The fast path of `qwen35/vlm-verify-rope-and-kv8` needs them to be absent (line 608). A guess is 1% or less of the prompt time.

**Solutions.** Pass a single offset when the rest of the prompt has no image or video. The test `vlmFast1DRopeMatches3DMRopeOnEqualAxes` already compares the two paths.

## Log probabilities turn drafts off

**Problem.** A request with `logprobs` runs without drafts (`Sources/OIUEngine/EngineSession.swift`), so it decodes at about half the speed. The iterator with drafts can record log probabilities, but wider steps round differently, so the values would change slightly.

**Solutions.** Compare the values of both paths first. Allow drafts when the differences are as small as those between two prompt chunk sizes.
