# Correctness checks

Several features must not change the model's output: the n-gram offload, the cache reuse, and the disk cache. Comparing generated text is a poor test. A different chunk size or a restored cache changes bf16 rounding slightly. One different token then changes everything after it, and a correct change looks broken. So the checks work as follows:

- **Teacher forcing.** Feed both versions the same full token sequence (a prompt plus a fixed answer). Compare their predictions at each position of the answer. A difference at one position then does not spread to the next ones.
- **Measure the noise first.** Run the plain path, without any cache, twice with different prefill chunk sizes (for example 512 and 4,096 tokens). The largest difference in log-probabilities between these two runs is the noise level. A change is correct if it stays within this noise.
- **Pass.** `compare-logits.swift` compares the tokens shared by both top 5 lists and the fixed answer token at each position. The cache test checks all five tokens from the reference. Each absolute difference must stay within twice the noise level. The top token must agree wherever its lead over the second token exceeds the noise.
- **Fixed answer.** The script also checks the largest and mean absolute differences in log-probability for the fixed answer tokens alone. For each measure, compare chunks of 512 and 4,096 tokens within each engine. Twice the larger of the two results sets the limit for that measure. This keeps a large difference on an unlikely alternative from hiding small errors across many answer positions.
- **Temperature 0.** All these tests use greedy decoding.
- **Exact where possible.** Some parts must match bit for bit. The output of the n-gram layer is the same with a resident or a file-backed table, because both read the same numbers. Test that layer on its own, so the full model does not have to fit twice.

## Tools

The tools in `comparisons/` run these checks against Python:

- `comparisons/engine` builds the Swift program `oiu-compare` ([development](development.md#comparison-tools) has the command). Its `logits` command writes the predictions of the Swift engine for a token sequence. With `--answer-chunk 1`, it reads the answer one token at a time, as decoding does, so kernels that only run for a few tokens take part. With `--answer-chunk 2`, it reads two tokens at a time, as a step with the MTP head does, and with `--answer-chunk 16` sixteen, as the widest step with a copy does. Its `sequence` command writes a prompt and a greedy answer for models that no Python reference can load on the Mac, such as Qwen4 on 32 GB.
- `comparisons/teacher_forcing.py` writes the same for mlx-lm, and `comparisons/compare-logits.swift` compares two runs against the noise level. `compare-logits.swift runs DIR REFERENCE CANDIDATE NOISE_A NOISE_B` compares any two Swift runs, such as with and without a kernel, and takes the noise from two runs with different prompt chunks. It also counts the places where another token comes first, and how many of those were a clear choice (more than twice as likely as the second token).
- `comparisons/render_python.py` and `comparisons/compare-render.swift` compare rendered chat templates with Python `transformers`, as text and as token IDs. `oiu-compare render` is the Swift side. For Qwen4, `comparisons/compare_qwen4_encoder.py` compares the compat Jinja template, tokenized in one pass, with the checkpoint's own encoder (`encoding_qwen4.py`), and in oMLX's Python also with oMLX's rendering. It prints token counts and the first difference. It takes the `tokenizer.json` that oiu derives from `tiktoken.model` into its cache directory (`tokenizers/`, written on the first load) and the template that `oiu models template` saves, because the checkpoint ships neither. A request with `reasoning_effort` gets the Qwen4 level that oiu maps it to, and `Tests/Fixtures/qwen4-effort` repeats session turns with each effort. With `--official-tokens DIRECTORY`, it also writes the official token IDs of each request there. Use a directory under the cache directory.
- `Qwen4SegmentTokenTests` compares oiu's own Qwen4 tokens with those files. It runs when `OIU_TEST_MODEL` names the Qwen4 folder and `OIU_QWEN4_OFFICIAL_TOKENS` names the directory the script filled for `Tests/Fixtures/qwen4-session` and `Tests/Fixtures/qwen4-effort`. It only loads the tokenizer and the template:

```sh
/opt/homebrew/opt/omlx/libexec/bin/python3 -I comparisons/compare_qwen4_encoder.py --official-tokens /private/tmp/oiu-q4/cache/official-tokens ~/Library/Caches/oiu/tokenizers/*.json ~/.config/oiu/templates/Qwen4-35B-A3B-oQ4e-mtp.jinja ~/.omlx/models/Qwen4-35B-A3B-oQ4e-mtp Tests/Fixtures/qwen4-session/*.json Tests/Fixtures/qwen4-effort/*.json
TEST_RUNNER_OIU_TEST_MODEL=~/Code/_models/Qwen4-35B-A3B-oQ4e-mtp TEST_RUNNER_OIU_TEST_CHAT_TEMPLATE=~/.config/oiu/templates/Qwen4-35B-A3B-oQ4e-mtp.jinja TEST_RUNNER_OIU_QWEN4_OFFICIAL_TOKENS=/private/tmp/oiu-q4/cache/official-tokens xcodebuild -scheme oiu-Package -destination platform=macOS -derivedDataPath .build/xcode-tests -skipPackagePluginValidation -skipMacroValidation test -only-testing:OIUEngineTests/Qwen4SegmentTokenTests
```
- `comparisons/qwen4_tool_calls.py` runs the checkpoint's own tool call parser (`qwen4_detector.py`, an SGLang plugin, with small stand-ins for the SGLang types it imports) on the cases in `Tests/Fixtures/qwen4-tool-calls/cases.json`, and writes `expected.json` next to them. `Qwen4ToolCallTests`, part of `make test`, streams the same text through mlx-swift-lm's tool call processor and compares the calls. The test lists the cases where oiu parses differently on purpose, with the reason. Run the script again after a change to the cases:

```sh
/opt/homebrew/opt/omlx/libexec/bin/python3 -I comparisons/qwen4_tool_calls.py ~/Code/_models/Qwen4-35B-A3B-oQ4e-mtp Tests/Fixtures/qwen4-tool-calls/cases.json Tests/Fixtures/qwen4-tool-calls/expected.json
```

- `Tests/Fixtures/conversations/` holds 10 synthetic uio requests to test with. Its `README.md` says which parts are copied from uio and which are guesses.

- `comparisons/compare_embeddings.py` compares `/v1/embeddings` with a Python reference: `sentence-transformers`, or `mlx_embeddings` for quantised MLX checkpoints, which `sentence-transformers` cannot load. Save the reference vectors before the daemon starts, so that two models never load at once. The limit is twice the distance between the reference at the checkpoint's own precision and at float32:

```sh
/opt/homebrew/opt/omlx/libexec/bin/python3 -I comparisons/compare_embeddings.py --model ~/Code/_models/Qwen3-Embedding-0.6B-4bit-DWQ --engine mlx --save-reference comparisons/out/embeddings/0.6B.json
/opt/homebrew/opt/omlx/libexec/bin/python3 -I comparisons/compare_embeddings.py --model ~/Code/_models/Qwen3-Embedding-0.6B-4bit-DWQ --reference comparisons/out/embeddings/0.6B.json --socket ~/run/oiu.sock
```

### Images

`comparisons/compare_vlm.py score` compares oiu's answers to image requests with oMLX's engine. The request asks for temperature 0, `logprobs: true` and no reasoning. The script compares the number of prompt tokens, which shows that both expand the image to the same size, and then the log-probability of every answer token. It reads the sequence at once, and again with the answer token by token. The largest difference between these two reads is the noise. Muse Glimmer reasons even at its lowest effort `low`, so the script puts oiu's reasoning before the answer. Stop oiu before the script starts, because it loads the model too:

```sh
/opt/homebrew/opt/omlx/libexec/bin/python3 -I comparisons/compare_vlm.py score MODEL_DIR CHAT_TEMPLATE request.json response.json
```

The noise of this check is low, because both reads run through the same Python kernels, while oiu uses other kernels. So a result just above the limit is not yet an error. Look at the lines it prints for each position: a real error shows as a high mean, or as a changed top token with a large lead.

### Turn cache

The turn cache has its own check in the daemon's tests, `PromptCacheCorrectnessTests`. `make test-engine` runs it on tiny generated checkpoints. A test that the model does not support, such as the image test on a text model, is reported as skipped. To run the check on a real model, name its directory in `OIU_TEST_MODEL`:

```sh
TEST_RUNNER_OIU_TEST_MODEL=~/Code/_models/Qwen3.5-0.8B-OptiQ-4bit make test
```

For a model with a separate draft model, such as Muse Glimmer, name that folder in `TEST_RUNNER_OIU_TEST_DRAFT_MODEL`. The MTP check then drafts with it.

It renders two conversations that share a start. It measures the noise by reading the second prompt fresh with chunks of 512 and of 64 tokens, and then reads it after a cache `hit` and after a `branch`. A fixed answer follows each prompt (teacher forcing). Each cached path must stay within twice the noise, and must agree on the top token wherever the lead of that token is larger than the noise.

The `reused` count in the log is never equal to `prompt`, even for the same request sent twice. A turn cache entry resumes at the end of the last message, before the generation prompt (the tokens that open the assistant turn), because the next request of a conversation diverges there. So those tokens are always read again. A test must not expect `reused` to equal `prompt`.

The test sorts JSON keys before parsing synthetic and recorded requests. The template includes tool fields in input order, so a change in key order can change the prompt across runs. Live requests keep their original order.

The test also runs the first conversation's entry through the disk cache into an empty cache, and checks the `disk` path the same way. A correct disk cache gives exactly the numbers of the memory path. It skips the `disk` path for a model whose cache layers the disk cache cannot store, because the daemon turns the disk cache off for such a model. Qwen3.5 and Qwen4 both run it.

To run the same check on a real conversation, also set `TEST_RUNNER_OIU_TEST_REQUEST` to a request body that a daemon recorded with `record_requests`. The test then reads the conversation up to its last assistant turn into the cache, and compares the cached and fresh reads of the whole request. A long recording takes a few minutes with the 4B model.

### Expert streaming

`expert_memory` must not change a single bit, so its checks compare for equality. `ExpertStreamingTests` in mlx-swift-lm (part of `make test-vendor`) compares the logits of a small Qwen4 checkpoint with some and all experts in memory, and `NemoChonkExpertStreamingTests` does the same for Mistral 5. For the full Qwen4 model, write the same `logits` run twice, once with `--expert-memory-mb 4540`, and compare the two files with `cmp`. `TEST_RUNNER_OIU_TEST_EXPERT_MEMORY` runs `PromptCacheCorrectnessTests` with streamed experts, and its tests change the number of experts in memory between requests (`resizedExpertsKeepTheAnswer`) and in the middle of a prompt and an answer (`expertsShrinkDuringARequest`). `headExpertsKeepTheAnswers` compares two turns with the experts of the MTP head streamed and in memory: the answers, the number of drafts, and the caches of the head. It drafts one token per step, because with more drafts the step times decide their number. The vendor tests `testHeadDoesNotDependOnTheSlots` and `predictionDoesNotDependOnTheExpertsInMemory` do the same for the heads alone. A model whose experts do not all fit, such as Mistral 5 Nano on a Mac with 32 GB, needs this variable.

## A saved run

Run `comparisons/compare-logits.swift DIR conv03 conv08` (pointing `DIR` at your local teacher-forcing output folder, for example under the git-ignored `comparisons/out/`) to check a saved run. The script exits with status 1 if any comparison fails.
