# Can oiu already run Muse Glimmer 1.5?

This investigation needs no code change. It runs both checkpoints on the current build, and records what works and what fails. The results decide which parts of [the family plan](muse-glimmer-family.md) and [the image plan](muse-glimmer-images.md) are needed.

**Expected answer:** plain text chat works today. Multi-step tool use, the reasoning effort, forced tool calls, structured output and images do not. This comes from reading the code and the checkpoint files. No Muse Glimmer model has been loaded in oiu yet.

## The checkpoints

Both are in `~/Code/_models`. They hold the same model with the same tensor names, chat template and `tokenizer.json`. Only the quantisation (the rounding of weights to fewer bits) differs.

| | `Muse-Glimmer-1.5-30B-MLX-4bit` | `Muse-Glimmer-1.5-30B-oQ4e` |
| --- | --- | --- |
| Made with | mlx-vlm 0.8.5 | oMLX 0.8.7 (oQ) |
| Language model | 4-bit everywhere, about 15.7 GB | Mixed 4, 5 and 6-bit, 16.7 GB |
| Vision encoder | 16-bit, 3.8 GB | 16-bit, 3.8 GB |
| MTP head | None | None |

The language model is dense (it has no experts) and has 52 layers. Of these, 39 use a sliding window of 2,048 tokens and 13 read the full context. It has only 2 key/value heads, so its cache is small. By calculation, the full layers need 13,312 bytes per token, which is about 1.3 GB for 100,000 tokens. The sliding layers need about 82 MB in total, and each turn cache snapshot copies those 82 MB.

## What the code says

| Part | Expected | Why |
| --- | --- | --- |
| Loading | Works for both | `MLXVLM/Models/MuseGlimmer.swift` in the pinned mlx-swift-lm registers `muse_glimmer`. The tensor names already have the converted layout. Unlike with Inkling 2, oQ did not rename or stack tensors. The per-layer bits are in `config.json`. |
| Memory | Fits | The vision encoder loads on the first image only. Even with it, the weights are 19.5 to 20.6 GB of the 26.8 GB GPU working set. |
| Text and reasoning output | Works | The model declares its own output format (`.atem`) and reasoning markers, and the engine takes both from the model. |
| First tool call | Works | The same decoder reads the `atem` calls. A call arrives whole, not in pieces. |
| Request after a tool call | **Fails with 400** | The template refuses tool-call arguments that are a JSON string, which is what OpenAI clients send. `GenericFamily` does not parse them. |
| Reasoning effort | **Ignored** | `GenericFamily` only knows `enable_thinking`. The template then uses its default, `xhigh`, so every answer reasons at length. |
| `tool_choice` `required` or a name | **Wrong output** | `GenericFamily` forces `<tool_call>` JSON, which this model does not use. |
| `response_format` with JSON | **Wrong output** | The JSON limit starts at the first token. The model must first write a frame header, such as `to=user<\|message\|>`. |
| Images | **Refused with 400**, although `/v1/models` reports vision | oiu has no image size rule for this model, and `MuseGlimmerProcessor` lacks `ImagePromptPreparing`. |
| Turn cache and SSD cache | Works | Sliding layers are stored as snapshots, as for Gemma. |
| `kv_bits = 8` | Works, little gain | It covers only the 13 full layers. |

The model card of the 4-bit checkpoint warns that mlx-vlm 0.8.5 places the parts of non-square images wrongly, because it ignores `use_ij_pos_encoding`. The Swift port does not have this error: `museInterpolatedPositionEmbeddings` always uses the order that version 1.5 needs. It also ignores the setting, so a version 1.0 checkpoint would get the wrong order.

## Before the first run

- Wait until no other program holds a model. Check with `pgrep -fl 'oiud|omlx|oiu-compare'`. Two models at once do not fit in 32 GB.
- Use a separate socket and cache directory, so the installed daemon and its cache stay untouched.
- Start with the 4-bit checkpoint, which has the simplest quantisation. Then repeat every step with oQ4e.

```sh
make build
.build/xcode/Build/Products/Release/oiu serve --model ~/Code/_models/Muse-Glimmer-1.5-30B-MLX-4bit --socket /private/tmp/oiu-glimmer/oiu.sock --cache-directory /private/tmp/oiu-glimmer/cache
```

## Steps

### 1. Load and answer

Send one short text request at temperature 0, with `max_completion_tokens` of at least 4,000 because the model reasons first. Record the load time, the memory, and whether the log says `model family: generic`. Check that `reasoning_content` holds the reasoning, that `content` holds only the answer, and that no `<|start|>`, `<|eom|>` or `to=user` leaks into either.

If loading fails, look for the first error. `loadModelContainer` tries the text models after the vision models and reports only the last error.

### 2. Confirm the expected failures

Send one request for each row marked in bold above, and record the status and the output. For the tool row, let the model make a real call, then send the result back with the arguments as a JSON string. Send it again with the arguments as an object. If only the second one works, the cause is confirmed.

### 3. Compare the prompt with Python

Render `Tests/Fixtures/conversations/` with `comparisons/render_python.py` and `oiu-compare render`, and compare them with `compare-render.swift`. The template uses many Jinja features (macros, `namespace`, `tojson` with slicing, `sameas`, `{% generation %}`), so this can find errors in swift-jinja. The template also writes the current date into the prompt, so make both renders on the same day.

### 4. Compare the numbers with Python

Run the checks of [correctness](../technical/correctness.md) on both checkpoints: teacher forcing against Python, and the turn cache test.

```sh
TEST_RUNNER_OIU_TEST_MODEL=~/Code/_models/Muse-Glimmer-1.5-30B-MLX-4bit make test
```

`teacher_forcing.py` loads models through mlx-lm. The mlx-lm inside oMLX 0.8.8 has a `muse_glimmer` model, but first check that it accepts these checkpoints, which also hold vision weights. If not, use `compare_vlm.py make` and `logits`, which use mlx-vlm. The conversation must be longer than 2,048 tokens, or the sliding window is never full and the test misses the hardest case.

### 5. Measure speed and memory

Measure decode, prefill at about 21,000 tokens, the second turn of a session, and the footprint, with `comparisons/readme-bench.sh`. Run `oiu calibrate --dry-run` for the context window. Compare with `Qwen3.8-27B-OptiQ-4bit`, the closest dense model that oiu runs, and with oMLX on the same checkpoint. The script reads `OMLX_API_KEY` from `.env`, so the user runs the oMLX part.

## Done when

- Every row of the table has a measured result for both checkpoints, and wrong predictions are corrected in the two other plans.
- The numbers and their setup are in [performance](../technical/performance.md).
- One checkpoint is recommended, based on speed, memory and answers to the same uio task.
- This file is removed.
