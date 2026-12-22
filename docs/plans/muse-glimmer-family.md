# Muse Glimmer 1.5 for text, tools and reasoning

Goal: uio completes a task with several tool calls on Muse Glimmer 1.5, with a reasoning effort that the user can set. Start after steps 1 to 3 of [the investigation](muse-glimmer-investigation.md), and drop the parts that turn out to work already. Images have [their own plan](muse-glimmer-images.md).

No change in `vendor/` is expected. The model, its tool-call parser and its output decoder are in the pinned mlx-swift-lm.

## How the model writes

Each message is a frame with a recipient. The prompt ends with `<|start|>assistant`, and the model continues with the header:

```text
<|start|>assistant to=self<|message|>private reasoning<|eom|>
<|start|>assistant to=read_file<|message|><atem:function_calls>...</atem:function_calls><|eot|>
<|start|>assistant to=user<|message|>the answer<|eot|>
```

`<|eom|>` ends a message, and `<|eot|>` ends the turn. The line breaks here are only for reading.

## Steps

### 1. Add `MuseGlimmerFamily`

One file in `Sources/OIUConfig/Families/`, and one branch in `ModelFamilyRegistry.detect` for `muse_glimmer`. Do not match on `muse` alone, because Muse Spark is a different model.

- **Format.** `preferredToolCallFormat` is `atem`. The reasoning delimiters are `to=self<|message|>` and `<|eom|>`, the same as `OnyxReasoningProtocol`. `hasBuiltinReasoning` is true.
- **Tool-call arguments.** Parse JSON strings into ordered objects with `Qwen35Family.normalizeQwenToolCall`, as `Inkling2Family` does. This is the change that makes multi-step tool use work.
- **Roles.** Leave them unchanged. The template accepts `system` and `developer` at any position.
- **Reasoning effort.** The template knows `low`, `medium`, `high` and `xhigh`, and raises an error for anything else. Pass these four through and map `max` to `xhigh`. Map `none`, `off`, `minimal` and a request without thinking to `low`, because the model has no level without reasoning. Leave out unknown values, so the template's default applies.
- **Sliding window.** Set `hasSlidingWindowLayers` to true.
- **Missing nullable arguments.** See below.

`ATEMToolCallParser` refuses a call that leaves out a field from `required`, and the engine then sends the call as text. The other parsers accept such a call. This matters for uio: OpenAI's strict mode has no optional fields, so uio's `bash` schema lists `timeout_seconds` and `verbatim` as required and allows `null`. When the model leaves one out, uio takes the text as the final answer and stops.

Give the parser a copy of the tools in which `required` no longer names the fields that accept `null`, for this format only. The prompt keeps the original schema, so the model still sees every field as required. A missing field that does not accept `null` stays an error. Do not fill in `null` for a missing field: the client decides what a missing value means.

Without an effort the template uses `xhigh`. Keep that default for now, and measure in step 4 whether it is too slow for uio.

### 2. Forced tool calls (`tool_choice`)

The forced text must include the frame header: ` to=NAME<|message|><atem:function_calls>\n<atem:invoke name="NAME">\n`. For `required`, only ` to=` can be forced, and the model must then not choose `self`, `commentary` or `user`.

The current code forces the prefix from the first token unless the prompt already opened a reasoning block. This model opens that block itself. So choose one of two behaviours, and record the choice in the [API reference](../reference/api.md):

- **Force the call at once, without reasoning.** This is small, and it fits the existing `ForcedPrefixLogitProcessor`. Start with this for a named tool.
- **Allow one `to=self` frame first.** This gives better calls, but it needs a processor that follows the frames.

Until `required` works, refuse it with a clear 400 instead of returning wrong output.

### 3. Structured output (`response_format`)

The JSON limit may only start after `to=user<|message|>`. This needs the same frame-following part as the second option above, so build it once: a small state machine that reads the sampled tokens and reports whether the model is in a header, in reasoning, or in the answer. The three control tokens are single tokens, but `to=self` is not, so the machine must collect the header text. After the JSON is complete, it must allow `<|eot|>`. `ensureVocabularyTable` currently takes its end tokens from the tokenizer and `extraEOSTokens`, so check that 200008 is among them.

The template also accepts `response_format` and writes the schema into the prompt. Passing it can improve the answers. Decide this from a test with and without it.

Check whether Inkling 2 has the same problem, because it also opens its own frames. If so, use the same state machine there.

### 4. Check and measure

- Tests in `ModelFamilyTests` for detection, roles, arguments and each effort value. Tests in `OIUPromptTests` for a rendered tool conversation, compared with token IDs from Python.
- A `bash` call with uio's schema that has only `commands` must arrive as a tool call. The same call without `commands` must stay text, and the rendered prompt must not change. This test needs no model.
- A text with `<|eot|>` inside a user message must stay plain text. The template already writes it as `< |eot|>`, which changes the text, so the prompt segmenter falls back to one pass. Confirm that this is safe, and that the log line appears only once.
- The checks of [correctness](../technical/correctness.md), with a conversation longer than the 2,048-token window.
- The uio Go module task with two parallel subagents, at `low`, `medium` and `xhigh`. Record the time, the reasoning tokens and whether the task passes.

### 5. Document

Add the family to the table in the [user documentation](../README.md), its roles and efforts to the [API reference](../reference/api.md), and the model to the table in [mlx-swift-lm](../technical/mlx-swift-lm.md).

## Not in this plan

- **Drafting.** Neither checkpoint has an MTP head. `transformers` has a separate `muse_glimmer_assistant` drafter, and oMLX has code for it, but mlx-swift-lm does not. First check whether an assistant for version 1.5 exists and what oMLX gains from it.
- **Speed patches.** Decide after the comparison with oMLX in the investigation.

## Done when

- uio completes the task above on at least one checkpoint.
- A tool call that leaves out only nullable fields reaches the client as a tool call.
- Every effort value gives a valid prompt, and `low` reasons clearly less than `xhigh`.
- `tool_choice` and `response_format` give valid output or a clear 400, never wrong output.
- `make lint`, `make test` and `make test-engine` pass.
