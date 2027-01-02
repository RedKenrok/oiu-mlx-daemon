# HTTP API

The daemon serves the OpenAI Chat Completions API, the older OpenAI Completions API, the OpenAI Responses API and the Anthropic Messages API below `/v1`, on the Unix socket and on the optional HTTPS and plain HTTP ports. This page lists what it accepts and what it sends. It covers what uio sends and reads (see `internal/provider/openaichat`, `internal/provider/openairesponses` and `internal/provider/anthropic` in uio) as well as third-party OpenAI and Anthropic clients.

Every request on an HTTPS or plain HTTP port needs authentication, including `/health`: OpenAI and health endpoints take `Authorization: Bearer KEY`, and Anthropic endpoints (`/v1/messages` and `/v1/messages/count_tokens`) accept either `x-api-key: KEY` or `Authorization: Bearer KEY`. Plain HTTP listeners also refuse browser `Origin` headers with HTTP 403, and loopback plain HTTP listeners refuse non-loopback `Host` headers (DNS rebinding) with HTTP 403. Requests on the Unix socket need no key.

The daemon speaks HTTP/1.1 only on all listeners (Unix socket, HTTPS and plain HTTP). Every response closes its connection (`Connection: close`) and includes an `X-Request-Id` header matching the `req=ID` field in the daemon's unified log. Each connection carries one request.

## `GET /health` and `HEAD /health`

```json
{"status": "ok", "model_loaded": false}
```

`model_loaded` reports whether model weights are currently in memory. Calling `/health` never loads model weights and does not reset the idle timers. Once the daemon has begun to stop, `/health` answers HTTP 503 with `{"status": "stopping", "model_loaded": ...}` so clients wait for the next daemon instead of sending work to one that is exiting. `HEAD /health` returns the same status, `Content-Type` and `Content-Length` with an empty body.

## `GET /v1/models` and `GET /v1/models/{id}`

```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen3.5-4B-OptiQ-4bit",
      "object": "model",
      "owned_by": "local",
      "max_model_len": 32768,
      "capabilities": {
        "vision": false,
        "tools": true,
        "reasoning": true,
        "mtp": false,
        "embeddings": false,
        "fill_in_middle": true
      }
    }
  ]
}
```

The list holds each enabled model once, under its alias or else its name. [Names](configuration.md#names) says which other names a request may use. `GET /v1/models/{id}` returns the single matching model object, HTTP 404 (`model_not_found`) when the name is unknown or the daemon has no models, or HTTP 400 (`ambiguous_model`) when a short name fits two owners. A name with an owner, such as `mlx-community/Qwen3.5-4B-OptiQ-4bit`, works with a plain `/` and with `%2F`. Each `max_model_len` is the context window the daemon enforces for that model. uio reads it as the context window and as the output limit, as it does for vLLM and oMLX. `capabilities` is inspected from checkpoint files at startup without loading weights. `fill_in_middle` says that the model accepts a [`suffix`](#completing-in-the-middle). For vision checkpoints whose model family defines its own image sizing contract (such as Qwen3-VL, Muse Glimmer or Gemma 4), `capabilities` also includes `image_size` (`patch_size`, `merge_size`, and pixel or patch bounds when applicable).

## `POST /v1/chat/completions`

The request body may be at most 256 MiB on the Unix socket and at most 32 MiB on HTTPS or plain HTTP listeners. Large uploads reserve one preparation slot per 32 MiB so concurrent uploads do not exhaust memory.

| Field | Status | Meaning |
|---|---|---|
| `model` | Honoured | One of the listed IDs, or [another name](configuration.md#names) of the model. Unknown names get 404. |
| `messages` | Honoured | `system`, `developer`, `user`, `assistant` (with `tool_calls`) and `tool` messages. Content is a string or a list of `text` parts (flattened to one string when no images are present); `user` messages also accept `image_url` parts with a base64 `data:` URL (see [Inline images](#inline-images)). Other part types get 400. |
| `stream` | Honoured | `true` streams Server-Sent Events (SSE, the `data:` lines a streaming API sends). `false` or missing returns one JSON object. |
| `stream_options.include_usage` | Honoured | Send a final chunk with `usage` when streaming. |
| `max_completion_tokens` or `max_tokens` | Honoured | The most tokens to generate. When both are present, `max_completion_tokens` wins. A value larger than the room after the prompt is cut down, not refused. When both are omitted, `max_output_tokens` (16,384 by default) applies, clamped to the remaining room. |
| `tools` | Honoured | Tool definitions, rendered into the prompt by the chat template. |
| `tool_choice` | Honoured | `"none"` (or `{"type": "none"}`) leaves tools out of the prompt. `"auto"` (or `{"type": "auto"}`) leaves them available. `"required"`, `"any"`, and `{"type": "function", "function": {"name": "..."}}` force the model family's opening tool-call prefix once any reasoning block finishes (requiring matching `tools`). For Hermes JSON families (`generic`, Gemma 3), Qwen XML families (`qwen35`, `qwen4`) and Mistral 5, a forced named tool call also constrains emitted arguments against that tool's `parameters` JSON Schema (required parameters, `enum`/`const`, and typed JSON values) and ends the call automatically. Mistral 5 skips its reasoning in such a request, because its prompt does not open a reasoning block. Muse Glimmer may reason first, and must then address its next message to a declared tool. With a named function, the turn ends after that call. Its arguments are not constrained. |
| `reasoning_effort` | Honoured | For Qwen3.5, sets the template's `enable_thinking`: `none`, `off` and `minimal` turn thinking off, and any other value turns it on. Qwen4's template has four levels of its own: `none`, `off` and `minimal` give `off`, `low` gives `low`, `medium` and `high` give `high`, and `xhigh` and `max` give `xhigh`. Other values leave Qwen4 at its default, `high`. Muse Glimmer has no level without reasoning: `none`, `off`, `minimal` and `low` give `low`, `medium` and `high` stay as they are, and `xhigh` and `max` give `xhigh`. Other values leave it at its default, `xhigh`, which reasons at length. Mistral 5 has no level without reasoning either: `none`, `off`, `minimal` and `low` give `low`, `medium` and `high` give `high`, and `xhigh` and `max` give `max`. Other values leave it at its default, `high`. Without an effort, the template's own default applies, which differs between Qwen3.5 models. |
| `stop` | Honoured | A string or array of strings. Generation stops as soon as the answer text ends with one of them (matched through a rolling buffer across token boundaries), without sending the stop text to the client. Text inside tool calls does not count. `finish_reason` is `stop`. |
| `seed` | Honoured | Non-negative integer passed to the sampler. Reproduces the same answer only on the same build, Mac and cache state, and not with `mtp_drafts` above 1, because the number of drafts then follows measured times. |
| `temperature`, `top_p`, `top_k`, `min_p` | Honoured | Sampling values. The request's value wins, including a temperature of 0. Missing values come from the [settings](configuration.md#directory-settings), then the checkpoint's `generation_config.json`, then built-in defaults (temperature 0.7). |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | Honoured | Per-request penalties over `generation_config.json` (`-2` to `2` for presence and frequency penalties, `> 0` for repetition penalty). Explicit `0` (or `1.0` for repetition) disables the checkpoint default. Penalties see the whole prompt even on a cache hit. |
| `prompt_cache_key` | Honoured | Only breaks ties: when two cache entries share as much of the prompt, the entry with the same key wins. The tokens decide what is reused. |
| `n` | Refused above 1 | `1` is accepted; any other value gets 400. |
| `logprobs`, `top_logprobs` | Honoured | `logprobs: true` returns per-token log probabilities (`token`, `logprob`, `bytes`, `top_logprobs`) for generated visible answer tokens in `choices[0].logprobs.content`. `top_logprobs` must be an integer from `0` to `20` and requires `logprobs: true`. Enabling `logprobs` skips MTP speculative decoding for that request so log probabilities come directly from exact single-token logits. |
| `response_format` | Honoured | `{"type": "text"}` leaves output unconstrained. `{"type": "json_object"}` constrains visible answer tokens to a valid RFC 8259 JSON object. `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}, "strict": ...}}` constrains visible answer tokens to the core JSON Schema subset (`type`, `properties`, `required`, `additionalProperties`, `enum`, `const`, `items`, `anyOf`, `oneOf`, and local `#/` `$ref`/`$defs`) while leaving `<think>` reasoning unconstrained. Mistral 5 skips its reasoning in such a request, because its prompt does not open a reasoning block. For Muse Glimmer, the limit starts in the message to the user, after one optional reasoning message, and its template also writes the JSON schema into the prompt. |
| `parallel_tool_calls`, `user`, `metadata` | Ignored | Harmless metadata accepted without changing generation. |

A built-in loop detector also stops generation with `finish_reason` `length` (logged as `finish=loop`). It stops when the response ends in the same block of tokens at least three times in a row, the repeats together have at least 200 tokens, and the block has at most 1,000 tokens. The same text twice, or with other text in between, does not count as a loop. The response then holds `"oiu_stop_detail": "loop"`, which tells a loop apart from the token limit: next to `finish_reason` on Chat Completions, next to `stop_reason` on Anthropic Messages, and in `incomplete_details` on Responses. The field is absent in all other cases.

### How the messages are rendered

- The chat template is rendered from the request with its JSON key order kept. Tool schemas reach the prompt through the template's `tojson`, so the prompt matches Python `transformers` token for token.
- Message role mapping and tool-call argument normalisation depend on the checkpoint's `ModelFamily` (selected once from `config.json` and logged as `model family: ...`):
  - **Qwen3.5, Qwen3.8 and Qwen4 (`qwen35`, `qwen4`)**: A `developer` message at index 0 becomes `system`. Any `system` or `developer` message after index 0 becomes `user`, because Qwen templates reject mid-conversation system messages (this suits uio's interruption notices, though other clients should note the role change). Assistant `tool_calls` JSON-string `arguments` are parsed into ordered JSON objects so Qwen templates can iterate keys; non-object strings are wrapped under `{"arguments": "..."}`.
  - **Muse Glimmer (`muse_glimmer`)**: Roles pass through unchanged, because the template accepts `system` and `developer` messages at any position. Assistant `tool_calls` JSON-string `arguments` are parsed into ordered JSON objects. The template writes `<|` in message text as `< |`, so the model never sees a control token that a message quotes. A tool call that leaves out a required field still reaches the client as a call when the field accepts `null`.
  - **Mistral 5 (`mistral5`)**: A `developer` message becomes `system`, because the template leaves out roles that it does not know. `system` messages may stand at any position. Tool-call arguments pass through unchanged.
  - **Gemma 3 and Gemma 4 (`gemma`, `gemma4`)**: Roles and tool-call arguments pass through unchanged.
  - **Generic (`generic`, such as Llama, older Mistral models, Pixtral, SmolVLM2 and DeepSeek)**: Roles and tool-call arguments pass through unchanged. `enable_thinking` is passed only when the checkpoint's template references it; otherwise a warning is logged once and reasoning effort is ignored.

### Inline images

All three APIs accept inline base64 images for vision-capable checkpoints: `image_url` parts with a base64 `data:` URL in Chat Completions `user` messages, `image` blocks with `source.type = "base64"` in Anthropic Messages `user` messages and `tool_result` blocks, and `input_image` parts with a base64 `data:` URL in OpenAI Responses `user` messages and `function_call_output` items. Supported MIME types are `image/png`, `image/jpeg`, `image/gif` and `image/webp`. Each encoded image may be at most 20 MiB (within the 256 MiB Unix socket or 32 MiB network request body limit). Before full pixel decoding, oiu inspects image headers via ImageIO and refuses any image wider or taller than 8,000 pixels, any single image above 64 megapixels, or any request whose images total more than 128 megapixels with HTTP 400. On arrival, a new image is decoded, scaled down to the model family's `ImageSizeRule` (or uio's `claude-high` Catmull-Rom fallback rule for families without their own rule, never enlarging), and its raw encoded bytes are dropped while its original SHA-256 hash stays the cache key. An image that the loaded model has seen before is only decoded when the model must read it again. On cached turns, only images after the reused prompt prefix are prepared into MLX tensors. Remote `http://` and `https://` URLs are refused with HTTP 400 so the daemon never fetches remote URLs, corrupt or oversized images get HTTP 400 naming the limit, and image requests sent to a text-only checkpoint get HTTP 400. Image bytes are prompt content: they never reach the log and are never written outside the cache directory.

### Streaming response

The status and headers go out at once, followed by a chunk with the role. While the request waits in the queue, and while its prompt is read, a comment line (`: waiting`) goes out when nothing else has been sent for 15 seconds. SSE readers skip lines that start with `:`.

```text
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":1765380000,"model":"qwen3.5-4b","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
: waiting
data: {..."choices":[{"index":0,"delta":{"reasoning_content":"..."},"finish_reason":null}]}
data: {..."choices":[{"index":0,"delta":{"content":"..."},"finish_reason":null}]}
data: {..."choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_...","type":"function","function":{"name":"bash","arguments":"{\"cmd\":\"ls\"}"}}]},"finish_reason":null}]}
data: {..."choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}
data: {..."choices":[],"usage":{"prompt_tokens":20510,"completion_tokens":312,"total_tokens":20822,"prompt_tokens_details":{"cached_tokens":19870},"completion_tokens_details":{"reasoning_tokens":140}}}
data: [DONE]
```

- Only choice index 0 is used.
- Reasoning streams as `delta.reasoning_content`.
- For Qwen XML and Hermes JSON checkpoints, streaming tool calls emit an opening `delta.tool_calls` chunk with `id`, `type`, `function.name`, and empty `arguments`, followed by incremental `delta.tool_calls` argument chunks as tokens arrive. Other families emit one complete `delta.tool_calls` entry per call.
- Text that looks like a tool call but does not parse is sent as normal content, so the answer stays complete.
- A well-formed call to a tool that `tools` does not declare is sent as a tool call, because models sometimes call a tool from their training. The client decides what to do with it, for example return a result that names the available tools. Formats without types, such as Qwen XML, give every argument of such a call as a string.
- `finish_reason` is `length` when the token limit or the loop detector cut the answer off, also when the answer has tool calls. Otherwise it is `tool_calls` when the answer has tool calls, and `stop` when it has none.
- A cut-off answer never holds a finished version of a call that was still open. In a stream, the arguments of that call stop where the model stopped, so they are not valid JSON or lack their end. A single JSON response leaves the call out.
- `cached_tokens` is the number of prompt tokens taken from the [turn cache](../technical/architecture.md#turn-cache), the same number as `reused` in the log line.
- When `logprobs: true` is set, each visible content chunk carries `choices[0].logprobs.content` with one entry (`token`, `logprob`, `bytes`, `top_logprobs`) per generated content token, and other chunks carry `logprobs: null`.

### Non-streaming response

One `chat.completion` object with `choices[0].message` and `usage`. The message has `content` (`null` when it only calls tools), `reasoning_content` when the model reasoned, and `tool_calls` without the `index` field. When `logprobs: true` is set, `choices[0].logprobs` holds `{"content": [...]}` with one entry per generated visible content token.

## `POST /v1/completions`

Continues a piece of raw text, without messages, roles or a chat template. Older tools and some editors use this API. The queue, the [turn cache](../technical/architecture.md#turn-cache), the body limits and the errors are the same as for Chat Completions. Embedding models refuse it.

| Field | Status | Meaning |
|---|---|---|
| `model` | Honoured | As in Chat Completions. |
| `prompt` | Honoured | A non-empty string, or a list with one string. Several prompts and token numbers get 400. Special tokens in the text, such as `<\|im_start\|>`, count as special tokens. In chat messages they stay plain text. The tokenizer adds the model's start token when the text does not begin with it. |
| `max_tokens` | Honoured | The most tokens to generate. The default is 16, as in OpenAI's API, and not `max_output_tokens`. A value larger than the room after the prompt is cut down, not refused. |
| `stream`, `stream_options.include_usage`, `stop`, `seed`, `prompt_cache_key` | Honoured | As in Chat Completions. |
| `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty` | Honoured | As in Chat Completions, with the same defaults. Some checkpoints set a penalty in `generation_config.json`. Send `0` (or `1.0` for repetition) to turn it off. |
| `logprobs` | Honoured | An integer from 0 to 5: the number of most likely tokens to return per position, next to the chosen token. It skips MTP speculative decoding for that request. |
| `suffix` | Depends on the model | The text after the cursor. The model then writes the text between `prompt` and `suffix`, see [below](#completing-in-the-middle). `prompt` may then be empty. An empty `suffix` always works. |
| `echo`, `n`, `best_of` | Refused above the default | Only `false`, `1` and `1` are accepted. |

```json
{
  "id": "cmpl-...", "object": "text_completion", "created": 1765380000, "model": "qwen3.5-4b",
  "choices": [{"text": "return a + b", "index": 0, "logprobs": null, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12, "prompt_tokens_details": {"cached_tokens": 0}}
}
```

- The whole answer is text. Reasoning marks such as `<think>` and tool calls stay in `text`, because oiu does not look for them here.
- `finish_reason` is `length` when the token limit or the loop detector cut the answer off, and `stop` otherwise. After a loop, `"oiu_stop_detail": "loop"` stands next to it.
- A stream sends an object of the same type for each piece of text, then one with an empty `text` and the `finish_reason`, then the usage when the request asks for it, and then `data: [DONE]`. The `: waiting` lines are the same as in Chat Completions.
- `logprobs` has the older shape, with one list per property: `tokens`, `token_logprobs`, `top_logprobs` (an object per token that always holds the chosen token) and `text_offset` (where the token begins in `text`, counted in Unicode code points).
- The turn cache keeps the state at the start of the last line of the prompt. A request that changes only that line reuses everything before it.

### Completing in the middle

With a `suffix`, oiu puts the model's own tokens around both texts. For Qwen these are `<|fim_prefix|>`, `<|fim_suffix|>` and `<|fim_middle|>`. The answer also ends when the model writes one of these tokens, or a token that starts another file.

- **Supported:** Qwen3.5 and Qwen3.8, when the tokenizer of the checkpoint has the three tokens. `fill_in_middle` in `/v1/models` is then `true`. The quality differs much per model: Qwen3.8-27B fills gaps in code well, and Qwen3.5-4B does not.
- **Not supported:** all other models, including Qwen4. A request with a `suffix` then gets a 400 that names the model. Requests without a `suffix` keep working.
- **Tokens in `prompt`:** a client can write the tokens in `prompt` itself and send no `suffix`. For the supported models this gives the same prompt and the same answer.
- The turn cache keeps the state at the start of the line with the cursor. The text after the cursor comes later in the prompt, so the model reads it again on every request.

## `POST /v1/messages`

Serves the Anthropic Messages API using the same engine, queue, prompt renderer and [turn cache](../technical/architecture.md#turn-cache) as Chat Completions. The request body may be at most 32 MiB. `anthropic-version` and `anthropic-beta` headers are accepted and ignored.

| Field | Meaning |
|---|---|
| `model` | One of the listed IDs, or [another name](configuration.md#names) of the model. Unknown names get 404. |
| `max_tokens` | Required (at least 1). A value larger than the room after the prompt is cut down, not refused. |
| `system` | Optional string or array of `text` blocks, placed as the first `system` message. |
| `messages` | `user` and `assistant` messages. Content is a string or a list of blocks: `user` accepts `text`, `image` (`source.type = "base64"`, see [Inline images](#inline-images)) and `tool_result` (mapped to `tool` messages, including `text` and base64 `image` blocks); `assistant` accepts `text`, `thinking`, `redacted_thinking` (ignored) and `tool_use` (mapped to `tool_calls` with key order preserved). Remote `image` URLs, `document` and `compaction` blocks get 400. |
| `tools` | Anthropic `{name, description, input_schema}` definitions, converted to function tools with `input_schema` key order preserved. |
| `tool_choice` | `{"type": "none"}` leaves tools out of the prompt and `{"type": "auto"}` leaves them available. `{"type": "any"}` and `{"type": "tool", "name": "..."}` force the model family's opening tool-call prefix after any reasoning block finishes (requiring matching `tools`), and constrain the tool arguments of Hermes JSON families, Qwen XML families and Mistral 5 against the named tool's `input_schema`. |
| `thinking`, `output_config` | `thinking.type = "disabled"` turns thinking off. `"enabled"` or `"adaptive"` turns thinking on, using `output_config.effort` when sent (defaulting to `high`). When `thinking.budget_tokens` is set, the engine counts reasoning tokens and forces the model's end-of-thinking transition once the budget is used up so the model moves on to the answer. `output_config.format` supports `{"type": "text"}`, `{"type": "json_object"}`, and `{"type": "json_schema", "schema": {...}}` with the same JSON Schema constraint processor as Chat Completions and Responses. Without `thinking` or `output_config.effort`, the template's own default applies. |
| `stop_sequences` | Array of stop strings. Stops generation as soon as the answer text ends with one (even across token boundaries) without emitting the stop text, returning `stop_reason: "stop_sequence"` and `stop_sequence` set to the matched string. Text inside tool calls does not count. |
| `stream` | `true` streams Anthropic Server-Sent Events (`event:` and `data:` lines). `false` or missing returns one `message` JSON object. |
| `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty` | Sampling and penalty values, with the same defaults and overrides as Chat Completions. |
| `cache_control` | Accepted on the request, `system`, `tools` and message blocks; the turn cache matches automatically by prompt tokens. |
| `metadata.user_id` | Used as the tie-breaker `prompt_cache_key` when present. |

### Anthropic streaming and non-streaming responses

- Streaming sends HTTP 200 SSE headers immediately after admission, `ping` events every 15 seconds while waiting or reading the prompt, `message_start` with the expected `cache_read_input_tokens` and `input_tokens` split once the turn acquires the model lock and plans cache reuse, `content_block_start`, `content_block_delta` (`thinking_delta`, `signature_delta`, `text_delta`, `input_json_delta`) and `content_block_stop` for each block in index order, then `message_delta` and `message_stop`.
- Every `thinking` block carries a non-empty opaque `signature` (sent via `signature_delta` when streaming) so clients such as uio can replay turns. Incoming signatures are accepted without verification.
- `stop_reason` is `max_tokens` when the token limit or the loop detector cut the answer off, also when the answer has tool calls. Otherwise it is `tool_use` when the answer has tool calls, `stop_sequence` when a `stop_sequences` string matched (with `stop_sequence` naming the matched string), and `end_turn` in all other cases.
- A cut-off answer never holds a finished version of a call that was still open. In a stream, the `input_json_delta` events of that call stop where the model stopped, and its block closes before `message_delta`. A single JSON response leaves the call out.
- Usage splits uncached and cached prompt tokens so total input is their sum: `input_tokens` is `prompt_tokens - cached_tokens`, `cache_read_input_tokens` is `cached_tokens`, `cache_creation_input_tokens` is `0`, and `output_tokens` is the generated token count.

## `POST /v1/messages/count_tokens`

Validates the same fields as `POST /v1/messages` (without requiring `max_tokens`), renders and tokenizes the prompt without entering the generation queue or loading model weights, and returns `{"input_tokens": N}`.

## `POST /v1/responses`

Serves the stateless OpenAI Responses API using the same engine, queue, prompt renderer and [turn cache](../technical/architecture.md#turn-cache) as Chat Completions and Anthropic Messages. The request body may be at most 32 MiB. `previous_response_id` is refused with HTTP 400 (`invalid_request_error`), because the daemon is stateless and never writes conversation text outside the token cache. `store` is accepted and responses always report `store: false`.

| Field | Meaning |
|---|---|
| `model` | One of the listed IDs, or [another name](configuration.md#names) of the model. Unknown names get 404. |
| `input` | A string (one `user` message) or a non-empty array of items: `message` items (`system`, `developer`, `user`, `assistant`, with string content or `input_text`/`output_text` parts, plus base64 `input_image` parts in `user` messages), `reasoning` items, `function_call` items and `function_call_output` items (string or array of `input_text` and base64 `input_image` parts). Adjacent `reasoning`, assistant `message` and `function_call` items merge into one assistant turn. Remote `input_image` URLs, `input_file`, `compaction` and `compaction_trigger` items get 400. |
| `instructions` | Optional string, placed as the first `system` message when non-empty. |
| `tools` | Flat function definitions `{type: "function", name, description, parameters, strict}` (or `namespace` tool groups), converted with `parameters` key order preserved. |
| `tool_choice` | `"none"` leaves tools out of the prompt and `"auto"` leaves them available. `"required"` and `{"type": "function", "name": "..."}` force the model family's opening tool-call prefix after any reasoning block finishes (requiring matching `tools`), and constrain the tool arguments of Hermes JSON families, Qwen XML families and Mistral 5 against the named tool's `parameters` schema. |
| `reasoning` | `reasoning.effort` maps to the template's thinking switch or Qwen4 effort level, as in Chat Completions. Setting `reasoning.summary` (for example `"auto"`) also populates `summary` on `reasoning` output items. |
| `max_output_tokens` | The most tokens to generate (at least 1). Clamped to the room after the prompt. When omitted, the daemon's `max_output_tokens` setting (16,384 by default) applies. |
| `stop` | Optional string or array of strings matched across token boundaries without emitting the stop text. Text inside tool calls does not count. |
| `seed`, `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty` | Sampling and penalty values, with the same defaults and overrides as Chat Completions. |
| `text.format` | `{"type": "text"}`, `{"type": "json_object"}`, and `{"type": "json_schema", "name": "...", "schema": {...}}` are supported with the same JSON and JSON Schema constraint processor as Chat Completions. |
| `top_logprobs`, `include` | Setting `top_logprobs` (`0` to `20`) or `include: ["message.output_text.logprobs"]` returns per-token log probabilities (`token`, `logprob`, `bytes`, `top_logprobs`) on `output_text` parts, `response.output_text.delta`, and `response.output_text.done`. Enabling log probabilities skips MTP speculative decoding for that request so values come from exact single-token logits. |
| `stream` | `true` streams Responses Server-Sent Events (`event:` and `data:` lines). `false` or missing returns one `response` JSON object. |
| `prompt_cache_key` | Tie-breaker key for the turn cache. |
| `previous_response_id` | Refused with HTTP 400 (`invalid_request_error`). Send the full `input` on every request. |

### Responses streaming and non-streaming responses

- Output items appear in order: `reasoning` (`type: "reasoning"`, `content: [{type: "reasoning_text", text}]`, plus `summary` when `reasoning.summary` was requested), `message` (`role: "assistant"`, `content: [{type: "output_text", text, annotations: []}]`) and `function_call` (`call_id`, `name`, `arguments`). If nothing was generated on a normal stop, one empty assistant `message` item is emitted so `output` is never empty.
- Streaming sends `response.created` and `response.in_progress` immediately after admission, `: waiting` comments every 15 seconds while waiting or reading the prompt, per-item lifecycle events (`response.output_item.added`, delta and done events for reasoning, text and function call arguments, and `response.output_item.done`), and finishes with `response.completed` (or `response.incomplete` with `incomplete_details.reason = "max_output_tokens"` when the token limit or the loop detector cut the answer off). A function call that was still open then gets no done events, and `output` leaves it out. Post-stream failures send `response.failed` with `response.error`.
- Usage reports `input_tokens`, `output_tokens`, `total_tokens`, `input_tokens_details.cached_tokens` and `output_tokens_details.reasoning_tokens`. Pre-stream errors use the OpenAI error envelope below.

## `POST /v1/embeddings`

Serves OpenAI-compatible embeddings for embedding checkpoints (listed in `/v1/models` with `capabilities.embeddings: true`). Embedding requests share the GPU queue with chat requests so they never run concurrently on the GPU. When memory allows, one embedding model stays loaded alongside the active chat model and unloads on its own `unload_after` timer; when memory is tight, it replaces the chat model. Chat requests sent to an embedding model, and embedding requests sent to a chat model, receive HTTP 400.

| Field | Status | Meaning |
|---|---|---|
| `model` | Honoured | Must be one of the listed embedding model IDs. Unknown IDs get 404; chat models get 400. |
| `input` | Honoured | A non-empty string, an array of non-empty strings, an array of token IDs, or an array of token-ID arrays. Any input above the model's `max_position_embeddings` gets 400. The number of inputs has no limit of its own: they run in groups of similar length, so short texts are not padded to the length of a long one. |
| `encoding_format` | Honoured | `"float"` (default) returns JSON arrays of floats; `"base64"` returns little-endian IEEE 754 float32 bytes encoded in base64. Other values get 400. |
| `dimensions` | Honoured | Optional positive integer (`<=` the model's hidden size) that truncates each vector before L2 normalisation when the checkpoint normalises embeddings. |
| `user` | Ignored | Harmless metadata accepted without changing output. |

Unknown fields are refused with HTTP 400. The response is an OpenAI `list` object with `data` (`object: "embedding"`, `index`, `embedding`), `model` and `usage` (`prompt_tokens`, `total_tokens`).

## `POST /v1/oiu/load`, `POST /v1/oiu/unload`, and `GET /v1/oiu/metrics`

Local management and observability endpoints exposed on the Unix socket only. Requests to these paths on HTTPS or plain HTTP listeners receive HTTP 404 (`not_found`). `load` and `unload` serialize through the shared GPU queue so they never race with active generation, and both return HTTP 503 (`server_shutting_down`) once the daemon starts stopping.

### `POST /v1/oiu/load`

Loads a configured chat or embedding model into memory ahead of the first request.

- Request body: optional JSON object `{"model": "<id>"}`. When the daemon serves a single model, the body may be empty or `{}`. When several models are configured, `model` is required (missing gets 400; unknown gets 404).
- Behaviour: if the model is already loaded, returns immediately with `already_loaded: true` and `load_seconds: 0`. Otherwise waits for its turn in the queue and loads the model (releasing any incompatible loaded chat model first, and persisting its prompt cache when enabled). Disconnecting while waiting in the queue cancels the load.
- Response (`200 OK`):

```json
{"status": "loaded", "model": "Qwen3.5-4B-OptiQ-4bit", "already_loaded": false, "load_seconds": 3.412}
```

### `POST /v1/oiu/unload`

Persists the in-memory prompt cache to disk when enabled and drops loaded chat and embedding weights without stopping the daemon.

- Request body: optional JSON object `{"if_idle": true}` (empty body or `{}` defaults to `if_idle: false`).
- Behaviour: when `if_idle` is `true` and a request is currently running or queued, returns HTTP 409 (`server_busy`) immediately without waiting. When `if_idle` is `false`, waits for active work to finish and then unloads. If no model is loaded, returns `200 OK` with `"model": null`.
- Response (`200 OK`):

```json
{"status": "unloaded", "model": "Qwen3.5-4B-OptiQ-4bit"}
```

### `GET /v1/oiu/metrics`

Exports live daemon state and aggregate operational counters (requests, tokens, cache decisions, disk bytes read and written by kind, MTP drafts, copies, loop stops, model loads, peak memory, and memory pressure events) without loading model weights or resetting idle timers. Never contains prompt or answer text.

- Default response (`200 OK`): Prometheus / OpenMetrics text exposition format (`text/plain; version=0.0.4; charset=utf-8`).
- JSON response (`Accept: application/json`): returns the structured daemon state and counters JSON snapshot.

## Errors

OpenAI endpoints use `{"error": {"message": "...", "type": "...", "code": "..."}}`. Anthropic endpoints (`/v1/messages` and `/v1/messages/count_tokens`) use `{"type": "error", "error": {"type": "...", "message": "..."}}` with Anthropic error types (`invalid_request_error` for 400 and 413, `authentication_error` for 401, `not_found_error` for 404, `rate_limit_error` for 429, `overloaded_error` for 503 and `api_error` for 500) and include `"prompt is too long"` in the message for context-window rejections. Post-stream Anthropic errors go out as `event: error`.

| Case | Status | Code |
|---|---|---|
| The body is not valid JSON, or a field is wrong | 400 | `invalid_request_error` |
| The prompt does not fit the context window | 400 | `context_length_exceeded` (uio recognises this code) |
| Missing or wrong API key on an HTTPS or plain HTTP port | 401 | `invalid_api_key` |
| Request with an `Origin` header or non-loopback `Host` header on a plain HTTP port | 403 | `forbidden` |
| Unknown model | 404 | `model_not_found` |
| Short model name that fits two owners | 400 | `ambiguous_model` |
| Unknown path (or `/v1/oiu/load`, `/v1/oiu/unload`, or `/v1/oiu/metrics` on an HTTPS or plain HTTP port) | 404 | `not_found` |
| `POST /v1/oiu/unload` with `if_idle: true` while a request is running or queued | 409 | `server_busy` |
| The body is larger than 32 MiB | 413 | `request_too_large` |
| The queue is full | 429, with `Retry-After: 5` | `queue_full` |
| Too many failed authentication attempts from one peer IP (more than 10 failures within 60 seconds on HTTPS or plain HTTP) | 429, with `Retry-After` | `rate_limit_exceeded` |
| The new tokens of the prompt do not fit in the memory the Mac has left, even with every cached prompt out of memory | 503, with `Retry-After: 30` | `insufficient_memory` |
| The new tokens do not fit after the request waited its turn, checked against the cached prompts as they are then, which can come after the stream started | 503, with `Retry-After: 30` | `insufficient_memory` |
| The GPU ran out of memory while the daemon read the prompt or generated, which can come after the stream started | 503 | `insufficient_memory` |
| The daemon exits under critical memory pressure (before or during generation) | 503, with `Retry-After: 5` (or final stream error event) | `memory_pressure` |
| The daemon was asked to stop (`oiu unload`, or launchd stopping the service), and the request had not started | 503, with `Retry-After: 1` | `server_shutting_down` |
| The checkpoint cannot be loaded, for example because its layout is not supported. The log and `oiu status` show the reason | 500 | `server_error` |
| Any other failure | 500 | `server_error` |

The daemon checks the request, renders the template, counts the tokens and takes a place in the queue before it sends the status line. So these errors get a proper status code. A waiting request does not wait for that: it gets its status line at once, even while another request runs. An error after a stream has started goes out as a final error event (`data:` with an `error` object on Chat Completions, `event: response.failed` with `response.error` on Responses, or `event: error` on Anthropic Messages), and then the connection closes. A request that is generating when critical memory pressure starts stops after its current token and ends with a `memory_pressure` error event (`server_error` / `code: "memory_pressure"` on Chat Completions, `response.failed` with `error.code: "memory_pressure"` on Responses, and `event: error` with `type: "overloaded_error"` and `code: "memory_pressure"` on Anthropic Messages) instead of `finish_reason` `length`, so clients such as uio discard the partial turn and retry.

## Queue and cancellation

One request runs at a time. The server reserves places in the order requests pass validation. Up to `queue_size` other requests can wait (default 32). `oiu status` shows how many wait and what the running request does. A reservation counts while the server sends streaming headers. A client that disconnects leaves the queue, or stops its request between prefill chunks or between tokens.

The daemon never runs a request again by itself. A client decides when to retry:

- An error before the response starts (an HTTP status other than 200) means the request did no work. It is safe to send again after `Retry-After`.
- An error event or a closed connection after the stream has started means part of the answer was already sent. A retry generates a new answer, which can repeat a tool call that the client has already run. Retry only when the partial answer held no tool call, or let the user decide.
- A retry of the same conversation costs little, because the turn cache still holds the prompt.
