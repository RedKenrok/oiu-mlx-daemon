# Synthetic uio requests for chat template tests

Ten request bodies in the shape uio POSTs to `/v1/chat/completions`. There are no recorded conversations, so they are built by hand from uio's source. Each file can be fed to a template renderer as is: `messages`, `tools`, `reasoning_effort`.

Things about the real uio shape that matter for the template comparison:

- uio has one tool, `bash`. The system message is always one short sentence. The real instructions are in the first user message.
- Assistant messages always have `content` as a string (`""` when only tools are called), never `null`. `tool_calls[].function.arguments` is a JSON string.
- Tool messages carry a JSON string with `status`, `output`, `exit_code`, and optionally `bytes` and `duration_ms`.
- uio can insert a `system` message in the middle of a conversation (see conv10). Qwen templates may reject a system message that is not first.
- `arguments` is a string. Python `apply_chat_template` needs a dict for Qwen templates, so the daemon must parse it before rendering (the tests should do the same on both sides).
- uio does not replay reasoning by default. `reasoning_content` only appears when the provider lists it in `replay_fields` (conv09 does this).
- `tool_choice` is `"auto"` whenever tools are sent. `parallel_tool_calls` and `prompt_cache_key` are only sent when the provider is configured for them. `reasoning_effort` is only sent when an effort is set.

## Files

| File | Covers |
|---|---|
| conv01 | One user message, no tools (`tool_support = unsupported`, so no `tools` and no `tool_choice`). Context says tool access is revoked. |
| conv02 | First agent turn with the full first message (AGENTS.md, skills, sandbox, delegation, checks) and the tool. `reasoning_effort: "high"`. |
| conv03 | Four step loop. Assistant text next to tool calls, multi-command call with labelled results, a heredoc patch, no effort. |
| conv04 | Parallel tool calls: three calls in one assistant message, then two more. Tool results with pretty-printed JSON. `reasoning_effort: "medium"`. |
| conv05 | Unicode: French accents, Japanese and Chinese text, emoji in the request, arguments and output. `prompt_cache_key` set. |
| conv06 | Output edge cases: long output cut with an omitted-bytes marker, empty output, error output (exit 1, exit 7, exit 3), timed out command, refused call (`not_run`, as a plain tool message), minified JSON label, binary output note. |
| conv07 | Subagent: same system message and tool as the primary agent, but the first message has no delegation text and no checks, and uses `Agent request`. `reasoning_effort: "high"`, no `parallel_tool_calls`. |
| conv08 | Twenty agent steps, 42 messages, about 11,400 tokens (45,600 characters of messages and tools, 4 characters per token). Code, test output, diffs, heredocs, a build error. |
| conv09 | Two user turns in one conversation (second has a "Context changes" notice), final text answer between runs, and `reasoning_content` on every assistant message (the `replay_fields` variant). |
| conv10 | Recovery paths: call with invalid arguments (`commands` is a string), `not_run` result, `unknown` result, mid-conversation `system` message ("The previous run was interrupted..."). |

## Copied from uio

- System text: `internal/prompt/prompt.go` (`System`).
- Tool description and JSON schema, with `maxItems: 8`: `internal/prompt/prompt.go` (`toolDescription`, `ToolSchema`). Wrapped as a strict function tool by `internal/projection/chat.go` (`tools`).
- First message layout and text (environment line, shared guidance, Bash guidance, macOS sed line, AGENTS.md block, skill catalog heading, sandbox text, delegation text, checks text, request labels): `internal/prompt/context.go`, `internal/prompt/request.go`, `internal/core/values.go`.
- Message shapes (assistant with empty content, tool calls, tool messages, system notices): `internal/projection/chat.go`, `internal/provider/openaichat/provider.go`, `internal/core/notice.go`.
- Tool result format (labels like `[1/3] cmd (exit 0, 0.0 s)`, the `status/output/exit_code/bytes/duration_ms` JSON, `not_run` and refusal texts, minified label, timeout label): `internal/core/commands.go`, `internal/core/types.go`, `internal/core/tools.go`, `internal/tools/bash/bash.go`.
- Omitted-bytes marker: `internal/tools/bash/capture.go`. Invalid-arguments text: `internal/tools/bash/bash.go`.
- Request field order (sorted keys) and optional fields: `internal/provider/openaichat/provider.go`. Compared with the real captures in `testdata/openai-chat` and `testdata/openai-chat/interrupt-append`.

## Approximations

- Model name `qwen3.5-4b`, `max_tokens` 16384 and the child model name `oiu/qwen3.5-4b` are chosen for this project. uio sends the model's output limit as `max_tokens`, which for oiu is the served window.
- The project (a Go job queue called tidepool), AGENTS.md, skills, all file contents, command output, diffs and test results are invented. The AGENTS.md is shortened.
- Tool call IDs are made up (`call_...`). The daemon will make its own.
- `arguments` strings use the spacing of Python's `json.dumps` (`", "` and `": "`), which is how the local fixtures in `testdata/openai-chat` look. Real spacing depends on what the daemon returns.
- `duration_ms` and `bytes` are estimates. The sandbox text uses network mode `proxy` with the default hosts and a short hidden-file list.
- Parallel tool calls: uio's own tool takes a list of commands, so models mostly use one call with several commands. Several `tool_calls` in one message still happens (the local fixtures test it), so conv04 uses it.
- The omitted-bytes sizes in conv06 are plausible, not computed from a real token limit (the uio default was not checked).
- `parallel_tool_calls`, `prompt_cache_key` and `reasoning_effort` vary between files on purpose. A real oiu provider config would fix them.
