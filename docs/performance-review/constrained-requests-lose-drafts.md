# Forced tool calls, JSON output and log probabilities turn drafts off

| | |
| --- | --- |
| Expected impact | High per affected request, low to medium overall |
| Confidence | High on the code path, medium on the gain for JSON |
| Size of the change | Small to large, per solution |
| Affects | `tool_choice` with `required` or a name, `response_format`, and `logprobs` |

## Problem

These requests run without MTP and without copies for the whole answer. For `tool_choice`, this is more than needed. The forced part is only a few tokens at the start, and the processor does nothing after it.

These requests also lose the overlap between CPU and GPU. `didSample` reads each token back from the GPU at once. The CPU then builds the next step while the GPU has nothing to do. This also happens during free reasoning. Only a forced opening of a tool call without a schema, and Muse Glimmer's calls, stop reading once the forced part is done.

## Where

- `Sources/OIUEngine/EngineSession.swift:185-194`: `(request.logprobs || hasOutputConstraint) ? nil : ...`.
- `Sources/OIUEngine/StructuredOutputProcessor.swift` and `Sources/OIUEngine/ToolArgumentsConstraintProcessor.swift`: every `didSample` that starts with `token.item(Int.self)`.

## Expected impact

Decode speeds in tokens per second, measured on requests without constraints:

| Model | With drafts | Without drafts |
| --- | --- | --- |
| Qwen4 | 55 to 130 | about 43 |
| Qwen3.8-27B | 14.3 to 27.7 | about 7.9 |

uio normally sends `tool_choice: auto`, which is not affected. Other clients and the native schema mode of uio are.

## Possible solutions

1. **Allow drafts for `required` and a named tool.** The processor must then support draft replay.
2. **Allow drafts with `logprobs`.** The MTP iterator already records log probabilities. First check that the values match, because wider steps round differently.
3. **Allow drafts inside JSON.** The automaton is a value type, so a copy of it can check the drafts. Its cost per token must fall first (see [the JSON report](json-constraint-cost-per-token.md)).

**Risk.** All of these change the step width, so rounding can change near ties. The comment in the code says that single-token logits are intended here.

## How to measure

Decode speed of one tool request with `auto` and with `required`, on Qwen4 and Qwen3.8.

## Related work

A new model family with forced calls and JSON output inherits this cost.
