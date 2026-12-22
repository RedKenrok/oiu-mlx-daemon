# Allow `</parameter>` inside a Qwen XML tool-call argument

Applies to the library on its own. It does not touch Qwen4.

## Why

Qwen3.5 and Qwen4 write tool calls as `<function=NAME>`, then `<parameter=KEY>`, the value and `</parameter>` for each argument. `QwenXMLPayloadScanner` ended a value at the first `</parameter>`. Some values contain that text, for example a command or a file that mentions the tag. The rest then did not parse, and the whole call was rejected and passed on as text. Qwen4's own parser (`qwen4_detector.py` in the checkpoint) keeps such a value.

## The change

A value now ends at the first `</parameter>` that the structure follows: whitespace and then the next `<parameter=`, the `</function>` close, or the end of the text so far. A `</parameter>` followed by other text stays in the value. A value with no such close still never becomes a call.

## Checks

`XMLFunctionParserLiteralCloseTests` parses a value with the literal inside, rejects a stray close without a real one, and streams a call one character at a time through `ToolCallProcessor`. The existing parser, processor and recovery tests pass unchanged.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
