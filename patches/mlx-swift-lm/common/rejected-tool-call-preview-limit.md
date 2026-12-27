# Raise rejected tool call preview limit

Applies to `vendor/mlx-swift-lm`, on its own.

## Why

When a model writes something shaped like a tool call that does not parse, `oiu` forwards `RejectedToolCall.rawTextPreview` to the client as normal content so the answer stays complete. With the default limit of 32 KB, `mlx-swift-lm` cuts the middle out of a longer rejected tool call and sets `isPreviewTruncated`, silently corrupting the client's text.

## The change

Raise `RejectedToolCall.defaultPreviewByteLimit` from 32 KB to 16 MB so the full rejected text is kept for normal model generations.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
