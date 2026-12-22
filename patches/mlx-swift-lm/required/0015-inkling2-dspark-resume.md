# Resume the Inkling 2 DSpark draft across turns

Applies after `required/0014`. Changes `Libraries/MLXVLM/Models/Inkling2DSpark.swift` and `Tests/MLXLMTests/Inkling2Tests.swift`.

## Why

oiu keeps the state of a drafter with the cached prompt, and continues it when the next turn reuses that prompt. It needs `ResumableMTPDrafterModel` for this, which `Inkling2DSparkDraftModel` did not adopt. Its drafts then stopped after the first request of a conversation.

## The change

The draft model adopts `ResumableMTPDrafterModel`:

- `finalizeDrafterState` drops the row of the last token. The saved state then has the same length as that of the Qwen drafters, which stay one token behind their target.
- `resumeDrafterState` appends the target features of that token and of the new prompt tokens. It returns `false` when the saved state or the features do not fit, and the caller then decodes without drafts.

The draft reads only target features, so it needs no tokens to resume.

## Checks

- `draftResumes` in `Inkling2Tests` compares a resumed draft with one that read the whole conversation at once.
- On the Mac mini (M6, 32 GB), `PromptCacheCorrectnessTests.mtpDraftsAndRetainedMemoryMatchFresh` passes with `Inkling-2-Mini-oQ4e-mtp`. In a live conversation with tool calls, the second and third turn reused the cached prompt and kept drafting (46 of 55 and 50 of 52 drafts accepted).

Drafting is off by default for Inkling 2 in oiu, because it makes decoding slower ([performance](../../../docs/technical/performance.md#inkling-2-on-the-mac-mini-m6-32-gb)).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
