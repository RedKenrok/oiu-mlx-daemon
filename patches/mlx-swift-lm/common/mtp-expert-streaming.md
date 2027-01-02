# Load a draft model with only some experts in memory

## Why

An MTP head is a small extra layer that guesses the next tokens. It loads as a model of its own (`MTPDrafterModelFactory`), and that load ignored `expertMemoryBytes`. So the experts of a head never left memory, also when those of the model did.

## The change

- `MTPDrafterModelFactory` passes `expertMemoryBytes` to `loadWeights`. A draft model then gets an `ExpertStreaming` of its own, which `expertStreaming(of:)` returns. Without `expertMemoryBytes`, nothing changes.
- `canStreamExperts(of:)` tells whether a model lists experts that can leave memory. `expertStreaming(of:)` cannot tell that for a model that loaded all of them.

The caller resizes both models and sets `onReadFailure` on both. No change in the order of the GPU work is needed: each `ExpertStreaming` remembers the outputs that read its own slots, and waits for those before it replaces an expert.

## Results

What it gains or costs is not measured.

## Checks

The tests of [qwen4/mtp-expert-streaming](../qwen4/mtp-expert-streaming.md) and [mistral/mtp-expert-streaming](../mistral/mtp-expert-streaming.md). The test `headExpertsKeepTheAnswers` of oiu loads both small checkpoints through the factory.

## Upstream note

The change depends on [common/expert-streaming](expert-streaming.md), and is as general.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
