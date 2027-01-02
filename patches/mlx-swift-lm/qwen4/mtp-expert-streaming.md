# Stream the experts of the MTP head of Qwen4

## Why

See [common/mtp-expert-streaming](../common/mtp-expert-streaming.md). The experts of the head of Qwen4-35B-A3B take 0.45 GB.

## The change

- `Qwen4ExpMTPDraftModel` and `Qwen4MoEMTPDraftModel` list the layers of the head (`ExpertStreamingModel`).
- The head runs the same decoder layer as the model. Its compiled traces therefore already end after the router while experts are on the SSD, and are built again when that changes ([qwen4/expert-streaming](expert-streaming.md)).

With all experts of the head in memory, nothing changes.

## Results

What it gains or costs is not measured. The head reads a prompt in steps of 512 tokens, also when the model takes longer steps, and each step uses many of its experts.

## Checks

`ExpertStreamingTests.testHeadDoesNotDependOnTheSlots` runs two turns with up to three drafts per step, with 4, 7 and all 16 experts of the head in memory, and changes that number between the turns. The answers, the numbers of drafts and the caches of the head are the same bit for bit as without streaming.

## Upstream note

The change depends on [qwen4/expert-streaming](expert-streaming.md).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
