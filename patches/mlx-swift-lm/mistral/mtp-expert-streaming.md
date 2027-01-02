# Stream the experts of the MTP head of Mistral 5 Nano

## Why

See [common/mtp-expert-streaming](../common/mtp-expert-streaming.md). The experts of the head take 1.71 GB. In the layers of the model, that is the room of about 18 experts per layer.

## The change

`NemoChonkMTPDraftModel` lists the one layer of the head (`ExpertStreamingModel`). That layer is the same `NemoMoE` as in the model, so it already runs with some of its experts in memory ([mistral/expert-streaming](expert-streaming.md)).

With all experts of the head in memory, nothing changes.

## Results

What it gains or costs is not measured. In oiu, the head usually reads a prompt in steps of 512 tokens, also when the model takes longer steps, and each step uses many of its experts.

## Checks

`NemoChonkVisionTests.predictionDoesNotDependOnTheExpertsInMemory` runs two turns with 2, 3 and all 8 experts of the head in memory, and changes that number between the turns. The answers, the numbers of drafts and the caches of the head are the same bit for bit as without streaming.

## Upstream note

The change depends on [mistral/expert-streaming](expert-streaming.md) and [mistral/mtp-resume](mtp-resume.md).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
