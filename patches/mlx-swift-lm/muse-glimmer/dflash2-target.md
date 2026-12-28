# Draft for Muse Glimmer

## Why

Meta ships a DFlash 2 draft model for Muse Glimmer 1.5 30B. It reads the outputs of some layers of Muse Glimmer, which the model did not give out.

## The change

`MuseGlimmer` returns the outputs of the layers that a drafter asks for, for every token of the prompt and of the answer. It implements `DFlash2Target` (`common/dflash2-drafts`): the draft reads the token embeddings before `embed_norm`, and uses the vocabulary head without the output multiplier and the soft cap, as the draft was trained. Without a drafter, the model does the same work as before.

## Results

With Meta's draft model, Muse-Glimmer-1.5-30B-oQ4e writes prose at 13 to 22 and file edits at 54 to 56 tokens per second instead of 9 on the Mac mini (M6, 32 GB). [Performance](../../../docs/technical/performance.md#muse-glimmer-with-a-draft-model) has the table.

## Checks

`DFlash2MuseGlimmerTests` uses a tiny model with random weights. It checks that the answer equals the greedy answer without drafts, that a warm cache continues like a cold one, also after copied drafts and a stop at any token, that rows waiting for a draft give the same drafts as rows read at once, that the features do not depend on the prompt step, and that a draft layer reads only the rows inside its window.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
