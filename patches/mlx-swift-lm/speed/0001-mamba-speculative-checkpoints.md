# Stacked speculative checkpoints for MambaCache and chained drafter state

Applies on top of `required/`. Generic infrastructure shared by Qwen3.5 (`speed/0002`) and Qwen4 (`speed/0003`) wide verify.

## Why

Verifying more than one draft token in a single forward pass on hybrid recurrent models requires saving a recurrent and convolution checkpoint after every kept token count in the verify step, and tracking how many chained draft tokens the drafter appended so commit can trim them cleanly.

## The change

- **`MambaCache.saveSpeculativeCheckpoints`.** Stores a stack of recurrent and convolution states across kept token counts, restores the exact slice with `.take(...)` (so cached entries do not pin the whole stack buffer), and preserves earlier checkpoints for end-of-generation rewinds.
- **Multi-token rewind and drafter tracking.** Extends `rewindSpeculativePromptCache` for multi-token rewinds and adds `MTPDrafterState.chainedAppended`.

## Checks

Verified by `Qwen35MTPTests.verifyCheckpointsRewindToEveryToken` (`speed/0002`) and `Qwen4MoETests.testVerifyCheckpointsRewindToEveryToken` (`speed/0003`).

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
