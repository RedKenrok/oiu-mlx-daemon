# An embedding batch runs as one padded pass without a limit

| | |
| --- | --- |
| Expected impact | High for embedding batches, none for chat |
| Confidence | High on the code, medium on the peak memory |
| Size of the change | Small to medium |
| Affects | `POST /v1/embeddings` with several inputs |

## Problem

All inputs of a request go through the model in one pass. Each input is padded to the length of the longest one. One long text therefore makes every short text as expensive as itself. The attention mask grows with the number of inputs times the length squared.

There is no limit on the number of inputs. The batch must fit in memory next to a loaded chat model, but the check for loading both models counts only the weights.

## Where

- `Sources/OIUEngine/EmbeddingEngine.swift:100-116`: the padding and the single model call.
- `Sources/OIUProtocol/Embeddings*.swift`, `parseInputs`: no limit on the number of inputs.
- `vendor/mlx-swift-lm/Libraries/MLXEmbedders/Models/Qwen3.swift:280-290`: the mask.

## Expected impact

Calculated for 100 inputs, one of 8,000 tokens and 99 of 200: the inputs hold 27,800 tokens, but the model reads 800,000. That is about 29 times more. The mask alone takes 6.4 GB. An MLX error outside a request handler ends the process, and the embedding call seems to install no such handler.

## Possible solutions

1. **Sort the inputs by length and split them into groups** with a limit, such as 16,384 padded tokens per group. Evaluate each group, and then restore the order.
2. **Install an MLX error handler**, and answer 503 when memory runs out. Do this in addition to 1.
3. **Tokenise before taking the GPU slot.** The tokenizer now runs while the slot is held.

**Risk.** Other padding can change the last bits of a vector. Repeat the comparison with `mlx_embeddings`.

## How to measure

Total time and peak memory for 100 inputs of mixed length, before and after.

## Plans

No plan covers this. The batching feature request is about chat requests.
