# Default sampling sorts the whole vocabulary twice per row

| | |
| --- | --- |
| Expected impact | Medium to high for sampled requests |
| Confidence | High on the two sorts, medium on the time |
| Size of the change | Medium |
| Affects | Requests that sample with both `top_p` and `top_k`, which is the default on Qwen |

## Problem

Top-p sorts all 248,320 logits (the scores of the possible next tokens). Top-k then uses `argPartition`, which sounds cheaper. But MLX runs a partition on the GPU as a full sort. So each row is sorted twice to keep at most 20 tokens.

Each verify row and each draft row pays this. The draft head computes only 65,536 common tokens plus the special tokens, but its row is filled up to the full width before it is sorted. A copy of 15 tokens sorts 16 rows twice.

## Where

- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/Evaluate.swift:638-667`: `applyTopP` and `applyTopK`.
- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/sort.cpp:345`: "We direct arg partition to sort for now".
- `vendor/mlx-swift-lm/Libraries/MLXLMCommon/Models/Qwen4Exp.swift:3375-3398`: the draft head fills its row to the full width.
- `Sources/OIUEngine/EngineLoading.swift:65`: requests without sampling values get those of the checkpoint. Qwen4 and Qwen3.8 ship temperature 1.0, `top_p` 0.95 and `top_k` 20.

## Expected impact

Calculated from memory traffic alone, so these are lower limits:

| Round | Traffic | Time at 113 GB/s |
| --- | --- | --- |
| One draft (3 rows) | about 190 MB | about 1.7 ms of 31 ms (5%) |
| Copy of 15 tokens (16 rows) | about 1 GB | about 9 ms |

The benchmark requests use temperature 0, so most documented speeds do not show this cost. The Qwen4 story runs at 55.3 tokens per second at temperature 0 and at 50.8 at 0.7 (measured). Part of that gap can come from drafts that are accepted less often.

## Possible solutions

1. **Sort once.** The last `k` entries of the sorted order are the top-k. Apply both limits in sorted order and write back once. This halves the cost and is a small patch.
2. **Select only the top `k` with a small kernel**, and apply top-p inside that set. This removes both sorts. The kept set is the same, except for rounding at the edge of top-p.
3. **Sample a draft over its real columns** and map the index back afterwards. This cuts the sort of the draft to about a quarter. It combines with 1 or 2.

**Risk.** Ties and rounding at the edge can change the kept set. Compare the kept sets with the current code. A fixed `seed` can give another answer.

## How to measure

Time the sampler alone on 1, 2, 8 and 16 rows of 248,320 values. This needs no model. Then compare the edit request at the default temperature with temperature 0.

## Plans

No plan covers this. The rejected "drafting over the whole vocabulary" was about computing the scores of the head, not about sorting them.
