# The pinned MLX has a known slowdown per operation

| | |
| --- | --- |
| Expected impact | Low to medium for decode |
| Confidence | High on the cause, medium on the size |
| Size of the change | Medium |
| Affects | Every operation of every model |

## Problem

oiu uses MLX 0.32.5. In this version, MLX does extra bookkeeping for each GPU operation:

- It looks up two commit limits by name, each with a lock and a search in a map.
- It takes the lock of the memory allocator to check the memory limit.
- It builds a set and adds one completion handler per operation.

An upstream issue reports about 1 µs of extra time per operation in 0.32.5.

## Where

- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/device.cpp:567-572`: `needs_commit`.
- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/config.cpp`: `get`.
- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/eval.cpp:47, 70`: the set and the completion handler.
- `vendor/mlx-swift/Source/Cmlx/mlx/mlx/scheduler.cpp`: `wait_for_capacity`.

## Expected impact

Upstream has fixed these points:

| Pull request | Change | In v0.33.0 |
| --- | --- | --- |
| [5024](https://github.com/ml-explore/mlx/pull/5024) | Faster lookup of settings | Yes |
| [5039](https://github.com/ml-explore/mlx/pull/5039) | No lock for the memory limit | Yes |
| [5028](https://github.com/ml-explore/mlx/pull/5028) | A smaller set | Yes |
| [5174](https://github.com/ml-explore/mlx/pull/5174) | One completion handler per command buffer | No, merged later |

A step of 1,000 to 2,000 operations would save roughly 0.1 to 2 ms (calculated, with an assumed number of operations). A Qwen4 verify step takes about 28.5 ms. Small models gain relatively more.

## Possible solutions

1. **Move to MLX 0.33.0 when mlx-swift does**, and check the two patches in `patches/mlx/` again. The main branch of mlx-swift still uses 0.32.5.
2. **Backport the pull requests as patches.** The first three are small. Number 5174 changes how long buffers live, so it carries more risk.
3. **Backport only the cached commit limits and a memory check without a lock.** This is the smallest step.

**Risk.** Only bookkeeping changes in these pull requests. A full version change can alter kernels, so it needs all checks in [correctness](../technical/correctness.md).

## How to measure

Profile a decode and look for `needs_commit`, `config::get`, `wait_for_capacity` and `addCompletedHandler`. Remove [the coverage counters](coverage-in-release-builds.md) first, because they inflate these functions.

## Plans

The INT8 plan mentions MLX 0.33.0 only for its INT8 path. An update of MLX solves this report and [the Gated DeltaNet report](gated-delta-kernel-is-outdated.md) together.
