# Load Qwen4 without a regular expression per tensor name

## Why

A Qwen4 load renames the tensors of the checkpoint and collects single experts into one tensor. Both steps matched every tensor name with a regular expression. Swift compiles such an expression again each time the line runs, so thousands of names cost about 0.2 s per load.

## The change

`checkpointName` and `qwen4ExpSwitchExperts` first look for the fixed part of the name (`.ngram_embedding.shard_` and `.mlp.experts.`). Only names with that part go through the regular expression. The resulting names are the same.

## Checks

`Qwen4ExpTests` loads checkpoints with both kinds of names. `comparisons/load-bench.sh` measures the load.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
