# Keep the Qwen4 n-gram table in the checkpoint file

Applies after `required/0007`.

## Why

Qwen4-35B-A3B-oQ4e-mtp stores its 12.8 GB n-gram table as 128 row shards (`ngram_embedding.shards.N`). Joining and re-splitting by head creates new arrays in memory that cannot stay file-backed, pushing a 32 GB Mac to 31 GB within seconds of loading.

## The change

- **The checkpoint.** `prepareCheckpoint` renames `ngram_embedding.shards.N` to `ngram_embedding.N` without copying data and validates shard and row counts.
- **The lookup.** `shardedLookup` groups hashed rows by shard using flat shard-indexed arrays, looks up each shard's rows in its own file-backed table, and restores row order.
- **The scale.** Keeps scalar `weight_scale` on the module and multiplies lookup outputs instead of copying every shard. FP8 tables and checkpoints without shard tensors keep their existing paths.

## Results

On the Mac mini (M6, 32 GB) with Qwen4-35B-A3B-oQ4e-mtp, post-load footprint drops from 31 GB to 19–21 GB with no swap growth.

## Checks

`Qwen4ExpTests` (`testFileBackedTablesMatchResidentOnes`) and `Qwen4MoETests` pass.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
