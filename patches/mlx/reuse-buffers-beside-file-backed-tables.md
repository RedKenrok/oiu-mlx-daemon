# Keep MLX's buffer cache beside file-backed tables

Applies to MLX itself (the submodule of mlx-swift), on its own.

## Why

MLX counts buffers that wrap memory the caller owns, such as a file-backed lookup table, as active memory. Before it makes a new buffer, MLX frees cached buffers while active memory is above 0.95 of the GPU working set. Qwen4's 13.3 GB n-gram table stays in the checkpoint file, but it is counted. So on a 32 GB Mac that limit was always passed, the cache stayed empty, and every step made new Metal buffers. A CPU sample of an MTP decode showed 85 of 1,116 samples in making new Metal buffers.

## The change

The allocator counts the bytes of buffers made by `make_buffer` (which wraps caller-owned memory) in a new `external_memory_`, and `release` subtracts them again. `malloc` leaves them out when it decides whether to free cached buffers. The cache cannot reuse those buffers anyway. Active memory and the memory limit still count them.

## Checks

`release` asserts that the new counter never drops below zero, and `malloc` asserts that it is never larger than active memory, of which it is a part. Release builds set `NDEBUG`, which removes the asserts, but the tests build in Debug:

- oiu's `HardeningTests.wrappedMemoryIsCountedOutWhenItIsFreed` wraps page-aligned memory, frees it, lets MLX copy memory it cannot wrap, frees that too, and then allocates, three times over. A counter that does not go back down, or goes down twice, stops the test process.
- `make test-vendor` runs `FileBackedEmbeddingTests` against the patched MLX. They load, replace and free file-backed tables, also after a failed load.

## Results

Together with a Release build that defines `NDEBUG`, which turns off MLX's debug checks, MTP decode on the Mac mini (M6, 32 GB) became 8 to 11% faster (`docs/technical/performance.md`).

## Upstream note

This patch excludes every buffer from `make_buffer` when MLX decides whether to empty its buffer cache. That is right for a file mapping of which the GPU reads a few rows, and less clear for a caller-owned buffer read in full. Measure both cases on the Mac mini (M6, 32 GB) before offering the patch upstream.

## Licence

This patch and this note use the [MIT License](../LICENSE-MIT).
