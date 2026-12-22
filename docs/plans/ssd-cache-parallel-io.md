# Parallel SSD cache reads and batched `fsync` writes

`DiskCache` splits attention caches into immutable 1,024-token `.safetensors` block files (`DiskCache.swift`). Today, `DiskCache.load` reads those block files sequentially on one thread, and `DiskCache.save` calls `Darwin.fsync` synchronously on every individual block file. On 32k to 100k agent prompts (32 to 100 block files), sequential I/O leaves Apple Silicon's multi-queue NVMe SSD under-utilised and adds wall-clock latency to cold resume and post-turn flush.

## Why parallel SSD I/O is expected to perform better

- **Higher NVMe read throughput at queue depth 4 to 8.** Apple Silicon SSDs reach 5 to 7 GB/s when several read requests are in flight at once, but single-threaded file-by-file `loadArraysAndMetadata` stalls between files on open, header parse, and page-in latency. Pre-reading block files (or issuing `MADV_WILLNEED` / `pread` across 4 to 8 worker threads) overlaps SSD latency across blocks while keeping layer-by-layer joining peak memory at ~1x cache size.
- **Amortised `fsync` barrier cost on writes.** Each `fsync` on APFS flushes the drive write cache and costs ~1 to 3 ms of latency even for small blocks. Writing 8 new blocks on an 8k-token turn currently pays 8 serial `fsync` stalls. Writing all temporary block files first and running `fsync` concurrently across the new temporary files (or flushing before atomic rename in a batch) reduces total sync wall time while preserving the exact same crash-safety guarantee (every file is synced to disk before atomic rename and before the SQLite transaction commits).

## Acceptance

- Cold SSD restore of a 32k to 64k prompt on the Mac mini (M6, 32 GB) (`Qwen4-35B-A3B` and `Qwen3.8-27B`) is measurably faster without raising peak memory above the current layer-by-layer loader.
- Multi-block SSD writes flush faster while keeping full crash safety (no file renamed before `fsync`, SQLite transaction still commits only after all renames succeed).
- All `DiskCacheTests` and `make test` pass with zero data races under Swift 6 strict concurrency.

## Steps

1. **Measure baseline SSD load and flush timings.** Measure `DiskCache.load` and `DiskCache.write` wall time on a 32k and 64k prompt (both Qwen3.5/3.8 and Qwen4 on the Mac mini (M6, 32 GB), and `Qwen3.5-4B` on the MacBook Air (M1, 8 GB)) to confirm how much time goes to serial open/read versus MLX `concatenated` + `eval`, and how much goes to serial `fsync`.
2. **Parallel block pre-read in `DiskCache.load`.** Open and pre-fault (or read) the required block files concurrently with a bounded worker count (4 to 8 threads, capped so peak memory stays bounded), while keeping the existing layer-by-layer `joined` + `eval` + `removeValue` memory release loop unchanged.
3. **Batched parallel `fsync` in `DiskCache.write`.** Write temporary block and point files with mode `0600`, run `fsync` concurrently across the batch of new temporary files before renaming them into place, and keep deadline checks active so critical-pressure exits still stop promptly.
4. **Verify and record.** Run `DiskCacheTests` (including crash/partial-file recovery and deadline tests), run the `disk` cases of [correctness.md](../technical/correctness.md), and record the before/after timings in [performance.md](../technical/performance.md).

## Effort

Half a day to implement and test on either Mac; full 64k Qwen4 and Qwen3.8 resume measurements need the Mac mini (M6, 32 GB).
