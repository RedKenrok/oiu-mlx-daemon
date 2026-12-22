# Read zeros from an array that an error left without a buffer

Applies to MLX itself (the submodule of mlx-swift), after patch 0001.

## Why

An error while MLX evaluates, such as Metal running out of memory, leaves the arrays that were not finished without a buffer. With an error handler installed, as oiu installs for every request, MLX does not stop the process. The caller goes on and reads the result. `array::data<T>()` then followed a null pointer, so the process ended with a segmentation fault before the caller could see the error. On the Mac mini (M6, 32 GB) this happened in the MTP verify step of mlx-swift-lm, which reads the verified tokens with `asArray` right after the step that ran out of memory. The client got a broken connection instead of an error answer, and the daemon restarted.

## The change

`array::data<T>()` checks whether the array has a buffer. Without one, it returns a pointer into zeros (`array::zeros_after_failure`). Arrays with a buffer take the same path as before, after one more pointer check.

The zeros are one read-only anonymous mapping of 2 TB for the whole process, made on first use with `mmap`, and the pointer is its middle:

- The mapping only reserves address space. Nothing is allocated at the moment memory has run out, so the function itself cannot fail with `std::bad_alloc`.
- The pointer never moves, and every thread shares it. A reader can keep the pointer of one failed array while it reads another.
- A view with a negative stride or offset reads before its pointer, so the pointer sits 1 TB into the mapping.
- A write into the zeros faults at once, instead of corrupting memory that something else uses.
- An array larger than 1 TB gets a null pointer, as in plain MLX. No Mac holds an array that large.

On macOS, a page of the mapping costs memory once something reads it: reading 1 GB of it made the resident size and `phys_footprint` grow by 1 GB (measured on an M1). The pages stay until the process ends, but they are shared, so the cost is the largest read, not the sum of all reads. In practice a caller reads a few values (`item` or a small slice) before it sees the error.

The zeros are not a result. They only let the caller reach its own error check. oiu throws away every token after an MLX error and ends the request with 503 `insufficient_memory` or 500.

## How it was checked

`HardeningTests.readingAnArrayThatFailedGivesZerosAndMLXGoesOn` asks for a 1 TB array inside an error handler, reads a sum and a slice of it, and then runs a small computation. Before the patch, the test process crashed in `array::data` (the same frames as the daemon). With the patch, the error handler gets the error, both reads give zeros, and the computation after it gives the right numbers.

`HardeningTests.failedArraysShareZerosThatEveryReaderCanUse` reads a 4 MB failed array in full, keeps the pointer of a small failed array while it does so and reads it again afterwards, and reads a reversed view of the large one. All reads give zeros.

## Upstream note

Upstream MLX normally throws a C++ exception here, so its own callers never read such an array. The check matters for bindings that report errors through a handler and return, such as mlx-c and mlx-swift.

## Licence

This patch and this note use the [MIT License](../LICENSE-MIT).
