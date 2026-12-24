# Release builds contain code-coverage counters

| | |
| --- | --- |
| Expected impact | High for CPU work, low to medium for decode |
| Confidence | Very high that it happens, low on the size |
| Size of the change | Small |
| Affects | Every request on every model |

## Problem

`make build` produces a Release program with code-coverage instrumentation. The compiler adds a counter (load, add one, store) to functions and to most branches. This covers MLX, mlx-swift-lm, the tokenizer, the template engine, the JSON parser and the server.

- The counters are shared memory. Threads that run the same code compete for the same cache lines (the small blocks in which a CPU core holds memory).
- Counters inside a loop can stop the compiler from using vector instructions. The loop that reads the Qwen4 n-gram rows (`FileBackedQuantizedEmbedding.dequantizedRows`) updates counters for each element.
- The program is about 72 MB, of which more than 20 MB is coverage data.

## Where

- `Makefile:58`: the `build` target sets no option that turns coverage off.
- `.build/xcode/Build/Products/Release/oiud` and the installed Homebrew 0.1.0 program both have the section `__llvm_prf_cnts` (1.9 MB). `otool -l` shows it.
- The C++ flags of the last Release build contain `-fprofile-instr-generate -fcoverage-mapping`.

## Expected impact

Nobody has measured the cost. The 4.7 s load of the Qwen4 tokenizer and the 0.55 s preparation of a 112,915-token request are the likeliest to improve, because both are CPU work. Decode has less to gain, because the GPU is busy for 92% of the time ([performance](../technical/performance.md)). For scale, the `NDEBUG` checks took about 5% of a Qwen4 decode step, according to the `Makefile`.

## Possible solutions

1. **Turn coverage off in `make build`.** Candidates are `CLANG_COVERAGE_MAPPING=NO`, `CLANG_ENABLE_CODE_COVERAGE=NO` and `ENABLE_CODE_COVERAGE=NO`. It is not known which of them works for package targets. Both the C++ and the Swift flags must disappear.
2. **Use a shared scheme with coverage off.** The generated package scheme is the likely cause, but this is not proven. A scheme is one more file to maintain.
3. **Add a check, together with 1 or 2.** `make smoke` or `scripts/package-release.sh` can fail when `otool -l` shows `__llvm_prf_cnts`. The build command of `oiu-compare` in [development](../technical/development.md) needs the same fix.

**Risk.** Very low. The arithmetic does not change.

## How to measure

Build both ways. Compare the tokenizer load, `prepare=` in the log line for a request of about 110,000 tokens, and the decode speed of Qwen3.5-0.8B and Qwen4.

## Plans

No plan covers this. Fix it before the other reports, before the README benchmark table, and before the comparison of `OrderedJSON` with yyjson. It can change all of their numbers. The oiu numbers in [performance](../technical/performance.md) probably include this cost.
