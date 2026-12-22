# Check Qwen4 n-gram hash constants on CPU inside `withError`

Applies after `required/0009`.

## Why

During a Qwen4 model load, `checkNGramConstant` checked the rebuilt hash constants against the checkpoint tensor with GPU `arrayEqual(...).item(Bool.self)`. When the GPU ran out of memory during load while an error handler was installed, the failed GPU comparison returned zero (`false`), and `checkNGramConstant` threw `ModelFactoryError.invalidConfiguration` printing identical constant arrays instead of reporting the memory error.

## The change

- Evaluates both `rebuilt` and `value` as `[Int64]` on `.cpu` inside `MLX.withError` in `Qwen4ExpModelInner.checkNGramConstant`, then compares the Swift arrays directly.
- Because the check runs on CPU, tiny constant vectors never allocate Metal buffers during load. If evaluating `value` still triggers an MLX error, `withError` throws `MLXError.caught` before the equality check runs.
- Adds `Qwen4ExpTests.testNGramConstantCheckReportsMLXErrorInsteadOfFalseMismatch`.

## Checks

`Qwen4ExpTests.testNGramConstantCheckReportsMLXErrorInsteadOfFalseMismatch` passes.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
