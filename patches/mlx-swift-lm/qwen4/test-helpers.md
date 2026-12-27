# Let other test files use the helpers of `Qwen4MoETests`

## Why

The Qwen4 patches add tests that need the small models and helpers of `Qwen4MoETests`. When every patch adds its tests to `Qwen4MoETests.swift`, the patches depend on each other's text, and leaving out one of them stops later ones from applying.

## What changes

Nine helpers of `Qwen4MoETests` are no longer `private`. Each Qwen4 patch adds its tests in a file of its own, as an extension of `Qwen4MoETests`. A run of `Qwen4MoETests` includes them.

## Checks

`make test-vendor` runs `Qwen4MoETests` with the tests of every patch.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
