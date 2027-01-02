#!/bin/sh
# Runs model-backed engine, cache, SSD, and MTP correctness tests on generated tiny checkpoints
# (Qwen3.5 with Gated DeltaNet + MTP, the same with a vision tower, Qwen4 with
# CacheList/indexer/sharded n-gram/MTP, Mistral 5 with sparse attention/experts, and Gemma3 with full attention + RotatingKVCache).
# Requires a local Apple silicon GPU. A test that a checkpoint does not support is reported as skipped.
set -eu

models="tiny-qwen35 tiny-qwen35-vision tiny-qwen4 tiny-mistral5 tiny-gemma3"
tiny_dir="${TINY_CHECKPOINTS_DIR:-.build/tiny-checkpoints}"
# This builds the tests, with the same settings as `make test`, so the loop below only runs them.
sh scripts/make-tiny-checkpoints.sh "$tiny_dir"
abs_tiny=$(cd "$tiny_dir" && pwd)

for model in $models; do
    echo "=== running engine correctness suites on $model ==="
    TEST_RUNNER_OIU_TEST_MODEL="$abs_tiny/$model" \
        xcodebuild -scheme oiu-Package -destination platform=macOS -derivedDataPath .build/xcode-tests \
        -skipPackagePluginValidation -skipMacroValidation \
        -only-testing:OIUEngineTests/PromptCacheCorrectnessTests \
        -only-testing:OIUEngineTests/ModelSegmentTokenTests \
        test-without-building
done

echo "=== engine tests passed on: $models ==="
