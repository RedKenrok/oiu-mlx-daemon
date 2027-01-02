#!/bin/sh
# Generates tiny random-weight Qwen3.5 (text and vision), Qwen4, Mistral 5, and Gemma3 checkpoints (a few MB each)
# for local engine, cache, SSD round-trip, and MTP tests without downloaded models.
set -eu

output_dir="${1:-.build/tiny-checkpoints}"
mkdir -p "$output_dir"
abs_output=$(cd "$output_dir" && pwd)

# The scheme and the optimisation level match `make test`. Other settings would make Xcode compile
# all of MLX again each time the two commands take turns.
TEST_RUNNER_OIU_WRITE_TINY_CHECKPOINTS="$abs_output" \
    xcodebuild -scheme oiu-Package -destination platform=macOS -derivedDataPath .build/xcode-tests \
    -skipPackagePluginValidation -skipMacroValidation GCC_OPTIMIZATION_LEVEL=2 \
    -only-testing:OIUEngineTests/TinyCheckpointExportTests test

for model in tiny-qwen35 tiny-qwen35-vision tiny-qwen4 tiny-mistral5 tiny-gemma3; do
    if [ ! -f "$abs_output/$model/config.json" ]; then
        echo "make-tiny-checkpoints: missing $abs_output/$model/config.json" >&2
        exit 1
    fi
done

echo "wrote tiny checkpoints in $abs_output:"
ls -lh "$abs_output"
