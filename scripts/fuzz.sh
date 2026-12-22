#!/bin/sh
# Runs parser fuzzing against oiu's five network-facing parsers in Foundation-only OIUProtocol for
# FUZZ_SECONDS (default 10 s each): OrderedJSON.parse, ChatRequest.parse, AnthropicRequest.parse,
# ResponsesRequest.parse, and InlineImage.parseDataURL.
#
# Uses libFuzzer (-sanitize=fuzzer) when the active Swift toolchain ships it, and falls back to
# the ASan-instrumented standalone mutation harness (scripts/fuzz/FuzzRunner.swift) on Apple Xcode
# toolchains where libFuzzer is omitted.
set -eu

seconds="${FUZZ_SECONDS:-10}"
build_dir=".build/fuzz"
mkdir -p "$build_dir"

if swiftc -O -swift-version 6 -parse-as-library -sanitize=fuzzer \
    Sources/OIUProtocol/*.swift \
    scripts/fuzz/FuzzParsers.swift \
    -o "$build_dir/fuzz-parsers" 2>/dev/null; then
    mode="libfuzzer"
else
    swiftc -O -swift-version 6 -parse-as-library -sanitize=address \
        Sources/OIUProtocol/*.swift \
        scripts/fuzz/FuzzParsers.swift \
        scripts/fuzz/FuzzRunner.swift \
        -o "$build_dir/fuzz-parsers"
    mode="asan-mutation"
fi

for target in ordered_json chat_request anthropic_request responses_request data_url streaming_tool_call; do
    echo "=== fuzzing $target for ${seconds}s ($mode) ==="
    if [ "$mode" = "libfuzzer" ]; then
        OIU_FUZZ_TARGET="$target" "$build_dir/fuzz-parsers" -max_total_time="$seconds" -max_len=65536
    else
        OIU_FUZZ_TARGET="$target" OIU_FUZZ_SECONDS="$seconds" "$build_dir/fuzz-parsers"
    fi
done
