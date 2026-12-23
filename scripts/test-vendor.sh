#!/bin/sh
# Runs the tests of the patched mlx-swift-lm submodule that guard oiu's patches, then checks in the
# result bundle that every selected test really ran. xcodebuild accepts a selector that matches no
# test without a word, which once hid the MTP iterator tests for months.
#
# With --patched-mlx, the tests link against the local, patched vendor/mlx-swift instead of the
# upstream mlx-swift that mlx-swift-lm's own Package.swift asks for. An Xcode workspace that holds
# both packages makes Xcode use the local copy. Without the flag, the run shows that mlx-swift-lm
# still works with upstream MLX.

set -eu

root=$(pwd)
library="$root/vendor/mlx-swift-lm"
iterator_tests="$library/Tests/MLXLMTests/MTPSpeculativeTokenIteratorTests.swift"

name=vendor
workspace=""
scheme=mlx-swift-lm-Package
if [ "${1:-}" = "--patched-mlx" ]; then
    name=vendor-patched-mlx
    workspace="$root/.build/vendor-tests.xcworkspace"
    # A workspace lists each test target as its own scheme instead of the package scheme.
    scheme=MLXLMTests
    mkdir -p "$workspace"
    cat >"$workspace/contents.xcworkspacedata" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<Workspace version = "1.0">
   <FileRef location = "absolute:$library"></FileRef>
   <FileRef location = "absolute:$root/vendor/mlx-swift"></FileRef>
</Workspace>
EOF
fi
derived="$root/.build/xcode-$name"
bundle="$root/.build/$name-tests.xcresult"

# Test classes and suites to run. Each one covers a patch; see patches/README.md. The tests build in
# Debug, so MLX keeps its asserts. In the --patched-mlx run, FileBackedEmbeddingTests then also
# checks MLX patch 0001: every file-backed table they free passes the assert that the allocator's
# count of caller-owned memory never drops below zero.
suites="Qwen4MoETests Qwen4ExpTests Qwen4ExpTensorUnitsTests Qwen4ExpPromptKernelTests Qwen4ExpPromptAttentionSimdgroupTests Qwen4ExpPromptAttentionNAXTests Qwen4ExpPromptAttentionBenchmarkTests Qwen4ExpPromptInt8Tests Qwen35SpeedPatchTests CopyRowsTests TokenSegmentableKVCacheTests
FileBackedEmbeddingTests PagePrefetcherTests XMLFunctionParserLiteralCloseTests Qwen35MTPCompatibilityTests
Qwen35MTPMetalTests Qwen35MTPRegistrationTests Qwen35CheckpointLoadingTests
MTPGenerateReadsPromptTests MTPPrefillReportingTests MTPKVCacheConfigurationTests"

# Tests that also fail on the pinned upstream base without oiu's patches. Run both again at every
# vendor update, and drop a skip as soon as its test passes.
# - testPooledBlocksMatchPoolingEveryStep: the model outputs agree at every step, but after a trim
#   the pooled indexer blocks differ from blocks pooled again from scratch (the final assertion).
#   The skip can go when upstream recomputes the trimmed block, or the test compares outputs only.
# - testTokenIteratorDecodesProcessorPrompts: with an image in the 25-token prompt, TokenIterator
#   and the test's own prefill and decode agree on the first token and then differ. The text-only
#   prompt agrees. The skip can go when upstream makes the two decode paths carry the same image
#   position state.
skips="Qwen4ExpTests/testPooledBlocksMatchPoolingEveryStep
Qwen4MoETests/testTokenIteratorDecodesProcessorPrompts"

# The virtual GPU of a virtual machine, such as a GitHub runner, does not report an Apple GPU generation, so Qwen4ExpSparseAttention has no kernel for it. The model checks that first and uses MLX's own attention, but these two tests call the kernel directly and would crash.
if [ "$(sysctl -n kern.hv_vmm_present 2>/dev/null || echo 0)" = 1 ]; then
    skips="$skips
Qwen4ExpPromptAttentionSimdgroupTests/blockAttentionMatchesGatheredReference(heads:rows:)
Qwen4ExpPromptKernelTests/blockSparseAttentionMatchesReferenceOnPartialBlocksAndPaddedCache()"
fi

# The iterator tests are mostly top-level @Test functions, which xcodebuild selects by their full
# name with argument labels, such as testStoppingEarly(stopAfter:). This reads those names from the
# source, so a test added upstream runs without a change here.
functions=$(awk '
    /^@Test/ { pending = 1 }
    pending && /^(@Test[^f]*)?func / {
        collecting = 1; signature = ""; pending = 0
    }
    collecting {
        signature = signature " " $0
        if (index($0, ")") > 0 || index($0, "{") > 0) {
            collecting = 0
            sub(/.*func /, "", signature)
            name = signature; sub(/\(.*/, "", name)
            parameters = signature; sub(/^[^(]*\(/, "", parameters); sub(/\).*/, "", parameters)
            labels = ""
            count = split(parameters, parts, ",")
            for (i = 1; i <= count; i++) {
                part = parts[i]
                if (index(part, ":") == 0) continue
                sub(/:.*/, "", part); gsub(/^[ \t]+/, "", part)
                split(part, words, " ")
                labels = labels words[1] ":"
            }
            print name "(" labels ")"
        }
    }
' "$iterator_tests")
[ -n "$functions" ] || { echo "found no top-level tests in $iterator_tests" >&2; exit 1; }

set --
for suite in $suites; do set -- "$@" "-only-testing:MLXLMTests/$suite"; done
for function in $functions; do set -- "$@" "-only-testing:MLXLMTests/$function"; done
for skip in $skips; do set -- "$@" "-skip-testing:MLXLMTests/$skip"; done
if [ -n "$workspace" ]; then set -- -workspace "$workspace" "$@"; fi

rm -rf "$bundle"
status=0
# A workspace run builds the scheme from the workspace; otherwise from the package folder itself.
# MLX's C++ code is optimised, because its Debug checks take most of the time otherwise. The checks stay on.
(cd "$library" && xcodebuild -scheme "$scheme" -destination platform=macOS \
    -derivedDataPath "$derived" -skipPackagePluginValidation -skipMacroValidation GCC_OPTIMIZATION_LEVEL=2 \
    -resultBundlePath "$bundle" test "$@") || status=$?

# Name the MLX this run linked, so the report shows which one the results belong to.
state="$derived/SourcePackages/workspace-state.json"
if [ -f "$state" ]; then
    mlx=$(jq -r '.object.dependencies[] | select(.packageRef.identity == "mlx-swift") | "\(.packageRef.location) \(.state.checkoutState.version // .state.checkoutState.revision // "")"' "$state")
    echo "mlx-swift used by this run: ${mlx:-vendor/mlx-swift from the workspace, with the oiu patches}"
fi
[ -f "$bundle" ] || [ -d "$bundle" ] || exit "$status"

ran=$(xcrun xcresulttool get test-results tests --path "$bundle" |
    jq -r '.. | objects | select(.nodeType? == "Test Case") | .nodeIdentifier')
missing=0
for suite in $suites; do
    if ! printf '%s\n' "$ran" | grep -q "^$suite/"; then
        echo "selected suite $suite ran no tests" >&2
        missing=1
    fi
done
for function in $functions; do
    if ! printf '%s\n' "$ran" | grep -qxF "$function"; then
        echo "selected test $function did not run" >&2
        missing=1
    fi
done
[ "$missing" -eq 0 ] || exit 1
[ "$status" -eq 0 ] || exit "$status"
echo "all $(printf '%s\n' $suites | wc -l | tr -d ' ') suites and $(printf '%s\n' "$functions" | wc -l | tr -d ' ') top-level iterator tests ran"
