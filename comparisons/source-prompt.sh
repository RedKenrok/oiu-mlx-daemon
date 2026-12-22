#!/bin/sh
# Writes a chat request body whose prompt is a slice of MLX's C++ source text plus a question, for
# prefill measurements on oiu and oMLX. Source code gives about 3.4 characters per Qwen4 token, so
# 3,400 characters give about 1,000 tokens. A different offset per run gives a prompt that no
# prefix cache has seen. The files are sorted by path, so the same offset gives the same text.
#
# Usage: comparisons/source-prompt.sh OFFSET CHARACTERS MAX_TOKENS > body.json
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
corpus=$(mktemp)
trap 'rm -f "$corpus"' EXIT
(cd "$root/vendor/mlx-swift/Source/Cmlx/mlx/mlx" && find . -type f \( -name '*.cpp' -o -name '*.h' \) | sort | tr '\n' '\0' | xargs -0 cat) > "$corpus"
jq -n --rawfile text "$corpus" --argjson offset "$1" --argjson length "$2" --argjson max "$3" '{
    model: "Qwen4-35B-A3B-oQ4e-mtp", stream: true, stream_options: {include_usage: true},
    temperature: 0, max_tokens: $max, reasoning_effort: "none",
    messages: [{role: "user", content: ($text[$offset:$offset + $length] + "\n\nWhat does the code above do? Answer in one paragraph.")}]
}'
