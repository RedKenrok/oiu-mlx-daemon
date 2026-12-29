#!/bin/sh
# Measures how long a request waits when its model is not in memory: the first request after a start, one with the model loaded, and the first one after an unload.
# Each run starts a fresh server and writes JSON lines with the time, the footprint and the steps of the last load from the server's log to comparisons/out/load-bench/. The answers are not kept.
#
# Usage: comparisons/load-bench.sh MODEL [RUNS]
#   MODEL   folder name inside MODELS_DIR (default $HOME/Code/_models)
#   RUNS    number of server starts (default 3)
#
# Environment overrides:
#   MODELS_DIR          checkpoint parent directory (default $HOME/Code/_models)
#   OIU_BINARY          path to the oiu Release binary (default .build/xcode/Build/Products/Release/oiu)
#   OIU_MODEL_SETTINGS  lines of TOML for the model's own table, such as 'chat_template = "/path"'
#   CACHE_DIRECTORY     cache directory to share between calls, so that a second build finds the same calibration and tokenizer (default a temporary one)
#   PROMPT_CHARS        characters of source code in each prompt (default 3400, about 1,000 tokens)
#   OUT_FILE            JSONL output file (default comparisons/out/load-bench/<MODEL>.jsonl)
set -eu

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "usage: $0 MODEL [RUNS]" >&2
    exit 1
fi

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

model=$1
runs=${2:-3}
models_dir=${MODELS_DIR:-"$HOME/Code/_models"}
binary=${OIU_BINARY:-.build/xcode/Build/Products/Release/oiu}
prompt_chars=${PROMPT_CHARS:-3400}
out_file=${OUT_FILE:-"comparisons/out/load-bench/$model.jsonl"}

if pgrep -x oiu >/dev/null 2>&1 || pgrep -x oiud >/dev/null 2>&1 || pgrep -x oiu-compare >/dev/null 2>&1 \
    || pgrep -f "omlx serve" >/dev/null 2>&1; then
    echo "another inference program is running; stop it first" >&2
    exit 1
fi

mkdir -p "$(dirname "$out_file")"
work=$(mktemp -d)
cache_directory=${CACHE_DIRECTORY:-"$work/cache"}
server_pid=

# Waits for the process, because a closed socket does not mean that its memory is free.
stop_server() {
    if [ -n "$server_pid" ]; then
        kill "$server_pid" 2>/dev/null || true
        while kill -0 "$server_pid" 2>/dev/null; do sleep 0.2; done
    fi
    server_pid=
}

# Stops the server and removes the temporary folder, also after Ctrl-C.
cleanup() {
    trap '' INT TERM
    stop_server
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 1' INT TERM

printf 'models_directory = "%s"\ncache_directory = "%s"\n' "$models_dir" "$cache_directory" > "$work/config.toml"
printf '[models."%s"]\n%s\n' "$model" "${OIU_MODEL_SETTINGS:-}" >> "$work/config.toml"

# Prints one JSON line for a moment, with the seconds of its request (or null) and the footprint after it.
record() {
    footprint_text=$(footprint -p "$server_pid" | awk '/phys_footprint:/ {print $2 " " $3}')
    load_text=$(grep "model load steps" "$work/server.log" | tail -1 | sed 's/.*model load steps: //' || true)
    jq -cn --arg model "$model" --arg binary "$binary" --argjson run "$run" --arg moment "$1" --argjson seconds "$2" \
        --arg footprint "$footprint_text" --arg load "$load_text" \
        '{$model, $binary, $run, $moment, $seconds, $footprint, $load}' | tee -a "$out_file"
}

# Sends a prompt that starts at the given offset in the source code, and prints the seconds until the whole answer is there.
request() {
    comparisons/source-prompt.sh "$1" "$prompt_chars" 4 | jq --arg model "$model" '.model = $model | .stream = false' > "$work/body.json"
    curl -sS --fail-with-body -o "$work/answer.json" -w '%{time_total}' --unix-socket "$work/s" \
        http://localhost/v1/chat/completions -H 'content-type: application/json' -d "@$work/body.json" \
        || { cat "$work/server.log" >&2; return 1; }
}

run=1
while [ "$run" -le "$runs" ]; do
    "$binary" serve --config "$work/config.toml" --socket "$work/s" > "$work/server.log" 2>&1 < /dev/null &
    server_pid=$!
    until [ -S "$work/s" ]; do
        kill -0 "$server_pid" || { cat "$work/server.log" >&2; exit 1; }
        sleep 0.1
    done
    # A different place in the source code for every request, so that no prompt cache helps.
    offset=$(( ($(date +%s) % 100000) * 7 + 50000 ))
    record "before the first request" null
    seconds=$(request "$offset"); record "first request after a start" "$seconds"
    seconds=$(request "$offset"); record "same prompt again" "$seconds"
    curl -sf -X POST -o /dev/null --unix-socket "$work/s" http://localhost/v1/oiu/unload
    # macOS takes the memory back in the first seconds after the answer.
    sleep 3
    record "after an unload" null
    seconds=$(request $((offset + 20000))); record "first request after an unload" "$seconds"
    stop_server
    rm -f "$work/s"
    run=$((run + 1))
done
