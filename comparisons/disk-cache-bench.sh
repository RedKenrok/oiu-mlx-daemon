#!/bin/sh
# Measures what the encryption of the disk cache costs: the time to write a conversation, the first token when a new daemon continues it, the memory, and the space.
#
# Usage: comparisons/disk-cache-bench.sh MODEL [ROUNDS]
#   MODEL   folder name inside MODELS_DIR (default $HOME/Code/_models)
#   ROUNDS  how often each conversation is written and continued, with and without encryption in turn (default 3)
#
# Environment overrides:
#   MODELS_DIR   checkpoint parent directory (default $HOME/Code/_models)
#   OIU_BINARY   path to the oiu Release binary (default .build/xcode/Build/Products/Release/oiu)
#   CHARACTERS   lengths of the conversations in characters (default "20000 340000", about 6,000 and 100,000 tokens)
#   EXTRA_CONFIG more lines for the table of the model in the configuration file
#   OUT_FILE     JSONL output file (default comparisons/out/disk-cache-bench/<MODEL>.jsonl)
#
# macOS still has the files in its file cache when the second daemon reads them, so the reading of the SSD itself does not count. That makes the cost of decryption easier to see, and the gain of the disk cache too large.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
model=$1
rounds=${2:-3}
models_dir=${MODELS_DIR:-"$HOME/Code/_models"}
binary=${OIU_BINARY:-.build/xcode/Build/Products/Release/oiu}
out_file=${OUT_FILE:-"comparisons/out/disk-cache-bench/$model.jsonl"}

if pgrep -x oiu >/dev/null || pgrep -x oiud >/dev/null || pgrep -x oiu-compare >/dev/null || pgrep -f 'omlx' >/dev/null; then
    echo "another inference program is running; stop it first" >&2
    exit 1
fi

mkdir -p "$(dirname "$out_file")"
work=$(mktemp -d)
server=

# Stops the server, which then writes its conversations to the disk cache.
stop_server() {
    [ -n "$server" ] || return 0
    kill "$server" 2>/dev/null || true
    while kill -0 "$server" 2>/dev/null; do sleep 0.2; done
    server=
}
cleanup() {
    trap '' INT TERM
    stop_server
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 1' INT TERM

# Starts a server with its log in a file of its own.
start_server() { # LOG
    "$binary" serve --config "$work/config.toml" --model "$models_dir/$model" --socket "$work/oiu.sock" --cache-directory "$work/cache" > "$1" 2>&1 < /dev/null &
    server=$!
    until [ -S "$work/oiu.sock" ]; do
        kill -0 "$server" 2>/dev/null || { cat "$1" >&2; exit 1; }
        sleep 0.2
    done
    # Loads the model and compiles its kernels. This prompt is too short for the disk cache.
    comparisons/stream-time.sh "$work/warm.json" "unix:$work/oiu.sock" >/dev/null
}

# The memory of the server now (phys_footprint), or the most since its start (phys_footprint_peak). The peak includes the load of the model.
memory() { footprint -p "$server" 2>/dev/null | sed -nE "s/.*$1: *(.*)/\1/p" | head -1; }

comparisons/source-prompt.sh 50000 2000 8 | jq --arg model "$model" '.model = $model' > "$work/warm.json"
for characters in ${CHARACTERS:-20000 340000}; do
    comparisons/source-prompt.sh 0 "$characters" 32 | jq --arg model "$model" '.model = $model' > "$work/first.json"
    jq '.messages += [{role: "assistant", content: "It is part of a library for arrays."}, {role: "user", content: "Which function is the longest? Answer in one sentence."}]' "$work/first.json" > "$work/second.json"
    round=1
    while [ "$round" -le "$rounds" ]; do
        # The order changes each round, because the Mac gets warmer during a run.
        if [ $((round % 2)) -eq 1 ]; then order="false true"; else order="true false"; fi
        for encryption in $order; do
            rm -rf "$work/cache"
            printf 'models_directory = "%s"\nmemory_guard = "aggressive"\ndisk_cache = "20GB"\ndisk_cache_encryption = %s\n[models."%s"]\n%s\n' "$models_dir" "$encryption" "$model" "${EXTRA_CONFIG:-}" > "$work/config.toml"
            if [ ! -f "$models_dir/$model/chat_template.jinja" ]; then
                "$binary" models template "$model" --yes --config "$work/config.toml" >/dev/null 2>&1 || true
            fi
            start_server "$work/write.log"
            first=$(comparisons/stream-time.sh "$work/first.json" "unix:$work/oiu.sock")
            stop_server
            write_seconds=$(sed -nE 's/.*wrote [0-9]+ prompt caches to disk in ([0-9.]+) s.*/\1/p' "$work/write.log" | tail -1)
            [ -n "$write_seconds" ] || { echo "the server wrote no conversation" >&2; cat "$work/write.log" >&2; exit 1; }
            bytes=$(du -sk "$work/cache/prompts" | cut -f 1)
            start_server "$work/read.log"
            before=$(memory phys_footprint)
            second=$(comparisons/stream-time.sh "$work/second.json" "unix:$work/oiu.sock")
            peak=$(memory phys_footprint_peak)
            reused=$(grep -c 'cache=disk' "$work/read.log" || true)
            stop_server
            jq -cn --arg model "$model" --argjson characters "$characters" --argjson round "$round" --argjson encryption "$encryption" \
                --argjson first "$first" --argjson second "$second" --arg write "$write_seconds" --argjson kilobytes "$bytes" --arg before "$before" --arg peak "$peak" --argjson reused "$reused" \
                '{model: $model, characters: $characters, round: $round, encryption: $encryption, write_seconds: ($write | tonumber? // null), kilobytes: $kilobytes, continued_from_disk: ($reused > 0), memory_before: $before, peak_memory: $peak, first: $first, second: $second}' | tee -a "$out_file"
        done
        round=$((round + 1))
    done
done
