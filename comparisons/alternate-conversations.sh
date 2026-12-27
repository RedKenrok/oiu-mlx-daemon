#!/bin/sh
# Lets conversations about source code take turns on one oiu server, and shows how long each turn waits for its first token and how often a conversation left memory. A client that sends the whole context window as max_tokens needs far more room than its answers use, so compare a large MAX_TOKENS with a small one, or two builds with the same one.
#
# Usage: comparisons/alternate-conversations.sh MODEL MAX_TOKENS [CONVERSATIONS] [TURNS]
#   MODEL         folder name inside MODELS_DIR (default $HOME/Code/_models)
#   MAX_TOKENS    max_tokens of every request
#   CONVERSATIONS number of conversations (default 2)
#   TURNS         turns per conversation (default 4)
#
# Environment overrides:
#   MODELS_DIR    checkpoint parent directory (default $HOME/Code/_models)
#   OIU_BINARY    path to the oiu Release binary (default .build/xcode/Build/Products/Release/oiu)
#   CHARACTERS    characters of source code in the first message of a conversation (default 68000, about 20,000 tokens)
#   QUESTION      the question of every turn (default asks for one sentence)
#   LAST_QUESTION the question of the last turn (default QUESTION), for example one with a long answer
#   CALIBRATION   a calibration.json for the server, to test a token limit
#   EXTRA_CONFIG  more lines for the configuration file of the server
#
# Prints one JSON line per turn, and then the lines of the server log about prompts that left memory. The conversations hold fixed answers instead of the model's own, so every run sends the same requests.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
model=$1
max_tokens=$2
conversations=${3:-2}
turns=${4:-4}
models_dir=${MODELS_DIR:-"$HOME/Code/_models"}
binary=${OIU_BINARY:-.build/xcode/Build/Products/Release/oiu}
characters=${CHARACTERS:-68000}
question=${QUESTION:-"What does the code above do? Answer in one sentence."}

if pgrep -x oiu >/dev/null || pgrep -x oiud >/dev/null || pgrep -x oiu-compare >/dev/null || pgrep -f 'omlx' >/dev/null; then
    echo "another inference program is running; stop it first" >&2
    exit 1
fi

work=$(mktemp -d)
server=
cleanup() {
    trap '' INT TERM
    if [ -n "$server" ]; then
        kill "$server" 2>/dev/null || true
        while kill -0 "$server" 2>/dev/null; do sleep 0.5; done
    fi
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 1' INT TERM

printf 'models_directory = "%s"\nmemory_guard = "aggressive"\n%s\n' "$models_dir" "${EXTRA_CONFIG:-}" > "$work/config.toml"
if [ ! -f "$models_dir/$model/chat_template.jinja" ]; then
    "$binary" models template "$model" --yes --config "$work/config.toml" >/dev/null 2>&1 || true
fi
conversation=1
while [ "$conversation" -le "$conversations" ]; do
    comparisons/source-prompt.sh $((conversation * 300000)) "$characters" "$max_tokens" \
        | jq --arg model "$model" --arg question "$question" '.model = $model | .messages[0].content |= sub("What does the code above do\\? Answer in one paragraph\\.$"; $question)' > "$work/$conversation.json"
    conversation=$((conversation + 1))
done

mkdir -p "$work/cache"
[ -z "${CALIBRATION:-}" ] || cp "$CALIBRATION" "$work/cache/calibration.json"
"$binary" serve --config "$work/config.toml" --model "$models_dir/$model" --socket "$work/oiu.sock" --cache-directory "$work/cache" > "$work/server.log" 2>&1 < /dev/null &
server=$!
until [ -S "$work/oiu.sock" ]; do
    kill -0 "$server" 2>/dev/null || { cat "$work/server.log" >&2; exit 1; }
    sleep 0.5
done

turn=1
while [ "$turn" -le "$turns" ]; do
    conversation=1
    while [ "$conversation" -le "$conversations" ]; do
        body=$work/$conversation.json
        comparisons/stream-time.sh "$body" "unix:$work/oiu.sock" \
            | jq -c --argjson conversation "$conversation" --argjson turn "$turn" '{conversation: $conversation, turn: $turn} + .'
        [ "$turn" -ne $((turns - 1)) ] || question=${LAST_QUESTION:-$question}
        jq --arg question "$question" '.messages += [{role: "assistant", content: "It is part of a library for arrays."}, {role: "user", content: $question}]' "$body" > "$body.next"
        mv "$body.next" "$body"
        conversation=$((conversation + 1))
    done
    turn=$((turn + 1))
done
grep -E "moved [0-9]+" "$work/server.log" || echo "no prompt left memory"
