#!/bin/sh
# Sends one streamed chat request and reports when its first token arrived, from curl's own
# timestamps, so the time includes HTTP but no client code. Prefill is the time to the first chunk
# that carries text or reasoning. Keep-alive chunks without text do not count, because oMLX sends
# them while it reads a long prompt. Decode counts the tokens after the first one, over the time
# from the first to the last text chunk. The body should set "stream": true and
# "stream_options": {"include_usage": true}, so the last chunk holds the token counts.
#
# Usage: comparisons/stream-time.sh BODY_FILE TARGET
# TARGET is unix:SOCKET for oiu, or the base URL of an oMLX server. For oMLX, set OMLX_API_KEY.
# Prints one JSON object: prompt and completion tokens, prefill seconds, decode tokens per second.
set -eu
body=$1
target=$2
trace=$(mktemp)
trap 'rm -f "$trace"' EXIT
case $target in
unix:*)
    curl -sN --max-time 7200 --unix-socket "${target#unix:}" http://localhost/v1/chat/completions \
        -H 'content-type: application/json' --data-binary "@$body" \
        --trace-ascii "$trace" --trace-time -o /dev/null
    ;;
*)
    curl -sN --max-time 7200 "$target/v1/chat/completions" \
        -H "Authorization: Bearer $OMLX_API_KEY" -H 'content-type: application/json' \
        --data-binary "@$body" --trace-ascii "$trace" --trace-time -o /dev/null
    ;;
esac
# curl splits a received block over lines of 64 characters, so each block is joined before it is
# searched. The trace also holds the request body, which is skipped because it is sent, not received.
awk '
# The trace has times of day, so a time before the start belongs to the next day.
function seconds(stamp,    part, total) { split(stamp, part, ":"); total = part[1] * 3600 + part[2] * 60 + part[3]; return (start != "" && total < start) ? total + 86400 : total }
function finish() {
    if (!receiving) return
    if (block ~ /"(content|reasoning_content|reasoning)":"[^"]|"tool_calls":\[/) { if (first == "") first = moment; last = moment }
    if (match(block, /"usage":\{[^}]*\}/)) usage = substr(block, RSTART + 8, RLENGTH - 8)
    receiving = 0; block = ""
}
/^[0-9][0-9]:[0-9][0-9]:[0-9][0-9][.][0-9]+ / {
    finish()
    if (start == "" && $2 == "=>") start = seconds($1)
    if ($2 == "<=" && $3 == "Recv" && $4 == "data,") { receiving = 1; moment = seconds($1) }
    next
}
receiving { sub(/^[0-9a-f]+: /, ""); block = block $0 }
END {
    finish()
    if (first == "" || usage == "") { print "no text or no token counts in the answer" > "/dev/stderr"; exit 1 }
    match(usage, /"prompt_tokens":[0-9]+/); prompt = substr(usage, RSTART + 16, RLENGTH - 16)
    match(usage, /"completion_tokens":[0-9]+/); generated = substr(usage, RSTART + 20, RLENGTH - 20)
    elapsed = (first != "" && first > start) ? (first - start) : 0.001
    decode = (first != "" && last > first && generated > 1) ? (generated - 1) / (last - first) : 0
    printf "{\"prompt_tokens\":%s,\"completion_tokens\":%s,\"prefill_seconds\":%.3f,\"prefill_tps\":%.1f,\"decode_tps\":%.1f}\n", \
        prompt, generated, elapsed, prompt / elapsed, decode
}' "$trace"
