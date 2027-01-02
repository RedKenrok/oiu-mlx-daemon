#!/bin/sh
# Unified comparison benchmark for the table in the README (docs/technical/performance.md describes the requests).
# Runs decode (story, paragraph, edit, copy), agent-turn cache reuse (turn 2 of Tests/Fixtures/qwen4-session after turn 1),
# long prefill (~21,000 tokens), and peak physical footprint on one model and one program at a time,
# restarting the server between runs and writing JSON lines to comparisons/out/readme-bench/.
#
# Usage: comparisons/readme-bench.sh MODEL PROGRAM [RUNS]
#   MODEL   folder name inside MODELS_DIR (default $HOME/Code/_models)
#   PROGRAM oiu | oiu-baseline | omlx
#   RUNS    number of full server restarts (default 2)
#
# Environment overrides:
#   MODELS_DIR          checkpoint parent directory (default $HOME/Code/_models)
#   OIU_BINARY          path to oiu Release binary (default .build/xcode/Build/Products/Release/oiu)
#   OIU_BASELINE_BINARY path to PATCH_SET=required oiu binary (default .build/xcode-required/Build/Products/Release/oiu)
#   OIU_MODEL_SETTINGS  lines of TOML for the model's own table in oiu, such as 'draft_model = "/path"'
#   OUT_FILE            JSONL output file (default comparisons/out/readme-bench/<MODEL>-<PROGRAM>.jsonl)
#   PREFILL_CHARS       characters sliced from MLX C++ sources for long prefill (default 68000, ~21k tokens)
#   DECODE_MAX_TOKENS   optional cap on max_tokens for decode prompts (unset uses each fixture's value)
#   DECODE_CHANGES      optional jq filter for the decode prompts, such as '.reasoning_effort = "low"'
#   OMLX_PORT           TCP port for temporary oMLX server (default 8010)
#   OMLX_MODEL_SETTINGS JSON object of oMLX model settings (default {"a8_prefill_enabled": false}, which
#                       keeps INT8 activation prefill off). Everything else has the default of oMLX, also when the
#                       user saved other settings for this model
#   SERVER_LOG_FILE     when set, the log lines about memory, experts and errors are added to this file
#   TOKENIZER_FILE      when set, the tokenizer.json that oiu derives for the checkpoint is copied to this file
#   MEASURE             speed (default), context for the longest prompt that gets an answer, or writing for the speed of
#                       an answer after long prompts. The program must accept long prompts, so set context_window for
#                       oiu and max_context_window for oMLX
#   WRITING_CHARS       lengths of the prompts of "writing" in characters (default "104000 420000 900000", about 30,000,
#                       120,000 and 260,000 tokens)
#   WRITING_TOKENS      length of their answers in tokens (default 256)
#
# For omlx, the temporary server gets a random API key, so no stored key is needed. The script backs
# up and restores ~/.omlx settings.
set -eu

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
    echo "usage: $0 MODEL oiu|oiu-baseline|omlx [RUNS]" >&2
    exit 1
fi

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

model=$1
program=$2
runs=${3:-2}
models_dir=${MODELS_DIR:-"$HOME/Code/_models"}
model_path="$models_dir/$model"
out_file=${OUT_FILE:-"comparisons/out/readme-bench/${model}-${program}.jsonl"}
prefill_chars=${PREFILL_CHARS:-68000}
decode_max_tokens=${DECODE_MAX_TOKENS:-}
omlx_port=${OMLX_PORT:-8010}
omlx_default_settings='{"a8_prefill_enabled": false}'
omlx_model_settings=${OMLX_MODEL_SETTINGS:-$omlx_default_settings}

case "$program" in
oiu)
    binary=${OIU_BINARY:-.build/xcode/Build/Products/Release/oiu}
    ;;
oiu-baseline)
    binary=${OIU_BASELINE_BINARY:-.build/xcode-required/Build/Products/Release/oiu}
    ;;
omlx)
    binary=omlx
    ;;
*)
    echo "unknown program '$program': expected oiu, oiu-baseline, or omlx" >&2
    exit 1
    ;;
esac

if [ ! -d "$model_path" ]; then
    echo "model directory not found: $model_path" >&2
    exit 1
fi

if [ "$program" != "omlx" ] && [ ! -x "$binary" ]; then
    echo "binary not found or not executable: $binary" >&2
    exit 1
fi

omlx_running() {
    pgrep -x omlx-server >/dev/null 2>&1 || pgrep -f "omlx serve" >/dev/null 2>&1
}

if pgrep -x oiu >/dev/null 2>&1 || pgrep -x oiud >/dev/null 2>&1 || omlx_running \
    || pgrep -x oiu-compare >/dev/null 2>&1; then
    echo "another inference program is running; stop it first" >&2
    exit 1
fi

if [ "$program" = "omlx" ] && lsof -ti "tcp:$omlx_port" >/dev/null 2>&1; then
    echo "TCP port $omlx_port is already in use; stop the running server first" >&2
    exit 1
fi

mkdir -p "$(dirname "$out_file")"
work=$(mktemp -d)
run=1
server_pid=
launcher_pid=
omlx_backed_up=0
omlx_backup="$HOME/.omlx/oiu-bench-backup"

# Keeps the lines that explain a run. The whole server log goes away with the temporary folder.
save_server_log() {
    [ -n "${SERVER_LOG_FILE:-}" ] && [ -f "$work/server-$run.log" ] || return 0
    { echo "=== $model / $program run $run: $omlx_model_settings"; grep -iE "experts per layer|expert offload|MoE offload|memory guard|forced to SSD|error|A8 |KV cache compression|cache layers|request queue=|KV cache quantization|above what it leaves" "$work/server-$run.log" | cut -c1-400; } >> "$SERVER_LOG_FILE" || true
}

stop_server() {
    save_server_log
    if [ "$program" = "omlx" ]; then
        pid=$(lsof -ti "tcp:$omlx_port" 2>/dev/null | head -1 || true)
        # A server that is still starting does not listen yet, and would otherwise outlive this script.
        pid=${pid:-$launcher_pid}
        if [ -n "$pid" ]; then
            kill "$pid" 2>/dev/null || true
            while kill -0 "$pid" 2>/dev/null; do sleep 0.5; done
        fi
        while omlx_running; do sleep 0.5; done
    elif [ -n "$server_pid" ]; then
        kill "$server_pid" 2>/dev/null || true
        while kill -0 "$server_pid" 2>/dev/null; do sleep 0.5; done
    fi
    server_pid=
}

cleanup() {
    # A second Ctrl-C must not stop the cleanup before it has stopped the server and restored the oMLX settings.
    trap '' INT TERM
    stop_server
    if [ "$omlx_backed_up" = "1" ]; then
        cp "$omlx_backup/settings.json" "$omlx_backup/model_settings.json" "$HOME/.omlx/" 2>/dev/null || true
        rm -f "$HOME/.omlx/oiu-run.lock"
    fi
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 1' INT TERM

# Prepare request payloads with the selected model ID and streaming usage enabled.
prepare_decode_body() {
    src=$1
    dst=$2
    if [ -n "$decode_max_tokens" ]; then
        jq --arg model "$model" --argjson max "$decode_max_tokens" \
            '.model = $model | .stream = true | .stream_options = {include_usage: true} | .temperature = 0 | .max_tokens = $max'"${DECODE_CHANGES:+ | $DECODE_CHANGES}" \
            "$src" > "$dst"
    else
        jq --arg model "$model" \
            '.model = $model | .stream = true | .stream_options = {include_usage: true} | .temperature = 0'"${DECODE_CHANGES:+ | $DECODE_CHANGES}" \
            "$src" > "$dst"
    fi
}

# Asks for 16 tokens, because some models open an answer with control tokens that carry no text, and the time to the first token needs a chunk with text.
prepare_session_body() {
    src=$1
    dst=$2
    jq --arg model "$model" \
        '.model = $model | .stream = true | .stream_options = {include_usage: true} | .temperature = 0 | .max_tokens = 16' \
        "$src" > "$dst"
}

prepare_source_body() {
    offset=$1
    chars=$2
    max_tok=$3
    dst=$4
    comparisons/source-prompt.sh "$offset" "$chars" "$max_tok" \
        | jq --arg model "$model" '.model = $model' > "$dst"
}

prepare_source_body 50000 2000 8 "$work/warm.json"
for name in story paragraph edit copy; do
    prepare_decode_body "$root/comparisons/requests/$name.json" "$work/$name.json"
done
prepare_session_body "$root/Tests/Fixtures/qwen4-session/1-change.json" "$work/session-1.json"
prepare_session_body "$root/Tests/Fixtures/qwen4-session/2-test.json" "$work/session-2.json"

if [ "$program" = "omlx" ]; then
    # The key only protects this temporary server, so it never needs the user's own oMLX key.
    OMLX_API_KEY=$(uuidgen)
    export OMLX_API_KEY
    mkdir -p "$omlx_backup" "$work/models"
    cp "$HOME/.omlx/settings.json" "$HOME/.omlx/model_settings.json" "$omlx_backup/"
    touch "$HOME/.omlx/oiu-run.lock"
    omlx_backed_up=1
    ln -s "$model_path" "$work/models/$model"
    # Only these settings count. The ones that the user saved for this model, such as a compressed cache, must not change the comparison.
    jq --arg model "$model" --argjson settings "$omlx_model_settings" \
        '.models[$model] = $settings' \
        "$omlx_backup/model_settings.json" > "$HOME/.omlx/model_settings.json"
    program_version=$(omlx --version 2>&1 | tail -1)
else
    printf 'models_directory = "%s"\nmemory_guard = "aggressive"\n' "$models_dir" > "$work/config.toml"
    printf '[models."%s"]\n%s\n' "$model" "${OIU_MODEL_SETTINGS:-}" >> "$work/config.toml"
    # Fetch an external chat template only if the checkpoint lacks one (e.g., Qwen4).
    if [ ! -f "$model_path/chat_template.jinja" ]; then
        "$binary" models template "$model" --yes --config "$work/config.toml" >/dev/null 2>&1 || true
    fi
    program_version=$("$binary" --version --json | jq -r '"\(.version) (\(.revision))"' 2>/dev/null || "$binary" --version 2>&1 | head -1)
fi

timestamp=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
revision=$(git describe --always --dirty 2>/dev/null || echo unknown)
wired_limit_mb=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)
mac_model=$(sysctl -n hw.model 2>/dev/null || echo unknown)
mem_gb=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))

jq -cn \
    --arg ts "$timestamp" \
    --arg model "$model" \
    --arg program "$program" \
    --arg version "$program_version" \
    --arg rev "$revision" \
    --arg mac "$mac_model" \
    --argjson mem_gb "$mem_gb" \
    --argjson wired_limit_mb "$wired_limit_mb" \
    --argjson runs "$runs" \
    --argjson prefill_chars "$prefill_chars" \
    '{type:"meta",timestamp:$ts,model:$model,program:$program,version:$version,revision:$rev,mac:$mac,memory_gb:$mem_gb,wired_limit_mb:$wired_limit_mb,runs:$runs,prefill_chars:$prefill_chars}' \
    >> "$out_file"

emit_record() {
    metric=$1
    case_name=$2
    run_idx=$3
    timing_json=$4
    extra_json=${5:-'{}'}
    jq -cn \
        --arg ts "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" \
        --arg model "$model" \
        --arg program "$program" \
        --arg metric "$metric" \
        --arg case "$case_name" \
        --argjson run "$run_idx" \
        --argjson timing "$timing_json" \
        --argjson extra "$extra_json" \
        '({type:"sample",timestamp:$ts,model:$model,program:$program,run:$run,metric:$metric,case:$case} + $timing + $extra)' \
        >> "$out_file"
}

# Times one request. Both programs can hold back an unfinished tool call, so an answer cut off inside one carries no text to time. The log of the server then has the time to the first token. For oiu that is the sum of the wait, the preparation and the prompt.
time_request() {
    if [ "$program" = "omlx" ]; then log_line="Chat completion: model="; else log_line=" request queue="; fi
    lines_before=$(grep -c "$log_line" "$work/server-$run.log" || true)
    timing=$(comparisons/stream-time.sh "$1" "$target" 2>"$work/timing-error") || timing=
    # A speed of 0 means that all text came in one block at the end, which does not show when the first token was ready.
    case $timing in
    "" | *'"decode_tps":0.0}') ;;
    *) echo "$timing"; return 0 ;;
    esac
    if [ -n "$timing" ] || grep -q "no text or no token counts" "$work/timing-error"; then
        # The log line can arrive just after the answer. Without a new line, the time would be that of the request before.
        sleep 1
        tries=0
        while [ "$(grep -c "$log_line" "$work/server-$run.log" || true)" -le "$lines_before" ]; do
            tries=$((tries + 1))
            [ "$tries" -le 50 ] || { echo "the server logged no time for this request" >&2; return 1; }
            sleep 0.2
        done
        if [ "$program" = "omlx" ]; then
            timing=$(grep "$log_line" "$work/server-$run.log" | tail -1 \
                | sed -nE 's/.* ([0-9]+) tokens in .*prompt: ([0-9]+),.*stream_model_ttft=([0-9.]+)s.*/\2 \1 \3/p')
        else
            timing=$(grep "$log_line" "$work/server-$run.log" | tail -1 \
                | sed -nE 's/.* queue=([0-9.]+)s prompt=([0-9]+) .* prefill=([0-9.]+)s generated=([0-9]+) .* prepare=([0-9.]+)s.*/\2 \4 \1 \3 \5/p' \
                | awk '{ print $1, $2, $3 + $4 + $5 }')
        fi
        if [ -n "$timing" ]; then
            printf '%s\n' "$timing" | awk '{ printf "{\"prompt_tokens\":%s,\"completion_tokens\":%s,\"prefill_seconds\":%.3f,\"prefill_tps\":%.1f,\"decode_tps\":0,\"source\":\"server log\"}\n", $1, $2, $3, ($3 > 0 ? $1 / $3 : 0) }'
            return 0
        fi
    fi
    cat "$work/timing-error" >&2
    return 1
}

# Starts the program of this run, and sets `server_pid` and `target`. It listens when this returns.
start_server() {
    if [ "$program" = "omlx" ]; then
        # oMLX keeps its prompt cache on disk between servers, and its key ignores most model settings. With the user's own cache folder, a prompt that an earlier run has read would not be cold.
        omlx serve --model-dir "$work/models" --port "$omlx_port" --memory-guard aggressive \
            --paged-ssd-cache-dir "$work/omlx-cache-$run" \
            --api-key "$OMLX_API_KEY" \
            > "$work/server-$run.log" 2>&1 < /dev/null &
        launcher_pid=$!
        until lsof -ti "tcp:$omlx_port" >/dev/null 2>&1; do
            if ! kill -0 "$launcher_pid" 2>/dev/null; then
                tail -20 "$work/server-$run.log" >&2
                exit 1
            fi
            sleep 0.5
        done
        server_pid=$(lsof -ti "tcp:$omlx_port" | head -1)
        target="http://127.0.0.1:$omlx_port"
    else
        socket="$work/oiu-$run.sock"
        "$binary" serve --config "$work/config.toml" --model "$model_path" --socket "$socket" \
            --disk-cache 0 --cache-directory "$work/cache-$run" \
            > "$work/server-$run.log" 2>&1 < /dev/null &
        server_pid=$!
        until [ -S "$socket" ]; do
            if ! kill -0 "$server_pid" 2>/dev/null; then
                cat "$work/server-$run.log" >&2
                exit 1
            fi
            sleep 0.5
        done
        target="unix:$socket"
    fi
}

# The memory of the server as {"phys_footprint": ...}. The experts in memory change during a run, so every record has it.
footprint_json() {
    footprint -p "$server_pid" 2>/dev/null | grep "phys_footprint:" | head -1 | sed 's/^[[:space:]]*//' | jq -cR '{phys_footprint: .}' | grep . || echo '{}'
}

# Finds the longest prompt that gets an answer, in steps of 25,000 characters of source code. It doubles the length until a prompt fails, and then halves the gap until it is one step, or 5% of a long prompt, because each try of a long prompt takes long. A prompt that makes swap grow by more than 2 GB counts as failed, as in `oiu calibrate`. Each try starts a new server, because a failed prompt can leave the old one in a bad state.
measure_context() {
    # 3,500,000 characters are a little less than the 1,048,576 tokens that the models allow.
    longest=3500000; low=0; high=; size=100000
    while :; do
        start_server
        prepare_source_body 0 "$size" 64 "$work/context.json"
        swap_before=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/')
        timing=$(comparisons/stream-time.sh "$work/context.json" "$target" 2>"$work/timing-error") || timing='{}'
        swap_growth=$(($(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/') - swap_before))
        fits=true
        if [ "$timing" = '{}' ] || [ "$swap_growth" -gt 2048 ]; then fits=false; fi
        emit_record "context" "$size" "$run" "$timing" "{\"fits\":$fits,\"swap_growth_mb\":$swap_growth,\"is_longest_try\":$([ "$size" = "$longest" ] && echo true || echo false)}"
        echo "  context/$size characters: fits=$fits $timing"
        stop_server
        # The next prompt starts with the same text, and must not find it in a prompt cache on the SSD.
        rm -rf "$work/omlx-cache-$run" "$work/cache-$run"
        if [ "$fits" = true ]; then low=$size; else high=$size; fi
        [ "$low" -lt "$longest" ] || break
        if [ -z "$high" ]; then
            size=$((size * 2)); [ "$size" -le "$longest" ] || size=$longest
        else
            [ $((high - low)) -gt 25000 ] && [ $(((high - low) * 20)) -gt "$low" ] || break
            size=$(((low + high) / 50000 * 25000))
        fi
    done
}

# Times an answer after prompts of several lengths. Each prompt gets a new server, so that the one before takes no memory.
measure_writing() {
    for size in ${WRITING_CHARS:-104000 420000 900000}; do
        start_server
        comparisons/stream-time.sh "$work/warm.json" "$target" >/dev/null
        prepare_source_body 0 "$size" "${WRITING_TOKENS:-256}" "$work/writing.json"
        if timing=$(comparisons/stream-time.sh "$work/writing.json" "$target" 2>"$work/timing-error"); then
            emit_record "writing" "$size" "$run" "$timing" "$(footprint_json)"
        else
            timing="failed: $(cat "$work/timing-error")"
        fi
        echo "  writing/$size characters: $timing"
        stop_server
    done
}

if [ "${MEASURE:-speed}" = writing ]; then
    measure_writing
    echo "wrote JSONL results to $out_file"
    exit 0
fi

if [ "${MEASURE:-speed}" = context ]; then
    measure_context
    echo "wrote JSONL results to $out_file"
    exit 0
fi

run=1
while [ "$run" -le "$runs" ]; do
    echo "=== $model / $program run $run/$runs ==="
    # Use a distinct source-text offset on every run so long prefill never hits a prefix cache.
    prefill_offset=$(( 2600000 + (run - 1) * 150000 ))
    # The long answer shows how fast the model writes after a long prompt.
    prepare_source_body "$prefill_offset" "$prefill_chars" 256 "$work/prefill-$run.json"

    start_server

    # Warm up weights and kernels.
    comparisons/stream-time.sh "$work/warm.json" "$target" >/dev/null

    # 1. Decode prompts (story, paragraph, edit, copy).
    for name in story paragraph edit copy; do
        timing=$(comparisons/stream-time.sh "$work/$name.json" "$target")
        emit_record "decode" "$name" "$run" "$timing" "$(footprint_json)"
        echo "  decode/$name: $timing"
    done

    # 2. Agent turn 2 TTFT after turn 1 populates the turn cache.
    t1=$(time_request "$work/session-1.json")
    emit_record "agent_turn_warmup" "1-change" "$run" "$t1" "$(footprint_json)"
    t2=$(time_request "$work/session-2.json")
    emit_record "agent_turn" "2-test" "$run" "$t2" "$(footprint_json)"
    echo "  agent_turn/2-test: $t2"

    # 3. Cold long prefill (~21k tokens) and physical memory footprint.
    pf=$(comparisons/stream-time.sh "$work/prefill-$run.json" "$target")
    extra=$(footprint_json)
    emit_record "prefill" "long" "$run" "$pf" "$extra"
    echo "  prefill/long: $pf $extra"
    # oiu derives the tokenizer.json that the Qwen4 checkpoint lacks.
    if [ -n "${TOKENIZER_FILE:-}" ]; then cp "$work/cache-$run"/tokenizers/*.json "$TOKENIZER_FILE" 2>/dev/null || true; fi

    stop_server
    run=$((run + 1))
done

echo "wrote JSONL results to $out_file"
