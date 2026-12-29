#!/bin/sh
# Measures the comparison table in the README, and prints it.
#
# Usage: comparisons/readme-table.sh speed [ROUNDS] | answers | table
#   speed    runs every row once per round with readme-bench.sh (default 2 rounds), one row after another
#   answers  compares the predictions of the optimised settings with those of the default settings
#   table    prints the results of both as Markdown
#
# Environment overrides:
#   MODELS       the rows of these models only, such as "qwen4 muse" (default "qwen4 muse mistral")
#   MODELS_DIR   checkpoint parent directory (default $HOME/Code/_models)
#   TABLE_DIR    where the results go (default comparisons/out/readme-table). Speed runs add to the results that are there
#   QWEN4_TOKENIZER  tokenizer.json of Qwen4 for "answers", which the checkpoint lacks. oiu writes it to CACHE_DIRECTORY/tokenizers
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
models_dir=${MODELS_DIR:-"$HOME/Code/_models"}
export MODELS_DIR="$models_dir"
out=${TABLE_DIR:-comparisons/out/readme-table}
models=${MODELS:-qwen4 muse mistral}
drafter="$models_dir/Muse-Glimmer-1.5-30B-assistant"
mkdir -p "$out"

# Prints the checkpoint folder of a model.
folder_of() {
    case $1 in
    qwen4) echo Qwen4-35B-A3B-oQ4e-mtp ;;
    muse) echo Muse-Glimmer-1.5-30B-oQ4e ;;
    mistral) echo NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp ;;
    *) echo "unknown model '$1': expected qwen4, muse or mistral" >&2; exit 1 ;;
    esac
}

# Prints the rows of a model. Mistral 5 Nano has one row of oiu, because no setting makes it faster than the default.
rows_of() {
    case $1 in
    mistral) echo "matched omlx" ;;
    *) echo "matched optimised omlx" ;;
    esac
}

# Prints the settings of a row. "matched" has the settings that both programs share: 16-bit prompts and caches, and the same drafter. For Mistral 5 Nano, oiu keeps as many experts in memory as fit, which is about the 35% that oMLX gets. oMLX cannot draft while it streams experts, so neither program does.
settings_of() {
    case $1-$2 in
    qwen4-matched) echo 'mtp = true' ;;
    qwen4-optimised) printf 'mtp = true\nkv_bits = 8\nint8_prefill = true\n' ;;
    qwen4-omlx) echo '{"a8_prefill_enabled": false, "mtp_enabled": true}' ;;
    muse-matched) printf 'draft_model = "%s"\n' "$drafter" ;;
    muse-optimised) printf 'draft_model = "%s"\nint8_prefill = true\n' "$drafter" ;;
    muse-omlx) printf '{"a8_prefill_enabled": false, "skip_vision_encoder": true, "dflash_enabled": true, "dflash_draft_model": "%s"}\n' "$drafter" ;;
    mistral-matched) echo 'mtp = false' ;;
    mistral-omlx) echo '{"a8_prefill_enabled": false, "mtp_enabled": false, "skip_vision_encoder": true, "moe_expert_offload_enabled": true, "moe_expert_offload_resident_fraction": 0.35}' ;;
    esac
}

# Runs one row once. The rounds are added to one file per row.
run_row() {
    file="$out/$1-$2.jsonl"
    settings=$(settings_of "$1" "$2")
    echo "=== $(date '+%H:%M:%S') $1 $2"
    if [ "$2" = omlx ]; then
        OMLX_MODEL_SETTINGS=$settings SERVER_LOG_FILE="$out/omlx-server.log" OUT_FILE=$file \
            comparisons/readme-bench.sh "$(folder_of "$1")" omlx 1
    else
        OIU_MODEL_SETTINGS=$settings OUT_FILE=$file comparisons/readme-bench.sh "$(folder_of "$1")" oiu 1
    fi
}

# Teacher forcing: both settings read the same prompt of 4,000 tokens and the same answer of 512 tokens, and the table counts how often they put the same token first. A third run with other prompt steps shows how much of the difference is only rounding.
compare_answers() {
    compare=comparisons/engine/.build/xcode/Build/Products/Release/oiu-compare
    [ -x "$compare" ] || { echo "build oiu-compare first (docs/technical/development.md)" >&2; exit 1; }
    find vendor/mlx-swift/Source/Cmlx/mlx/mlx -name '*.cpp' | sort | head -80 | tr '\n' '\0' | xargs -0 cat > "$out/text.txt"
    for model in $models; do
        # Mistral 5 Nano has no setting that changes the numbers.
        [ "$model" != mistral ] || continue
        results="$out/answers-$model"; mkdir -p "$results"
        checkpoint="$models_dir/$(folder_of "$model")"; clone=
        case $model in
        qwen4)
            : "${QWEN4_TOKENIZER:?set it to the tokenizer.json of Qwen4}"
            # A folder with the checkpoint and the tokenizer. The copies are APFS clones, so they take no space.
            clone=$(mktemp -d "$out/clone.XXXXXX"); trap 'rm -rf "$clone"' EXIT
            cp -c "$checkpoint"/*.* "$clone/"; cp "$QWEN4_TOKENIZER" "$clone/tokenizer.json"
            # swift-transformers does not know the name "Qwen4Tokenizer".
            jq '.tokenizer_class = "PreTrainedTokenizer"' "$checkpoint/tokenizer_config.json" > "$clone/tokenizer_config.json"
            checkpoint=$clone; load="--backed-gb 14"; optimised="--kv-bits 8 --prompt-kernels int8"
            ;;
        muse) load="--factory vlm"; optimised= ;;
        esac
        # $load and $optimised hold several words, so they stay without quotes.
        "$compare" sequence --model "$checkpoint" $load --text "$out/text.txt" --length 4000 --answer 512 --out "$results/sequence.json"
        "$compare" logits --model "$checkpoint" $load --input "$results/sequence.json" --chunk 2048 --answer-chunk 1 --out "$results/default.json"
        "$compare" logits --model "$checkpoint" $load --input "$results/sequence.json" --chunk 512 --answer-chunk 1 --out "$results/rounding.json"
        MLX_ENABLE_INT8_QMM=1 "$compare" logits --model "$checkpoint" $load $optimised --input "$results/sequence.json" --chunk 2048 --answer-chunk 1 --out "$results/optimised.json"
        [ -z "$clone" ] || rm -rf "$clone"
    done
}

# Prints the middle value of one measurement over all rounds of a row.
middle() { # FILE METRIC CASE FIELD FORMAT
    jq -rs --arg metric "$2" --arg case "$3" --arg field "$4" '[.[] | select(.type == "sample" and .metric == $metric and .case == $case) | .[$field]] | sort | if length == 0 then "" else (.[(length - 1) / 2 | floor] + .[length / 2 | floor]) / 2 end' "$1" \
        | awk -v format="$5" '{ if ($1 == "") print "–"; else printf format "\n", $1 }'
}

# Prints the share of answer tokens for which two runs put the same token first.
agreement() {
    jq -rn --slurpfile a "$1" --slurpfile b "$2" '[$a[0].top_ids, $b[0].top_ids] | transpose | map(select(.[0][0] == .[1][0])) | length as $same | $same * 1000 / ($a[0].top_ids | length) | round / 10 | "\(.)%"'
}

print_table() {
    echo "| Model | Program | Answer (tokens/s) | File edit (tokens/s) | Prompt of about 20,000 tokens (s) | Next agent turn (s) | Memory |"
    echo "|---|---|---|---|---|---|---|"
    for model in $models; do
        name=$(folder_of "$model")
        for row in $(rows_of "$model"); do
            file="$out/$model-$row.jsonl"
            [ -s "$file" ] || continue
            case $model-$row in mistral-matched) program=oiu ;; *-matched) program="oiu, settings like oMLX" ;; qwen4-optimised) program="oiu, INT8 prefill and 8-bit cache" ;; *-optimised) program="oiu, INT8 prefill" ;; *-omlx) program=oMLX ;; esac
            memory=$(jq -rs '[.[] | select(.metric == "prefill") | .phys_footprint | capture("(?<size>[0-9.]+ [A-Z]+)").size] | last' "$file")
            echo "| $name | $program | $(middle "$file" decode story decode_tps %.1f) | $(middle "$file" decode edit decode_tps %.1f) | $(middle "$file" prefill long prefill_seconds %.1f) | $(middle "$file" agent_turn 2-test prefill_seconds %.2f) | $memory |"
            name=
        done
    done
    for model in $models; do
        results="$out/answers-$model"
        [ -s "$results/optimised.json" ] || continue
        echo
        echo "$(folder_of "$model"): the optimised settings put the same token first at $(agreement "$results/default.json" "$results/optimised.json") of the places. Another length of the prompt steps gives $(agreement "$results/default.json" "$results/rounding.json")."
    done
}

case ${1:-} in
speed)
    round=1
    while [ "$round" -le "${2:-2}" ]; do
        for model in $models; do for row in $(rows_of "$model"); do run_row "$model" "$row"; done; done
        round=$((round + 1))
    done
    print_table
    ;;
answers) compare_answers; print_table ;;
table) print_table ;;
*) sed -n '4,13p' "$0" >&2; exit 1 ;;
esac
