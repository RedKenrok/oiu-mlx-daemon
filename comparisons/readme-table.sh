#!/bin/sh
# Measures the comparison in the README, and prints that section.
#
# Usage: comparisons/readme-table.sh all [ROUNDS] | speed [ROUNDS] | answers | context | table
#   all      builds both programs, runs everything below, and writes the section to table.md
#   speed    runs every row once per round with readme-bench.sh (default 2 rounds), one row after another
#   answers  compares the predictions of the two rows of oiu
#   context  finds the longest prompt that gets an answer, once per row
#   table    prints the section from the results so far
#
# Environment overrides:
#   MODELS       the rows of these models only, such as "qwen4 muse" (default "qwen4 muse mistral")
#   ROWS         these rows only, such as "omlx omlx-optimised" (default: all rows of a model)
#   MODELS_DIR   checkpoint parent directory (default $HOME/Code/_models)
#   TABLE_DIR    where the results go (default comparisons/out/readme-table). Runs add to the results that are there
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
models_dir=${MODELS_DIR:-"$HOME/Code/_models"}
export MODELS_DIR="$models_dir"
out=${TABLE_DIR:-comparisons/out/readme-table}
models=${MODELS:-qwen4 muse mistral}
drafter="$models_dir/Muse-Glimmer-1.5-30B-assistant"
tokenizer="$out/qwen4-tokenizer.json"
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

# Prints the heading above the table of a model.
heading_of() {
    case $1 in
    qwen4) echo "**Qwen4-35B-A3B** (mixture of experts, fits in memory, drafts with its own MTP head)" ;;
    muse) echo "**Muse Glimmer 1.5 30B** (dense, fits in memory, drafts with Meta's draft model)" ;;
    mistral) echo "**Mistral 5 Nano 95B** (mixture of experts, larger than the memory, draft head off)" ;;
    esac
}

# Prints the rows of a model. Mistral 5 Nano has no optimised rows, because INT8 prefill does not work for it in either program, and oMLX has no 8-bit cache for it.
rows_of() {
    [ -z "${ROWS:-}" ] || { echo "$ROWS"; return; }
    case $1 in
    mistral) echo "matched omlx" ;;
    *) echo "matched optimised omlx omlx-optimised" ;;
    esac
}

# Prints the settings of a row. "matched" has the settings that both programs share: 16-bit prompts and caches, and the same drafter. For Mistral 5 Nano, oiu keeps as many experts in memory as fit, which is close to the 35% that oMLX gets. oMLX cannot draft while it streams experts, so neither program does.
settings_of() {
    case $1-$2 in
    qwen4-matched) printf 'drafting = ["mtp", "copy"]\nkv_bits = 16\n' ;;
    qwen4-optimised) printf 'drafting = ["mtp", "copy"]\nkv_bits = 8\nprefill_bits = 8\n' ;;
    qwen4-omlx) echo '{"a8_prefill_enabled": false, "mtp_enabled": true}' ;;
    qwen4-omlx-optimised) echo '{"a8_prefill_enabled": true, "mtp_enabled": true, "turboquant_kv_enabled": true, "turboquant_kv_scheme": "affine8", "turboquant_kv_bits": 8}' ;;
    muse-matched) printf 'draft_model = "%s"\nkv_bits = 16\n' "$drafter" ;;
    muse-optimised) printf 'draft_model = "%s"\nkv_bits = 8\nprefill_bits = 8\n' "$drafter" ;;
    muse-omlx) printf '{"a8_prefill_enabled": false, "skip_vision_encoder": true, "dflash_enabled": true, "dflash_draft_model": "%s"}\n' "$drafter" ;;
    muse-omlx-optimised) printf '{"a8_prefill_enabled": true, "skip_vision_encoder": true, "dflash_enabled": true, "dflash_draft_model": "%s", "turboquant_kv_enabled": true, "turboquant_kv_scheme": "affine8", "turboquant_kv_bits": 8}\n' "$drafter" ;;
    mistral-matched) echo 'drafting = ["copy"]' ;;
    mistral-omlx) echo '{"a8_prefill_enabled": false, "mtp_enabled": false, "skip_vision_encoder": true, "moe_expert_offload_enabled": true, "moe_expert_offload_resident_fraction": 0.35}' ;;
    esac
}

# 110,000 characters are about 32,000 tokens: 31,600 to 35,000, depending on the model.
prefill_chars=110000

# Runs one row once, for its speed or for its longest prompt. Each kind has a file per row, to which the rounds are added.
run_row() { # MODEL ROW speed|context
    settings=$(settings_of "$1" "$2")
    program=oiu
    case $2 in omlx*) program=omlx ;; esac
    if [ "$3" = context ]; then
        # The longest context that these models allow, so that only the memory decides.
        if [ "$program" = omlx ]; then
            settings=$(printf '%s' "$settings" | jq -c '. + {max_context_window: 1048576}')
        else
            settings=$(printf '%s\ncontext_window = 1048576\n' "$settings")
        fi
    fi
    keep=
    [ "$1-$2-$3" != qwen4-matched-speed ] || keep=$tokenizer
    echo "=== $(date '+%H:%M:%S') $3 $1 $2"
    MEASURE=$3 PREFILL_CHARS=$prefill_chars OMLX_MODEL_SETTINGS=$settings OIU_MODEL_SETTINGS=$settings TOKENIZER_FILE=$keep \
        SERVER_LOG_FILE="$out/$1-$2-$3.log" OUT_FILE="$out/$1-$2-$3.jsonl" \
        comparisons/readme-bench.sh "$(folder_of "$1")" "$program" 1 || echo "FAILED: $3 $1 $2"
}

# Runs every row once. A row that fails does not stop the others.
run_rows() { # speed|context
    for model in $models; do for row in $(rows_of "$model"); do run_row "$model" "$row" "$1"; done; done
}

# Teacher forcing: both settings read the same prompt of 4,000 tokens and the same answer of 512 tokens, and the notes say how often they put another token first. A third run with other prompt steps shows how much of the difference is only rounding.
compare_answers() {
    compare=comparisons/engine/.build/xcode/Build/Products/Release/oiu-compare
    [ -x "$compare" ] || { echo "build oiu-compare first (docs/technical/development.md)" >&2; exit 1; }
    find vendor/mlx-swift/Source/Cmlx/mlx/mlx -name '*.cpp' | sort | head -80 | tr '\n' '\0' | xargs -0 cat > "$out/text.txt"
    for model in $models; do
        [ "$model" != mistral ] || continue
        results="$out/answers-$model"; mkdir -p "$results"
        checkpoint="$models_dir/$(folder_of "$model")"; clone=
        case $model in
        qwen4)
            [ -s "$tokenizer" ] || { echo "run \"speed\" first, which saves the tokenizer.json of Qwen4" >&2; exit 1; }
            # A folder with the checkpoint and the tokenizer. The copies are APFS clones, so they take no space.
            clone=$(mktemp -d "$out/clone.XXXXXX"); trap 'rm -rf "$clone"' EXIT
            cp -c "$checkpoint"/*.* "$clone/"; cp "$tokenizer" "$clone/tokenizer.json"
            # swift-transformers does not know the name "Qwen4Tokenizer".
            jq '.tokenizer_class = "PreTrainedTokenizer"' "$checkpoint/tokenizer_config.json" > "$clone/tokenizer_config.json"
            checkpoint=$clone; load="--backed-gb 14"; optimised="--kv-bits 8 --prompt-kernels int8"
            ;;
        muse) load="--factory vlm"; optimised="--kv-bits 8" ;;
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
    { [ ! -s "$1" ] || jq -rs --arg metric "$2" --arg case "$3" --arg field "$4" '[.[] | select(.type == "sample" and .metric == $metric and .case == $case) | .[$field]] | sort | if length == 0 then empty else (.[(length - 1) / 2 | floor] + .[length / 2 | floor]) / 2 end' "$1"; } \
        | awk -v format="$5" '{ printf format, $1; found = 1 } END { if (!found) printf "–" }'
}

# Prints the least and the most memory that a row used after its requests.
memory_of() { # FILE
    [ -s "$1" ] || { printf "–"; return; }
    jq -rs '[.[] | .phys_footprint? // empty | capture("(?<size>[0-9.]+) GB").size | tonumber] | if length == 0 then "–" elif min == max then "\(min)GB" else "\(min)GB to \(max)GB" end' "$1"
}

# Prints the longest prompt that got an answer, rounded to thousands of tokens. When the longest try passed too, more may fit.
context_of() { # FILE
    [ -s "$1" ] || { printf "–"; return; }
    jq -rs '[.[] | select(.metric == "context" and .fits)] | if length == 0 then "–" else max_by(.prompt_tokens) | "\(if .is_longest_try then "≥" else "≈" end)\(.prompt_tokens / 1000 | round)k tokens" end' "$1"
}

# Prints at how many places of the answer two runs put another token first, such as "8 of 512".
changes() { # FILE FILE
    jq -rn --slurpfile a "$1" --slurpfile b "$2" '[$a[0].top_ids, $b[0].top_ids] | transpose | "\(map(select(.[0][0] != .[1][0])) | length) of \(length)"'
}

# Prints the fewest and the most experts that oiu had in memory, as a share of all.
expert_shares() {
    cat "$out/mistral-matched-speed.log" 2>/dev/null | sed -nE 's/.* ([0-9]+) of ([0-9]+) experts per layer.*/\1 \2/p' \
        | awk '{ share = 100 * $1 / $2; if (!found || share < least) least = share; if (share > most) most = share; found = 1 } END { if (found) printf "%.0f%% to %.0f%%", least, most; else printf "–" }'
}

# Prints the Performance section of the README.
print_section() {
    echo "## Performance"
    echo
    echo "Measured on a Mac mini (M6, 32 GB) at temperature 0, and tps means tokens per second. The rows of oiu and oMLX without a note use settings that match as closely as possible: the same checkpoint, prompts read in 16 bits, a 16-bit cache, and the same way of drafting (guessing several tokens ahead). In oiu, the 16-bit cache of Qwen4 and Muse Glimmer and the draft model of Muse Glimmer are set by hand. On this Mac, the default for both is an 8-bit cache. One difference remains: oiu also drafts by copying repeated text from the conversation, which helps with file edits. The long prompt has 31,600 to 35,000 tokens, depending on the model, and each speed is the mean of two runs."
    for model in $models; do
        echo
        heading_of "$model"
        echo
        echo "| Program | Answer | File edit | Prompt of 32k tokens | Answer after it | Next agent turn | Max. context | Memory |"
        echo "|---|---|---|---|---|---|---|---|"
        for row in $(rows_of "$model"); do
            case $row in matched) program=oiu ;; optimised) program="oiu, optimised <sup>[1]</sup>" ;; omlx) program=oMLX ;; omlx-optimised) program="oMLX, optimised <sup>[2]</sup>" ;; esac
            file="$out/$model-$row-speed.jsonl"
            echo "| $program | $(middle "$file" decode story decode_tps "%.1f tps") | $(middle "$file" decode edit decode_tps "%.1f tps") | $(middle "$file" prefill long prefill_seconds "%.1fs") | $(middle "$file" prefill long decode_tps "%.1f tps") | $(middle "$file" agent_turn 2-test prefill_seconds "%.2fs") | $(context_of "$out/$model-$row-context.jsonl") | $(memory_of "$file") |"
        done
        if [ "$model" = mistral ]; then
            echo
            echo "Not all experts of Mistral 5 Nano fit in memory, so both programs read the others from the SSD. In oMLX, the share in memory is a setting, here 35%, and oMLX only frees some of it while it reads a prompt. In oiu, the share changes by itself ($(expert_shares) in these runs): oiu keeps as many experts as fit, frees some to read a long prompt in fewer steps, and takes them back after the answer. So its memory changes too."
        fi
    done
    echo
    echo "<sup>[1]</sup> Reads prompts in 8 bits (\`prefill_bits = 8\`), and stores the conversation in 8 bits (\`kv_bits = 8\`). This changes the answers of oiu a little. To show how much, oiu reads the same text twice, with the settings of its two rows, and the list counts at how many places it expects another next token. These numbers do not compare oiu with oMLX, and do not say which token is better:"
    echo
    for model in $models; do
        results="$out/answers-$model"
        [ -s "$results/optimised.json" ] || continue
        case $model in qwen4) name=Qwen4 ;; *) name="Muse Glimmer" ;; esac
        echo "- **$name** expects another token at $(changes "$results/default.json" "$results/optimised.json") places. Part of that is rounding: when only the length of the prompt steps changes, it is $(changes "$results/default.json" "$results/rounding.json")."
    done
    echo
    echo "<sup>[2]</sup> The same two choices in oMLX: \`a8_prefill_enabled\`, and \`turboquant_kv_enabled\` with the scheme \`affine8\` and 8 bits. oMLX keeps the last layer of the cache in 16 bits. How much its answers change was not measured."
}

# Builds oiu and oiu-compare from the current checkout.
build_programs() {
    make build > "$out/build.log" 2>&1 || { echo "make build failed, see $out/build.log" >&2; exit 1; }
    (cd comparisons/engine && xcodebuild build -scheme oiu-compare -configuration Release -destination platform=macOS -derivedDataPath .build/xcode -skipPackagePluginValidation -skipMacroValidation) > "$out/build-compare.log" 2>&1 \
        || { echo "the build of oiu-compare failed, see $out/build-compare.log" >&2; exit 1; }
}

case ${1:-} in
all)
    build_programs
    comparisons/readme-table.sh speed "${2:-2}" || echo "FAILED: speed"
    comparisons/readme-table.sh answers || echo "FAILED: answers"
    comparisons/readme-table.sh context || echo "FAILED: context"
    print_section > "$out/table.md"
    echo "=== $(date '+%H:%M:%S') done, the section is in $out/table.md"
    ;;
speed)
    round=1
    while [ "$round" -le "${2:-2}" ]; do run_rows speed; round=$((round + 1)); done
    ;;
answers) compare_answers ;;
context) run_rows context ;;
table) print_section ;;
*) sed -n '4,15p' "$0" >&2; exit 1 ;;
esac
