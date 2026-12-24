#!/bin/sh
# Smoke test for a compiled oiu binary. Verifies the shader bundle is present,
# checks version, help, settings, and offline doctor output, confirms unknown
# flags are refused, starts `oiu serve` on a temporary Unix socket to check
# /health, /v1/models, and SIGTERM shutdown, and runs a live chat completion
# when OIU_SMOKE_MODEL (or a locally generated tiny checkpoint) is available.

set -eu

binary="${1:-.build/xcode/Build/Products/Release/oiu}"
if [ ! -x "$binary" ]; then
    echo "smoke: binary not found or not executable: $binary" >&2
    exit 1
fi

binary_dir=$(dirname "$binary")
daemon_binary="$binary_dir/oiud"
if [ ! -x "$daemon_binary" ]; then
    echo "smoke: sibling daemon binary not found or not executable: $daemon_binary" >&2
    exit 1
fi
if otool -l "$daemon_binary" | grep __llvm_prf >/dev/null; then
    echo "smoke: the program contains code-coverage counters, which slow all CPU work: $daemon_binary" >&2
    exit 1
fi
if otool -L "$binary" | grep -E 'Metal\.framework|Accelerate\.framework|MLX' >/dev/null 2>&1; then
    echo "smoke: lightweight oiu CLI unexpectedly links Metal.framework, Accelerate.framework, or MLX:" >&2
    otool -L "$binary" | grep -E 'Metal\.framework|Accelerate\.framework|MLX' >&2
    exit 1
fi
if [ ! -d "$binary_dir/mlx-swift_Cmlx.bundle" ]; then
    echo "smoke: missing Metal shader bundle next to $binary" >&2
    exit 1
fi

version_json=$("$binary" --version --json)
case "$version_json" in
    *'"version"'*) ;;
    *)
        echo "smoke: missing version in --version --json output: $version_json" >&2
        exit 1
        ;;
esac
case "$version_json" in
    *'"revision"'*) ;;
    *)
        echo "smoke: missing revision in --version --json output: $version_json" >&2
        exit 1
        ;;
esac

if [ -n "${EXPECTED_VERSION:-}" ]; then
    case "$version_json" in
        *"\"version\":\"$EXPECTED_VERSION\""*) ;;
        *)
            echo "smoke: version mismatch: got $version_json, want $EXPECTED_VERSION" >&2
            exit 1
            ;;
    esac
fi

if [ -n "${EXPECTED_REVISION:-}" ]; then
    case "$version_json" in
        *"\"revision\":\"$EXPECTED_REVISION\""*) ;;
        *)
            echo "smoke: revision mismatch: got $version_json, want $EXPECTED_REVISION" >&2
            exit 1
            ;;
    esac
fi

"$binary" --help >/dev/null

tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/oiu-smoke.XXXXXX")
daemon_pid=""
cleanup() {
    if [ -n "$daemon_pid" ]; then
        kill -TERM "$daemon_pid" 2>/dev/null || true
        wait "$daemon_pid" 2>/dev/null || true
    fi
    rm -rf "$tmp_dir"
}
trap cleanup EXIT

smoke_model="${OIU_SMOKE_MODEL:-}"
if [ -z "$smoke_model" ] && [ -z "${CI:-}" ] && [ -d ".build/tiny-checkpoints/tiny-qwen35" ]; then
    smoke_model=".build/tiny-checkpoints/tiny-qwen35"
fi

if [ -n "$smoke_model" ]; then
    model_dir=$(cd "$smoke_model" && pwd)
    model_name=$(basename "$model_dir")
    serve_args="--model $model_dir"
    cat > "$tmp_dir/config.toml" <<EOF
model = "$model_dir"
socket = "$tmp_dir/oiu.sock"
cache_directory = "$tmp_dir/cache"
ssd_cache_gb = 0
keep_warm_seconds = 0
EOF
else
    model_dir="$tmp_dir/DemoModel"
    model_name="DemoModel"
    mkdir -p "$model_dir"
    printf '{}' > "$model_dir/config.json"
    printf '{}' > "$model_dir/tokenizer.json"
    : > "$model_dir/weights.safetensors"
    cat > "$tmp_dir/config.toml" <<EOF
models_directory = "$tmp_dir"
socket = "$tmp_dir/oiu.sock"
cache_directory = "$tmp_dir/cache"
EOF
fi

"$binary" settings --config "$tmp_dir/config.toml" --json >/dev/null
"$binary" doctor --config "$tmp_dir/config.toml" --json >/dev/null

if "$binary" serve --does-not-exist 1 >/dev/null 2>&1; then
    echo "smoke: expected unknown flag to fail" >&2
    exit 1
fi

# Start `oiu serve` on a temporary socket, verify /health and /v1/models, and stop with SIGTERM.
"$binary" serve --config "$tmp_dir/config.toml" >"$tmp_dir/serve.log" 2>&1 &
daemon_pid=$!

socket="$tmp_dir/oiu.sock"
ready=0
for _ in $(seq 1 50); do
    if curl -fs --unix-socket "$socket" http://localhost/health >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 0.1
done
if [ "$ready" -ne 1 ]; then
    cat "$tmp_dir/serve.log" >&2 || true
    echo "smoke: daemon did not answer /health on $socket" >&2
    exit 1
fi

health_json=$(curl -fs --unix-socket "$socket" http://localhost/health)
case "$health_json" in
    *'"status":"ok"'*) ;;
    *)
        echo "smoke: unexpected /health output: $health_json" >&2
        exit 1
        ;;
esac

models_json=$(curl -fs --unix-socket "$socket" http://localhost/v1/models)
case "$models_json" in
    *"\"id\":\"$model_name\""*) ;;
    *)
        echo "smoke: unexpected /v1/models output: $models_json" >&2
        exit 1
        ;;
esac

if [ -n "$smoke_model" ]; then
    chat_json=$(curl -fs --unix-socket "$socket" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$model_name\",\"max_tokens\":4,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" \
        http://localhost/v1/chat/completions)
    case "$chat_json" in
        *'"choices"'*) ;;
        *)
            echo "smoke: unexpected /v1/chat/completions output: $chat_json" >&2
            exit 1
            ;;
    esac
fi

kill -TERM "$daemon_pid"
wait "$daemon_pid"
daemon_pid=""

echo "smoke: passed ($binary)"
