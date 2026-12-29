#!/bin/sh
# Checks that the generated kernel text of mlx-swift equals the kernel headers of MLX.
#
# mlx-swift holds two copies, and patches/mlx/ changes only the original. MLX compiles the text in
# Source/Cmlx/mlx-generated/*.cpp at run time, so a build does not show a difference. Each block of
# such a file names its header, so this script writes the same blocks again, as MLX's
# make_compiled_preamble.sh does, and compares them. It does not notice a header that is missing from
# such a file. The files in mlx-generated/metal/ are compiled during the build, and differ from the
# original only in the paths that they include.

set -eu

[ "$#" -eq 1 ] || {
    echo "usage: $0 <mlx-swift tree>" >&2
    exit 2
}
generated="$1/Source/Cmlx/mlx-generated"
sources="$1/Source/Cmlx/mlx"

work=$(mktemp -d "${TMPDIR:-/tmp}/oiu-kernels.XXXXXX")
trap 'rm -rf "$work"' EXIT

# Writes the blocks of the headers that a generated file names, in the same order.
expected_blocks() {
    line="///////////////////////////////////////////////////////////////////////////////"
    sed -n 's|^// Contents from "\(.*\)"$|\1|p' "$1" | while IFS= read -r header; do
        [ -f "$sources/$header" ] || {
            echo "$1 names $header, which does not exist" >&2
            exit 1
        }
        printf '%s\n// Contents from "%s"\n%s\n\n#line 1 "%s"\n' "$line" "$header" "$line" "$header"
        grep -v -e '#include ".*.h"' -e '#pragma once' "$sources/$header" || true
        echo
    done
    echo "$line"
}

checked=0
status=0
for file in "$generated"/*.cpp; do
    grep -q '^// Contents from "' "$file" || continue
    checked=$((checked + 1))
    awk '/^\)preamble"/ { exit } /^\/\/\/\/\/\/\/\// { inside = 1 } inside' "$file" >"$work/actual"
    expected_blocks "$file" >"$work/expected"
    if ! diff -u "$work/expected" "$work/actual" >"$work/difference"; then
        echo "$file differs from the headers of MLX:" >&2
        head -n 40 "$work/difference" >&2
        status=1
    fi
done
[ "$checked" -gt 0 ] || {
    echo "no generated kernels found in $generated" >&2
    exit 1
}

# The headers for tensor units (nax) are not part of the build: MLX compiles them only at run time,
# from the text that is checked above.
find "$generated/metal" -type f ! -name '*nax*.h' >"$work/built"
while IFS= read -r file; do
    checked=$((checked + 1))
    source="$sources/mlx/backend/metal/kernels/${file#"$generated"/metal/}"
    [ -f "$source" ] || {
        echo "$file has no original in $sources" >&2
        status=1
        continue
    }
    grep -v '#include "' "$source" >"$work/expected" || true
    grep -v '#include "' "$file" >"$work/actual" || true
    if ! diff -u "$work/expected" "$work/actual" >"$work/difference"; then
        echo "$file differs from $source:" >&2
        head -n 40 "$work/difference" >&2
        status=1
    fi
done <"$work/built"
[ "$status" -eq 0 ] || exit 1
echo "$checked generated kernel files match the kernels of MLX"
