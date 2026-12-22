#!/bin/sh
# Regenerates THIRD_PARTY_NOTICES from the checked-out Swift packages and vendored submodules.
# Run after `make build` or `make test` so .build/xcode/SourcePackages/checkouts is populated.

set -eu

output="THIRD_PARTY_NOTICES"
checkouts=".build/xcode/SourcePackages/checkouts"

if [ ! -d "$checkouts" ]; then
    echo "notices: $checkouts not found; run make build or make test first" >&2
    exit 1
fi

# Prints one titled section: the title, and then every file given after it.
print_section() {
    title="$1"
    shift
    printf -- '\n--------------------------------------------------------------------------------\n'
    printf '%s\n' "$title"
    printf -- '--------------------------------------------------------------------------------\n\n'
    cat "$@"
    printf '\n'
}

# Prints a section for every licence and notice file in a source tree, nested libraries included.
# The Apache licence requires the NOTICE files, not only the licence text. Tests and tools are left
# out, because they are not part of the program.
print_tree() {
    tree="$1"
    name=$(basename "$tree")
    find "$tree" \( -name .git -o -name .build -o -name Tests -o -name tests -o -name tools -o -name skills -o -name benchmarks -o -name python \) -prune \
        -o -type f \( -name 'LICENSE*' -o -name 'COPYING*' -o -name 'NOTICE*' \) -print | sort | while IFS= read -r file; do
        print_section "$name: ${file#"$tree"/}" "$file"
    done
}

{
    printf 'Third-party notices for oiu\n'
    printf '===========================\n\n'
    printf 'oiu includes the following third-party Swift packages and vendored libraries.\n'

    for tree in vendor/mlx-swift-lm vendor/mlx-swift "$checkouts"/*; do
        [ -d "$tree" ] || continue
        print_tree "$tree"
    done

    # pocketfft is one header inside MLX, and its licence is the first comment of that header.
    pocketfft=vendor/mlx-swift/Source/Cmlx/mlx/mlx/3rdparty/pocketfft.h
    license_comment=$(mktemp)
    trap 'rm -f "$license_comment"' EXIT
    sed '/^\*\/$/q' "$pocketfft" > "$license_comment"
    print_section "pocketfft" "$license_comment"

    if [ -d patches ]; then
        # Exclude oiu's own MIT patch licence so only third-party licences are bundled.
        find patches -type f \
            \( -name 'NOTICE*' -o -name 'THIRD_PARTY*' -o -name '*.notice' -o -name 'LICENSE*' -o -name 'COPYING*' \) \
            ! -path 'patches/LICENSE-MIT' | sort | while IFS= read -r notice_file; do
            printf -- '\n--------------------------------------------------------------------------------\n'
            printf '%s\n' "$notice_file"
            printf -- '--------------------------------------------------------------------------------\n\n'
            cat "$notice_file"
            printf '\n'
        done
    fi
} > "$output"

echo "wrote $output"
