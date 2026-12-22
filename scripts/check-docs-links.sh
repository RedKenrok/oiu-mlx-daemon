#!/bin/sh
# Verifies that every relative Markdown file link in README.md, docs/, and patches/ points to an existing file.
set -eu

status=0
files=$(find docs patches -type f -name '*.md' | sort)
for top in README.md CONTRIBUTING.md SECURITY.md; do
    if [ -f "$top" ]; then
        files="$top
$files"
    fi
done

while IFS= read -r file; do
    [ -n "$file" ] || continue
    dir=$(dirname "$file")
    # Extract Markdown link targets from non-fenced text and verify relative paths on disk.
    awk '
        /^```/ { in_code = !in_code; next }
        in_code { next }
        {
            line = $0
            while (match(line, /\[[^]]+\]\([^)]+\)/)) {
                token = substr(line, RSTART, RLENGTH)
                line = substr(line, RSTART + RLENGTH)
                sub(/^\[[^]]+\]\(/, "", token)
                sub(/\)$/, "", token)
                sub(/[[:space:]].*$/, "", token)
                sub(/#.*$/, "", token)
                if (token != "" && token !~ /^(https?:|mailto:)/) {
                    print NR "\t" token
                }
            }
        }
    ' "$file" | while IFS="$(printf '\t')" read -r lineno target; do
        if [ ! -e "$dir/$target" ]; then
            printf 'broken link: %s:%s -> %s\n' "$file" "$lineno" "$target" >&2
            exit 1
        fi
    done || status=1
done <<EOF
$files
EOF

if [ "$status" -ne 0 ]; then
    exit 1
fi
printf 'docs links: ok\n'
