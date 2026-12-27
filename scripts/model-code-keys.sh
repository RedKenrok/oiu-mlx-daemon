#!/bin/sh
# Prints one checksum per model family over the patched vendor code that the family can use, as one
# word for the build metadata: `all.CHECKSUM.qwen4.CHECKSUM...`. A saved prompt cache holds numbers
# that this code computed, so the checksum is part of the name of the cache folder. A change in the
# code of one model then keeps the caches of the others.
#
# A checksum covers the pinned commits of all trees and every patched file, as the stamps of
# scripts/apply-vendor-patches.sh record them. It leaves out tests, and files that the list
# `model-files` gives to other families only.
#
# With --check it instead reads the source files, and fails when a file uses a name that is declared
# in a file of fewer families, because a change there could then change a model that keeps its caches.

set -eu

check=false
if [ "${1:-}" = --check ]; then
    check=true
    shift
fi
if [ "$#" -lt 2 ]; then
    echo "usage: $0 [--check] <model-files> <mlx-swift-lm tree> [<other tree> ...]" >&2
    exit 2
fi
model_files=$1
shift
tree=$1

problem=$(awk '
    /^#/ || !NF { next }
    $1 == "families" { for (i = 2; i <= NF; i++) family[$i] = 1; next }
    $1 == "registry" && NF == 2 { next }
    $1 != "file" || NF < 3 { print "holds a line that it cannot read: " $0; exit }
    { for (i = 3; i <= NF; i++) if (!($i in family)) { print "names the family " $i ", which has no key"; exit } }
    seen[$2]++ { print "lists " $2 " twice"; exit }' "$model_files")
[ -z "$problem" ] || { echo "$model_files $problem" >&2; exit 1; }

if ! $check; then
    # A tree without a stamp was not patched by this repository, so its code is not known.
    for stamped in "$@"; do
        [ -f "$stamped/.oiu-patches" ] || { echo unknown; exit 0; }
    done
    families=$(awk '$1 == "families" { for (i = 2; i <= NF; i++) print $i }' "$model_files")
    keys=
    for family in all $families; do
        key=$(for stamped in "$@"; do cat "$stamped/.oiu-patches"; done | awk -v family="$family" -v model_files="$model_files" '
            BEGIN {
                while ((getline line < model_files) > 0) {
                    count = split(line, part, " ")
                    if (part[1] != "file") continue
                    other[part[2]] = family != "all"
                    for (i = 3; i <= count; i++) if (part[i] == family) other[part[2]] = 0
                }
            }
            /^commit=/ { print; next }
            /^file / {
                path = $0; sub(/^file [^ ]+ [^ ]+ /, "", path)
                if (path !~ /^Tests\// && !other[path]) print
            }' | shasum -a 256 | cut -c 1-16)
        keys="${keys:+$keys.}$family.$key"
    done
    printf '%s\n' "$keys"
    exit 0
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/oiu-model-files.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Copies without comments, because a comment may name the code of any model.
(cd "$tree" && find Libraries -name '*.swift' -type f ! -path 'Libraries/MLXDecisions/*' ! -path 'Libraries/IntegrationTestHelpers/*') >"$work/sources"
while IFS= read -r source; do
    mkdir -p "$work/tree/$(dirname "$source")"
    sed -e 's|//.*||' "$tree/$source" >"$work/tree/$source"
done <"$work/sources"

status=0
awk '$1 == "file" { print $2 }' "$model_files" >"$work/listed"
while IFS= read -r listed; do
    if [ ! -f "$work/tree/$listed" ]; then
        echo "$model_files lists $listed, which does not exist" >&2
        status=1
        continue
    fi
    # The names that other files can use: declarations at the top level, and the functions and
    # properties that an extension adds to a type of another file.
    awk '
        function declared(line,   count, part, i, name) {
            if (line ~ /(^| )(private|fileprivate|override) /) return ""
            count = split(line, part, /[ \t]+/)
            for (i = 1; i < count; i++)
                if (part[i] ~ /^(func|class|struct|enum|protocol|actor|typealias|let|var)$/) {
                    name = part[i + 1]; sub(/[^A-Za-z0-9_].*/, "", name)
                    if (name !~ /^(func|var|let|subscript)?$/) return name
                }
            return ""
        }
        /^[A-Za-z@]/ { name = declared($0); if (name != "") { own[name] = 1; print name } }
        /^(public |package )?extension / { extended = $0; sub(/^.*extension /, "", extended); sub(/[^A-Za-z0-9_].*/, "", extended) }
        /^}/ { extended = "" }
        extended != "" && /^    [A-Za-z@]/ { name = declared($0); if (name != "") members[++total] = extended " " name }
        END { for (i = 1; i <= total; i++) { split(members[i], part, " "); if (!(part[1] in own)) print part[2] } }' "$work/tree/$listed" | sort -u >"$work/top"
    [ -s "$work/top" ] || continue
    (cd "$work/tree" && grep -r -l -w -F -f "$work/top" Libraries || true) >"$work/users"
    while IFS= read -r user; do
        [ "$user" != "$listed" ] || continue
        missing=$(awk -v user="$user" -v listed="$listed" '
            $1 == "families" { for (i = 2; i <= NF; i++) all[$i] = 1 }
            $1 == "registry" && $2 == user { skip = 1 }
            $1 == "file" && $2 == user { found = 1; for (i = 3; i <= NF; i++) uses[$i] = 1 }
            $1 == "file" && $2 == listed { for (i = 3; i <= NF; i++) owner[$i] = 1 }
            END {
                if (skip) exit
                if (!found) { print "every family"; exit }
                for (name in uses) if (!(name in owner)) { print name; exit }
            }' "$model_files")
        if [ -n "$missing" ]; then
            name=$(grep -o -w -F -f "$work/top" "$work/tree/$user" | head -n 1)
            echo "$user counts for $missing and uses $name, but $model_files does not list its file $listed for it" >&2
            status=1
        fi
    done <"$work/users"
done <"$work/listed"
exit "$status"
