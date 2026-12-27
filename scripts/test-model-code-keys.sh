#!/bin/sh
# Checks scripts/model-code-keys.sh on a tiny tree with a stamp, because a wrong key would let a
# model continue from numbers that other code computed. Run it from the repository root; it only
# writes to a temporary directory.

set -eu

script="$(pwd)/scripts/model-code-keys.sh"
work=$(mktemp -d "${TMPDIR:-/tmp}/oiu-model-code.XXXXXX")
trap 'rm -rf "$work"' EXIT
failures=0

check() {
    if eval "$2"; then
        echo "ok   $1"
    else
        echo "FAIL $1"
        failures=$((failures + 1))
    fi
}

# Writes the stamps of both trees, as scripts/apply-vendor-patches.sh does.
stamp() {
    mkdir -p "$work/lm/Libraries" "$work/mlx"
    printf 'commit=1\npatches=1\nfile a - Libraries/One.swift\nfile b - Libraries/Two.swift\nfile c - Libraries/Both.swift\nfile d - Tests/OneTests.swift\n' >"$work/lm/.oiu-patches"
    printf 'commit=2\npatches=2\nfile e - ops.cpp\n' >"$work/mlx/.oiu-patches"
}

# Prints the key of a family, for the stamps as they are now.
key() {
    sh "$script" "$work/model-files" "$work/lm" "$work/mlx" | tr '.' '\n' | awk -v family="$1" 'found { print; exit } $0 == family { found = 1 }'
}

# Prints the families whose key differs from the first stamps after a change in one tree.
changed() {
    stamp
    sed "$2" "$work/$1/.oiu-patches" >"$work/new" && mv "$work/new" "$work/$1/.oiu-patches"
    for family in all one two; do
        eval "before=\$before_$family"
        [ "$(key $family)" = "$before" ] || printf '%s ' "$family"
    done
}

cat >"$work/model-files" <<EOF
# One and two
families one two
registry Libraries/Factory.swift
file Libraries/One.swift one
file Libraries/Two.swift two
EOF
stamp
before_all=$(key all)
before_one=$(key one)
before_two=$(key two)

check "every family has a key" '[ -n "$before_all" ] && [ -n "$before_one" ] && [ "$before_one" != "$before_two" ]'
check "a file of one model changes only its own key" '[ "$(changed lm "s/^file a/file z/")" = "all one " ]'
check "a file that is not listed changes every key" '[ "$(changed lm "s/^file c/file z/")" = "all one two " ]'
check "a new file changes every key" '[ "$(changed lm "s|^file c.*|&\\
file z - Libraries/New.swift|")" = "all one two " ]'
check "a test changes no key" '[ -z "$(changed lm "s/^file d/file z/")" ]'
check "the same code from other patches changes no key" '[ -z "$(changed lm "s/^patches=.*/patches=z/")" ]'
check "another commit changes every key" '[ "$(changed lm "s/^commit=.*/commit=z/")" = "all one two " ]'
check "a change in MLX changes every key" '[ "$(changed mlx "s/^file e/file z/")" = "all one two " ]'
rm "$work/mlx/.oiu-patches"
check "a tree without a stamp gives no keys" '[ "$(sh "$script" "$work/model-files" "$work/lm" "$work/mlx")" = unknown ]'

printf 'struct One {}\n' >"$work/lm/Libraries/One.swift"
printf 'extension Shared {\n    func two() {}\n}\n' >"$work/lm/Libraries/Two.swift"
printf 'let models = [One.self, Two.self] // the list of models\n' >"$work/lm/Libraries/Factory.swift"
printf '// Unlike One, this counts for both.\nstruct Shared {}\n' >"$work/lm/Libraries/Both.swift"
listed() { sh "$script" --check "$work/model-files" "$work/lm" 2>"$work/out"; }
check "a registry and a comment may name any model" 'listed'
printf 'let one = One()\n' >"$work/lm/Libraries/Both.swift"
check "shared code that uses the code of one model is refused" '! listed && grep -q "Both.swift counts for every family and uses One" "$work/out"'
printf 'Shared().two()\n' >"$work/lm/Libraries/Both.swift"
check "shared code that uses an extension of one model is refused" '! listed && grep -q "uses two" "$work/out"'
rm "$work/lm/Libraries/Both.swift" "$work/lm/Libraries/One.swift"
check "a listed file that does not exist is refused" '! listed && grep -q "One.swift, which does not exist" "$work/out"'
echo 'file Libraries/Three.swift three' >>"$work/model-files"
check "a family without a key is refused" '! listed && grep -q "names the family three" "$work/out"'

if [ "$failures" -ne 0 ]; then
    echo "$failures check(s) failed" >&2
    exit 1
fi
