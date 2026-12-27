#!/bin/sh
# Checks scripts/apply-vendor-patches.sh on tiny git fixtures, so a change to the script cannot
# start deleting local work again. Run it from the repository root; it only writes to a
# temporary directory.

set -eu

script="$(pwd)/scripts/apply-vendor-patches.sh"
work=$(mktemp -d "${TMPDIR:-/tmp}/oiu-patch-fixtures.XXXXXX")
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

git_quiet() {
    git -c user.name=fixture -c user.email=fixture@example.invalid -c init.defaultBranch=main "$@" >/dev/null 2>&1
}

# A library repository with two files, and a series of two patches made from it.
library="$work/library"
mkdir -p "$library"
printf 'one\n' >"$library/a.txt"
printf 'two\n' >"$library/b.txt"
git_quiet -C "$library" init
git_quiet -C "$library" add .
git_quiet -C "$library" commit -m base

patches="$work/patches"
mkdir -p "$patches"
printf 'one changed\n' >"$library/a.txt"
git -C "$library" diff >"$patches/0001-change-a.patch"
git -C "$library" checkout -q -- a.txt
printf 'new\n' >"$library/new.txt"
git -C "$library" add -N new.txt
git -C "$library" diff >"$patches/0002-add-new.patch"
git -C "$library" rm -q --cached new.txt
rm "$library/new.txt"

fresh_tree() {
    rm -rf "$work/tree"
    git_quiet clone "$library" "$work/tree"
}
run() {
    (cd "$work" && sh "$script" "$@") >"$work/out" 2>&1
}

fresh_tree
check "a clean tree applies" 'run tree patches && grep -qx "one changed" "$work/tree/a.txt" && [ -f "$work/tree/new.txt" ]'
check "a second run does nothing" 'cp "$work/tree/.oiu-patches" "$work/stamp" && run tree patches && [ ! -s "$work/out" ] && cmp -s "$work/stamp" "$work/tree/.oiu-patches"'
check "verify passes on the patched tree" 'run --verify tree patches'

printf 'mine\n' >>"$work/tree/b.txt"
check "verify names an edited file" '! run --verify tree patches && grep -q "b.txt" "$work/out"'
check "an edited tree is refused" '! run tree patches && grep -q "refusing" "$work/out"'
check "the edit survives" 'grep -qx "mine" "$work/tree/b.txt"'

fresh_tree
run tree patches
printf 'legacy\n' >"$work/tree/.oiu-patches"
printf 'keep me\n' >"$work/tree/unrelated.txt"
check "a legacy stamp with an unrelated file is refused" '! run tree patches'
check "the unrelated file survives" '[ -f "$work/tree/unrelated.txt" ]'
rm "$work/tree/unrelated.txt"
check "a legacy stamp on exactly the patched tree is upgraded" 'run tree patches && grep -q "^commit=" "$work/tree/.oiu-patches"'

fresh_tree
printf 'staged\n' >"$work/tree/b.txt"
git -C "$work/tree" add b.txt
check "staged changes are refused" '! run tree patches && grep -q "staged" "$work/out"'

fresh_tree
run tree patches
printf 'other new\n' >"$work/other.txt"
cp -R "$patches" "$work/patches2"
sed 's/^+new$/+newer/' "$patches/0002-add-new.patch" >"$work/patches2/0002-add-new.patch"
check "a changed series replaces the recorded files" 'run tree patches2 && grep -qx "newer" "$work/tree/new.txt" && grep -qx "one changed" "$work/tree/a.txt"'

fresh_tree
rm -rf "$work/tree2"
git_quiet clone "$library" "$work/tree2"
mkdir -p "$work/broken"
printf 'not a patch\n' >"$work/broken/0001-broken.patch"
check "a failing second series leaves the first tree unchanged" '! run tree patches tree2 broken && [ -z "$(git -C "$work/tree" status --porcelain)" ]'

fresh_tree
rm -rf "$work/parent"
mkdir -p "$work/parent"
git_quiet -C "$work/parent" init
git_quiet -C "$work/parent" -c protocol.file.allow=always submodule add "$library" lib
git_quiet -C "$work/parent" commit -m pin
printf 'moved\n' >"$work/parent/lib/b.txt"
git_quiet -C "$work/parent/lib" commit -am moved
check "verify refuses a tree that is not at its pinned commit" '! run --verify parent/lib patches && grep -q "pins" "$work/out"'

# `parent` still holds its submodule at a commit that the parent does not pin, so put it back first.
git_quiet -C "$work/parent" -c protocol.file.allow=always submodule update --force
mkdir -p "$work/outer"
printf 'outer\n' >"$work/parent/outer.txt"
git_quiet -C "$work/parent" add outer.txt
git_quiet -C "$work/parent" commit -m outer
printf 'outer changed\n' >"$work/parent/outer.txt"
git -C "$work/parent" diff -- outer.txt >"$work/outer/0001-change-outer.patch"
git -C "$work/parent" checkout -q -- outer.txt
check "a tree and the submodule inside it each take their own patches" 'run parent outer parent/lib patches && grep -qx "outer changed" "$work/parent/outer.txt" && grep -qx "one changed" "$work/parent/lib/a.txt"'
check "verify passes on both trees, and a second run does nothing" 'run --verify parent outer parent/lib patches && run parent outer parent/lib patches && [ ! -s "$work/out" ]'

fresh_tree
mkdir -p "$work/split/required" "$work/split/speed"
cp "$patches/0001-change-a.patch" "$work/split/required/0001-change-a.patch"
cp "$patches/0002-add-new.patch" "$work/split/speed/0001-add-new.patch"
check "required and speed folders apply in order" 'run tree split && grep -qx "one changed" "$work/tree/a.txt" && [ -f "$work/tree/new.txt" ]'
check "required folder alone applies without speed patches" 'run tree split/required && grep -qx "one changed" "$work/tree/a.txt" && [ ! -f "$work/tree/new.txt" ]'

if [ "$failures" -ne 0 ]; then
    echo "$failures check(s) failed" >&2
    exit 1
fi
