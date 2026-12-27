#!/bin/sh
# Shows which patches depend on the text of an earlier patch. It leaves out one patch at a time and
# applies the others in the order of the `series` file, in a temporary worktree of the tree's pinned
# commit. Every later patch that then fails is printed with the files in which it fails. The tree
# itself does not change.
#
# Two patches can also depend on each other in what the code does. This script does not see that.

set -eu

if [ "$#" -lt 2 ]; then
    echo "usage: $0 <tree> <patch-dir> [<patch> ...]" >&2
    echo "Without <patch>, such as qwen4/mtp-resume, it leaves out every patch in turn." >&2
    exit 2
fi

tree=$1
patch_dir=$(cd "$2" && pwd)
shift 2

# Prints the patches of the series in order, one name without its extension per line.
patch_names() {
    sed -e 's/#.*//' "$patch_dir/series" | awk 'NF { sub(/\.patch$/, "", $2); print $2 }'
}

work=$(mktemp -d "${TMPDIR:-/tmp}/oiu-patch-dependencies.XXXXXX")
cleanup() {
    git -C "$tree" worktree remove --force "$work/tree" >/dev/null 2>&1 || true
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
git -C "$tree" worktree add -q --detach "$work/tree" HEAD

names=$(patch_names)

# The full series must apply, or every result below would be wrong.
for name in $names; do
    git -C "$work/tree" apply "$patch_dir/$name.patch" || { echo "$name does not apply in the full series" >&2; exit 1; }
done

selected=${*:-$names}
for skipped in $selected; do
    echo "$names" | grep -qxF "$skipped" || { echo "$skipped is not in $patch_dir/series" >&2; exit 1; }
    git -C "$work/tree" reset -q --hard
    git -C "$work/tree" clean -fdq
    count=0
    : >"$work/report"
    for name in $names; do
        [ "$name" = "$skipped" ] && continue
        if ! git -C "$work/tree" apply "$patch_dir/$name.patch" 2>"$work/errors"; then
            count=$((count + 1))
            files=$(sed -n -e 's/^error: patch failed: \(.*\):[0-9]*$/\1/p' -e 's/^error: \(.*\): No such file or directory$/\1/p' "$work/errors" | sed 's|.*/||' | sort -u | tr '\n' ' ')
            echo "    $name: $files" >>"$work/report"
        fi
    done
    echo "without $skipped: $count"
    cat "$work/report"
done
