#!/bin/sh
# Applies directories of git patches to vendor submodule trees and records what it did in a stamp
# file in each tree. It changes nothing it cannot account for: a tree must be clean, already hold
# exactly the patched files, or hold exactly the files its stamp recorded. Every series is first
# rehearsed in a temporary worktree, and no tree changes until every series has passed, so an
# interrupted or failed run never leaves one tree on a new series and the other on an old one.
#
# Each directory holds a file `series` with one patch per line, in the order of application: the set
# (`required` or `speed`) and the file. With --required, the `speed` patches are left out.
#
# With --verify, it only checks: each tree is at the commit its parent pins, has no staged changes,
# and holds exactly its commit plus its patches. It exits 1 and names the first difference otherwise.

set -eu

usage() {
    echo "usage: $0 [--verify] [--required] <tree> <patch-dir> [<tree> <patch-dir> ...]" >&2
    exit 2
}

verify=false
required_only=false
while :; do
    case "${1:-}" in
        --verify) verify=true ;;
        --required) required_only=true ;;
        *) break ;;
    esac
    shift
done
if [ "$#" -lt 2 ] || [ $(($# % 2)) -ne 0 ]; then
    usage
fi

repo_root=$(pwd)
state_dir=$(mktemp -d "${TMPDIR:-/tmp}/oiu-patch-state.XXXXXX")
rehearsal=""
rehearsal_tree=""
cleanup() {
    if [ -n "$rehearsal" ]; then
        git -C "$rehearsal_tree" worktree remove --force "$rehearsal" >/dev/null 2>&1 || rm -rf "$rehearsal"
    fi
    rm -rf "$state_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

fail() {
    echo "$1" >&2
    exit 1
}

# Lists the patches that the `series` file of a directory names, one path per line. It fails when the
# file and the directory disagree, because a patch that nobody lists would silently not apply.
patch_list() {
    series="$1/series"
    [ -f "$series" ] || fail "$1 has no series file"
    lines=$(sed -e 's/#.*//' "$series" | awk 'NF')
    [ -n "$lines" ] || fail "no patches found in $series"
    # The required set must build without the speed set, so it cannot depend on a speed patch before it.
    problem=$(printf '%s\n' "$lines" | awk '
        NF != 2 || ($1 != "required" && $1 != "speed") { print "holds a line that is not a set and a file: " $0; exit }
        seen[$2]++ { print "lists " $2 " twice"; exit }
        $1 == "speed" { speed = $2 }
        $1 == "required" && speed != "" { print "lists the required patch " $2 " after the speed patch " speed; exit }')
    [ -z "$problem" ] || fail "$series $problem"
    printf '%s\n' "$lines" | awk '{ print $2 }' | LC_ALL=C sort >"$state_dir/listed"
    (cd "$1" && find . -name '*.patch' -type f) | cut -c 3- | LC_ALL=C sort >"$state_dir/present"
    missing=$(LC_ALL=C comm -23 "$state_dir/listed" "$state_dir/present" | head -n 1)
    [ -z "$missing" ] || fail "$series lists $missing, which does not exist"
    unlisted=$(LC_ALL=C comm -13 "$state_dir/listed" "$state_dir/present" | head -n 1)
    [ -z "$unlisted" ] || fail "$series does not list $unlisted"
    while IFS= read -r patch; do
        [ -f "$1/${patch%.patch}.md" ] || fail "$1/$patch has no note ${patch%.patch}.md"
    done <"$state_dir/listed"
    printf '%s\n' "$lines" | awk -v directory="$1" -v required_only="$required_only" '
        required_only != "true" || $1 == "required" { print directory "/" $2 }'
}

# Prints one line per file that differs from HEAD: its checksum, whether it is executable, and its
# path, sorted, so two trees with the same changes print the same text. Changed files inside a nested
# submodule are left out, because that tree has patches and a stamp of its own.
hash_dirty_files() {
    # Porcelain output quotes unusual paths, which the parsing below would misread.
    if git -C "$1" -c core.quotePath=false status --porcelain --untracked-files=all --ignore-submodules=dirty | cut -c 4- | grep -q '^"'; then
        fail "$1 holds a path with quotes or control characters, which this script cannot handle"
    fi
    git -C "$1" -c core.quotePath=false status --porcelain --untracked-files=all --ignore-submodules=dirty | while IFS= read -r line; do
        path=$(printf '%s\n' "$line" | cut -c 4-)
        case "$path" in
            .oiu-patches | .oiu-patches.tmp) continue ;;
        esac
        if [ -f "$1/$path" ]; then
            sum=$(shasum "$1/$path" | cut -d ' ' -f 1)
            # The permission bits, not test -x, which reports every file in some synced folders as
            # executable.
            mode=-
            case $(stat -f '%Lp' "$1/$path") in *[1357]*) mode=x ;; esac
            printf 'file %s %s %s\n' "$sum" "$mode" "$path"
        else
            printf 'file deleted - %s\n' "$path"
        fi
    done | LC_ALL=C sort
}

# Applies every patch of a list to a tree, stopping at the first that does not apply.
apply_series() {
    target="$1"
    list="$2"
    printf '%s\n' "$list" | while IFS= read -r patch; do
        case "$patch" in
            /*) absolute="$patch" ;;
            *) absolute="$repo_root/$patch" ;;
        esac
        if ! (cd "$target" && git apply "$absolute"); then
            echo "$patch does not apply to $target" >&2
            exit 1
        fi
    done
}

# Prints the commit the parent repository pins for a submodule tree, or nothing outside a parent.
pinned_commit() {
    parent=$(git -C "$1" rev-parse --show-superproject-working-tree 2>/dev/null || true)
    [ -z "$parent" ] && return 0
    tree_root=$(cd "$1" && pwd -P)
    parent_root=$(cd "$parent" && pwd -P)
    git -C "$parent_root" ls-tree HEAD "${tree_root#"$parent_root"/}" | awk '{ print $3 }'
}

# Decides what to do with one tree and records it in the state directory as "skip", "stamp",
# "apply" or "reset". Exits when the tree holds changes that the patches cannot explain.
plan_tree() {
    index="$1"
    tree="$2"
    patch_dir="$3"
    stamp="$tree/.oiu-patches"
    list=$(patch_list "$patch_dir")
    [ -n "$list" ] || fail "no patches found in $patch_dir"
    patch_sum=$(printf '%s\n' "$list" | while IFS= read -r patch; do cat "$patch"; done | shasum | cut -d ' ' -f 1)
    printf '%s\n' "$list" >"$state_dir/$index.list"
    printf '%s\n' "$patch_sum" >"$state_dir/$index.sum"

    # A build mirror without .git cannot be compared with its commit, so its stamp is trusted.
    if [ ! -e "$tree/.git" ]; then
        if [ -f "$stamp" ] && grep -qx "patches=$patch_sum" "$stamp"; then
            echo skip >"$state_dir/$index.action"
            return 0
        fi
        fail "$tree has no .git and other patches: copy it again"
    fi

    if ! git -C "$tree" diff --cached --quiet; then
        fail "$tree has staged changes; unstage or commit them first"
    fi

    head_commit=$(git -C "$tree" rev-parse HEAD)
    printf '%s\n' "$head_commit" >"$state_dir/$index.commit"
    current=$(hash_dirty_files "$tree")
    stamp_files=""
    if [ -f "$stamp" ] && [ "$(head -n 1 "$stamp" | cut -c 1-7)" = "commit=" ]; then
        stamp_files=$(grep '^file ' "$stamp" || true)
        if ! $verify && grep -qx "commit=$head_commit" "$stamp" && grep -qx "patches=$patch_sum" "$stamp" &&
            [ "$stamp_files" = "$current" ]; then
            echo skip >"$state_dir/$index.action"
            return 0
        fi
    fi

    rehearsal=$(mktemp -d "${TMPDIR:-/tmp}/oiu-patch-test.XXXXXX")
    rehearsal_tree="$tree"
    git -C "$tree" worktree add --quiet --detach "$rehearsal" "$head_commit"
    if ! apply_series "$rehearsal" "$list"; then
        fail "the patch series does not apply to $tree at $head_commit; $tree is unchanged"
    fi
    expected=$(hash_dirty_files "$rehearsal")
    git -C "$tree" worktree remove --force "$rehearsal"
    rehearsal=""
    printf '%s\n' "$expected" >"$state_dir/$index.expected"

    if $verify; then
        pinned=$(pinned_commit "$tree")
        if [ -n "$pinned" ] && [ "$pinned" != "$head_commit" ]; then
            fail "$tree is at $head_commit, but its parent pins $pinned"
        fi
        if [ "$current" != "$expected" ]; then
            difference=$(printf '%s\n%s\n' "$current" "$expected" | LC_ALL=C sort | uniq -u | head -n 1)
            fail "$tree differs from its commit plus $patch_dir, first at: ${difference##* }"
        fi
        echo "$tree matches $head_commit plus $patch_dir"
        return 0
    fi

    if [ "$current" = "$expected" ]; then
        echo stamp >"$state_dir/$index.action"
    elif [ -z "$current" ]; then
        echo apply >"$state_dir/$index.action"
    elif [ -n "$stamp_files" ] && [ "$stamp_files" = "$current" ]; then
        # The tree holds exactly what an earlier run of this script wrote, so those files may go.
        echo reset >"$state_dir/$index.action"
    else
        fail "$tree has local changes that are neither these patches nor recorded in $stamp; refusing to overwrite"
    fi
}

# Restores the files an earlier run recorded: tracked files from HEAD, untracked files removed.
# Only those files change, so unrelated untracked files in the tree survive.
reset_tree() {
    tree="$1"
    grep '^file ' "$tree/.oiu-patches" | cut -d ' ' -f 4- | while IFS= read -r path; do
        if git -C "$tree" cat-file -e "HEAD:$path" 2>/dev/null; then
            git -C "$tree" checkout -q HEAD -- "$path"
        else
            rm -f "$tree/$path"
        fi
    done
    [ -z "$(hash_dirty_files "$tree")" ] || fail "$tree still has changes after restoring the recorded files"
}

write_stamp() {
    index="$1"
    tree="$2"
    {
        printf 'commit=%s\n' "$(cat "$state_dir/$index.commit")"
        printf 'patches=%s\n' "$(cat "$state_dir/$index.sum")"
        files=$(hash_dirty_files "$tree")
        if [ -n "$files" ]; then printf '%s\n' "$files"; fi
    } >"$tree/.oiu-patches.tmp"
    mv "$tree/.oiu-patches.tmp" "$tree/.oiu-patches"
}

index=0
for argument in "$@"; do
    index=$((index + 1))
    if [ $((index % 2)) -eq 1 ]; then
        tree="$argument"
    else
        plan_tree "$index" "$tree" "$argument"
    fi
done
$verify && exit 0

index=0
for argument in "$@"; do
    index=$((index + 1))
    if [ $((index % 2)) -eq 1 ]; then
        tree="$argument"
        continue
    fi
    action=$(cat "$state_dir/$index.action")
    case "$action" in
        skip) continue ;;
        reset) reset_tree "$tree" ;;
    esac
    if [ "$action" != stamp ]; then
        echo "applying $argument to $tree"
        apply_series "$tree" "$(cat "$state_dir/$index.list")" || fail "$argument failed on $tree after a passing rehearsal"
        [ "$(hash_dirty_files "$tree")" = "$(cat "$state_dir/$index.expected")" ] ||
            fail "$tree differs from the rehearsal after applying $argument"
    fi
    write_stamp "$index" "$tree"
done
