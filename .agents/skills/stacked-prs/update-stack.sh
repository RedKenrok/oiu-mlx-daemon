#!/bin/sh
# Keeps stacked pull requests free of conflicts after a squash.
#
# Usage: update-stack.sh [--watch]
#   --watch  keep running while you merge a stack, until no pull request waits for another one
#
# A squash gives the default branch a new commit that the next branch does not know, so Git sees the same change twice. For each of your open pull requests that was stacked on a squashed one, this script adds a merge of the default branch, with the last commit that both branches share as the common start. It finds those pull requests itself, and leaves all others alone.
#
# It only adds commits and never force pushes. It changes no local branch or file. When a real conflict remains, it pushes nothing for that branch, names the files, and ends with status 1.
set -u

watch=no
case "$#:${1:-}" in
0:) ;;
1:--watch) watch=yes ;;
*)
    echo "usage: $0 [--watch]" >&2
    exit 2
    ;;
esac
main=$(gh repo view --json defaultBranchRef --jq .defaultBranchRef.name) && [ -n "$main" ] || exit 1
tab=$(printf '\t')
reported=

# Prints a problem once, because --watch sees the same one in each round.
report() { # KEY MESSAGE
    case "$reported" in *"[$1]"*) return ;; esac
    reported="$reported[$1]"
    echo "$2" >&2
}

# Fetches the heads of the merged pull requests that are not here yet. GitHub keeps them after it deletes the branch.
fetch_heads() { # MERGED
    missing=$(echo "$1" | while IFS="$tab" read -r number head; do
        [ -z "$number" ] || git cat-file -e "$head^{commit}" 2>/dev/null || echo "refs/pull/$number/head"
    done)
    # $missing holds one reference per word.
    [ -z "$missing" ] || git fetch --quiet origin $missing
}

# Adds the default branch to one pull request, when it holds commits of a squashed one.
update() { # NUMBER BRANCH MERGED
    branch="origin/$2"
    start=$(git merge-base "origin/$main" "$branch") || return 1
    original=$start
    # The start moves up to the last commit that the branch shares with a squashed one.
    for head in $(echo "$3" | cut -f 2); do
        shared=$(git merge-base "$head" "$branch") || continue
        if git merge-base --is-ancestor "$start" "$shared"; then start=$shared; fi
    done
    [ "$start" != "$original" ] || return 0
    if ! tree=$(git merge-tree --write-tree --name-only --no-messages --merge-base="$start" "origin/$main" "$branch"); then
        report "$1 $(git rev-parse "origin/$main" "$branch" | tr '\n' ' ')" "#$1 ($2) has a real conflict with $main, so nothing was pushed. Start of the merge: $start. Files:
$(echo "$tree" | tail -n +2)"
        return 1
    fi
    commit=$(git commit-tree "$tree" -p "$branch" -p "origin/$main" -m "Merge $main into $2" -m "Signed-off-by: $(git config user.name) <$(git config user.email)>") || return 1
    git push --quiet origin "$commit:refs/heads/$2" || return 1
    echo "#$1 ($2) now contains $main, and is ready to merge."
}

# Goes through all open pull requests once. Sets `waiting` to the number of those that still have another open one below them.
round() {
    waiting=0
    git fetch --quiet --prune origin || return 1
    open=$(gh pr list --author @me --state open --limit 100 --json number,headRefName,baseRefName,isCrossRepository --jq 'sort_by(.number) | .[] | select(.isCrossRepository | not) | [.number, .headRefName, .baseRefName] | @tsv') || return 1
    merged=$(gh pr list --state merged --base "$main" --limit 50 --json number,headRefOid --jq '.[] | [.number, .headRefOid] | @tsv') || return 1
    fetch_heads "$merged" || return 1
    result=0
    while IFS="$tab" read -r number name base; do
        [ -n "$number" ] || continue
        # GitHub moves a pull request to the default branch some seconds after it deletes the branch below it.
        if [ "$base" != "$main" ] && git rev-parse --quiet --verify "refs/remotes/origin/$base" >/dev/null; then
            waiting=$((waiting + 1))
            continue
        fi
        update "$number" "$name" "$merged" || result=1
    done <<END
$open
END
    return $result
}

if [ "$watch" = no ]; then
    round
    exit
fi
echo "Merge the lowest pull request of a stack, and wait for \"ready\" before the next one. Press Ctrl-C to stop."
while :; do
    # A round that failed, for example without a network, runs again.
    if round && [ "$waiting" -eq 0 ]; then
        echo "No pull request waits for another one."
        exit 0
    fi
    sleep 10
done
