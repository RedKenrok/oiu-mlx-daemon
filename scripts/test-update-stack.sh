#!/bin/sh
# Checks .agents/skills/stacked-prs/update-stack.sh on a throwaway repository with a stand-in for gh, so that a change to the script cannot push a wrong merge. Run it from the repository root; it only writes to a temporary directory.
set -eu

script="$(pwd)/.agents/skills/stacked-prs/update-stack.sh"
work=$(mktemp -d "${TMPDIR:-/tmp}/oiu-stack-fixtures.XXXXXX")
trap 'rm -rf "$work"' EXIT
failures=0
export GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid

check() {
    if eval "$2"; then
        echo "ok   $1"
    else
        echo "FAIL $1"
        failures=$((failures + 1))
    fi
}

# The stand-in prints what the filters of the script give for the files "open" and "merged".
mkdir "$work/bin"
cat >"$work/bin/gh" <<'END'
#!/bin/sh
case "$*" in
"repo view"*) echo main ;;
*"--state open"*) cat "$FIXTURES/open" ;;
*"--state merged"*) cat "$FIXTURES/merged" ;;
*) exit 1 ;;
esac
END
chmod +x "$work/bin/gh"
export FIXTURES="$work" PATH="$work/bin:$PATH"

git init -q --bare -b main "$work/origin"
git clone -q "$work/origin" "$work/author" 2>/dev/null
git clone -q "$work/origin" "$work/user" 2>/dev/null
git -C "$work/user" config user.name fixture
git -C "$work/user" config user.email fixture@example.invalid
cd "$work/author"
git checkout -q -b main 2>/dev/null || true

# Commits a file with one line per argument, and pushes the branch.
commit() { # FILE LINES...
    file=$1; shift
    printf '%s\n' "$@" >"$file"
    git add "$file"
    git commit -q -m "change $file"
    git push -q origin HEAD
}
# Squashes a branch into main as GitHub does, keeps its head, and deletes it.
squash() { # NUMBER BRANCH
    git fetch -q origin
    git push -q origin "origin/$2:refs/pull/$1/head"
    printf '%s\t%s\n' "$1" "$(git rev-parse "origin/$2")" >>"$work/merged"
    tree=$(git merge-tree --write-tree origin/main "origin/$2")
    git push -q origin "$(git commit-tree "$tree" -p origin/main -m "squash $2"):refs/heads/main" ":refs/heads/$2"
    git fetch -q --prune origin
}
open() { printf '%s\t%s\t%s\n' "$@" >"$work/open"; }
run() { (cd "$work/user" && sh "$script") >"$work/out" 2>&1; }
head_of() { git -C "$work/origin" rev-parse "$1"; }
content() { git -C "$work/origin" show "$1:$2" | tr '\n' ' '; }
merges_cleanly() { git -C "$work/origin" merge-tree --write-tree main "$1" >/dev/null 2>&1; }
: >"$work/merged"

# Three stacked branches change the same line, and one branch stands alone.
commit a one two three
git checkout -q -b alone && commit b alone
git checkout -q -b low main && commit a one low three
git checkout -q -b middle && commit a one middle three
git checkout -q -b high && commit a one high three
# The lowest branch gets one more commit after the next one was made.
git checkout -q low && commit c late

open 1 low main 2 middle low 3 high middle 4 alone main
before=$(git -C "$work/origin" show-ref)
check "nothing changes before a merge" 'run && [ ! -s "$work/out" ] && [ "$before" = "$(git -C "$work/origin" show-ref)" ]'

squash 1 low
open 2 middle low 3 high middle 4 alone main
middle=$(head_of middle); high=$(head_of high); alone=$(head_of alone)
check "the squash causes a conflict" '! merges_cleanly middle'
check "the next branch is updated, also before GitHub moves it" 'run && grep -q "^#2 (middle) .*ready" "$work/out" && merges_cleanly middle'
check "it keeps its own change and gets those of main" '[ "$(content middle a)" = "one middle three " ] && [ "$(content middle c)" = "late " ]'
check "its old commits stay" 'git -C "$work/origin" merge-base --is-ancestor "$middle" middle && git -C "$work/origin" merge-base --is-ancestor main middle'
check "the other branches stay as they are" '[ "$high" = "$(head_of high)" ] && [ "$alone" = "$(head_of alone)" ]'
open 2 middle main 3 high middle 4 alone main
middle=$(head_of middle)
check "a second run does nothing" 'run && [ ! -s "$work/out" ] && [ "$middle" = "$(head_of middle)" ]'

squash 2 middle
open 3 high main 4 alone main
check "the branch above follows after the next squash" 'run && merges_cleanly high && [ "$(content high a)" = "one high three " ] && [ "$(content high c)" = "late " ]'
squash 3 high

# Main changes the line that the upper branch also changes.
git checkout -q -b below origin/main && commit d below
git checkout -q -b above && commit a one above three
squash 5 below
git checkout -q -B main origin/main && commit a one other three
open 6 above main
above=$(head_of above)
check "a real conflict pushes nothing and names the file" '! run && grep -qx a "$work/out" && [ "$above" = "$(head_of above)" ]'
check "an unknown option is refused" '! sh "$script" --force 2>/dev/null'

[ "$failures" -eq 0 ] || { echo "$failures checks failed" >&2; cat "$work/out" >&2; exit 1; }
