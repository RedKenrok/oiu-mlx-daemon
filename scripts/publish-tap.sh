#!/bin/sh
# Copies the Homebrew formula of a published final release to the tap. `make publish` runs it, and running it again for the same version is safe.
# Usage: make publish-tap VERSION=1.2.3
set -eu

program=oiu
version=${1:?pass the version, such as 0.1.0}
case "$version" in *-*) echo "publish-tap: a prerelease does not belong in the tap" >&2; exit 1 ;; esac

temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
gh repo clone RedKenrok/homebrew-tap "$temporary/tap" -- --quiet --depth 1
mkdir -p "$temporary/tap/Formula"
gh release download "v$version" --repo RedKenrok/oiu-mlx-daemon --pattern "$program.rb" --dir "$temporary/tap/Formula" --clobber
cd "$temporary/tap"
git add "Formula/$program.rb"
if git diff --cached --quiet; then
    echo "publish-tap: the tap already holds $program $version"
    exit 0
fi
git commit --quiet -m "$program $version"
git push --quiet
echo "publish-tap: the tap now holds $program $version"
