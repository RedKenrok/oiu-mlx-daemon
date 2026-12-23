#!/bin/sh
# Writes the release notes of a tag to standard output: the subject of every commit since the previous tag.
# Run from the repository root with the tag checked out and earlier tags fetched.
set -eu

tag="${1:?pass the tag, such as v0.1.0}"
set -- --match 'v*'
case "$tag" in *-*) ;; *) set -- "$@" --exclude 'v*-*' ;; esac
# A tag without a release, such as v0.1.0-rc.1, reached no user, so the notes must not start from it.
while previous=$(git describe --tags --abbrev=0 "$@" "$tag^" 2>/dev/null); do
    if gh release view "$previous" >/dev/null 2>&1; then break; fi
    set -- "$@" --exclude "$previous"
done

if [ -z "$previous" ]; then
    case "$tag" in
        *-*) installation='This is a prerelease. Download the macOS Apple silicon archive below.' ;;
        *) installation='Download the archive below, or install with Homebrew: run `brew tap RedKenrok/tap`, then `brew trust --formula RedKenrok/tap/oiu`, then `brew install RedKenrok/tap/oiu`.' ;;
    esac
    cat <<EOF
oiu is a local MLX model server for Apple silicon Macs (macOS 26 Tahoe or newer, Apple silicon only). It serves one MLX checkpoint or a directory of checkpoints through the OpenAI Chat Completions API, the OpenAI Responses API, and the Anthropic Messages API, over a local Unix socket or optional HTTPS.

$installation
EOF
    exit 0
fi

printf 'Changes since %s:\n\n' "$previous"
git log --no-merges --format='- %s' "$previous..$tag"
