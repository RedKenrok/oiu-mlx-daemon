#!/bin/sh
# Writes the release notes of a tag to standard output: the subject of every commit since the previous tag.
# Run from the repository root with the tag checked out and earlier tags fetched.
set -eu

tag="${1:?pass the tag, such as v0.1.0}"
case "$tag" in
    *-*) previous=$(git describe --tags --abbrev=0 --match 'v*' "$tag^" 2>/dev/null || true) ;;
    *) previous=$(git describe --tags --abbrev=0 --match 'v*' --exclude 'v*-*' "$tag^" 2>/dev/null || true) ;;
esac

if [ -z "$previous" ]; then
    case "$tag" in
        *-*) installation='This is a prerelease. Download the macOS Apple silicon archive below.' ;;
        *) installation='Download the archive below or run `brew install RedKenrok/tap/oiu` once the Homebrew tap updates.' ;;
    esac
    cat <<EOF
oiu is a local MLX model server for Apple silicon Macs (macOS 26 Tahoe or newer, Apple silicon only). It serves one MLX checkpoint or a directory of checkpoints through the OpenAI Chat Completions API, the OpenAI Responses API, and the Anthropic Messages API, over a local Unix socket or optional HTTPS.

$installation
EOF
    exit 0
fi

printf 'Changes since %s:\n\n' "$previous"
git log --no-merges --format='- %s' "$previous..$tag"
