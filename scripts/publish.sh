#!/bin/sh
# Publishes a release from this Mac: checks, builds, packages and tests everything first, and only then creates the tag and the GitHub release. A failure before that point changes nothing on GitHub, so the same version can be tried again.
# Usage: make publish VERSION=1.2.3 (or 1.2.3-rc.1 for a prerelease, which does not reach the Homebrew tap)
set -eu

program=oiu
repository=RedKenrok/oiu-mlx-daemon
version=${1:?pass the version, such as 0.1.0 or 0.1.0-rc.1}
tag="v$version"
archive="$program-$version-darwin-arm64.tar.gz"
check_tap="$program/release-check"
check_formula="$check_tap/$program-release-check"
own_tag=""
temporary=""

# fail prints why the release stops, and stops it.
fail() {
    echo "publish: $1" >&2
    exit 1
}

# cleanup removes the check formula, its tap and their trust entries, and a tag that was never published.
cleanup() {
    if [ -n "$temporary" ]; then
        rm -rf "$temporary"
        brew uninstall --formula "$check_formula" >/dev/null 2>&1 || true
        brew untrust --formula "$check_tap/$program" "$check_formula" >/dev/null 2>&1 || true
        brew untap "$check_tap" >/dev/null 2>&1 || true
    fi
    if [ -n "$own_tag" ]; then git tag -d "$tag" >/dev/null; fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

cd "$(dirname "$0")/.."

# The quick checks come first, so a mistake shows before the long ones start.
printf '%s\n' "$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+(-rc\.[0-9]+)?$' || fail "$version is not a version such as 1.2.3 or 1.2.3-rc.1"
for tool in brew gh jq; do command -v "$tool" >/dev/null || fail "$tool is missing"; done
[ "$(git symbolic-ref --short -q HEAD)" = main ] || fail "check out main first"
[ -z "$(git status --porcelain --ignore-submodules=dirty)" ] || fail "commit or remove the local changes first"
git fetch --quiet --tags origin main
revision=$(git rev-parse HEAD)
[ "$revision" = "$(git rev-parse origin/main)" ] || fail "main differs from origin/main; push or pull first"
if git rev-parse --quiet --verify "refs/tags/$tag" >/dev/null; then fail "$tag exists already"; fi
[ "$(gh api "repos/$repository" --jq .permissions.push)" = true ] || fail "gh has no write access to $repository; run gh auth login"

# One call checks, builds and packages, so the archive holds exactly the program that passed the checks.
EXPECTED_VERSION="$version" EXPECTED_REVISION="$revision" make check package VERSION="$version" REVISION="$revision" BASE_URL="https://github.com/$repository/releases/download/$tag"
(cd dist && shasum -a 256 -c SHA256SUMS)

# The archive is not on GitHub yet, so the audit reads the real formula, and the installation uses a copy that points to the local archive. The copy has its own name and is keg-only (Homebrew does not link it), so it leaves an installed $program alone.
echo "publish: checking the Homebrew formula"
export HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1
temporary=$(mktemp -d)
brew untap "$check_tap" >/dev/null 2>&1 || true
brew tap-new --no-git "$check_tap" >/dev/null
formulas="$(brew --repository "$check_tap")/Formula"
cp "dist/$program.rb" "$formulas/$program.rb"
awk -v url="file://$PWD/dist/$archive" '
    /^class / { print "class OiuReleaseCheck < Formula"; next }
    /^  url / { print "  url \"" url "\""; next }
    /^  depends_on arch/ { print "  keg_only \"it only checks a release\"\n" }
    { print }
' "dist/$program.rb" > "$formulas/$program-release-check.rb"
brew trust --formula "$check_tap/$program" "$check_formula"
brew audit --strict --formula "$check_tap/$program"
brew install --formula "$check_formula"
brew test "$check_formula"

# The notes need the tag. It stays on this Mac until GitHub creates the same tag together with the release.
git tag "$tag" "$revision"
own_tag=yes
sh scripts/release-notes.sh "$tag" > "$temporary/notes.md"
set -- "dist/$archive" "dist/$program-$version-darwin-arm64.manifest.json" dist/SHA256SUMS "dist/$program.rb"
case "$version" in *-*) set -- "$@" --prerelease ;; esac
gh release create "$tag" "$@" --repo "$repository" --target "$revision" --title "$program $version" --notes-file "$temporary/notes.md"
own_tag=""

case "$version" in
    *-*) echo "publish: published prerelease $tag; the Homebrew tap is unchanged" ;;
    *)
        sh scripts/publish-tap.sh "$version" || fail "$tag is published, but the tap is not updated; run: make publish-tap VERSION=$version"
        echo "publish: published $tag"
        ;;
esac
