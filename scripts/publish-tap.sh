#!/bin/sh
# Copies the Homebrew formula of a published release to the tap. `make publish` runs it, and running it again for the same version is safe.
# A final release updates oiu and oiu-rc. A release candidate updates only oiu-rc, so only people who installed that formula get it.
# Usage: make publish-tap VERSION=1.2.3 (or 1.2.3-rc.1)
set -eu

program=oiu
class=Oiu
version=${1:?pass the version, such as 0.1.0 or 0.1.0-rc.1}

# newest prints the newest of two versions. A final version sorts after its own candidates, which sort -V does only with a suffix that comes after "-rc".
newest() {
    printf '%s\n' "$1" "$2" | sed '/-/!s/$/-zz/' | sort -V | tail -n 1 | sed 's/-zz$//'
}

# formula prints the downloaded formula with another class name and a conflict with the formula $2. Both formulae of the project install the same program, so Homebrew must refuse to install them side by side, in either order.
formula() {
    awk -v class="$1" -v other="$2" -v program="$program" '
        /^class / { print "class " class " < Formula"; next }
        { print }
        /^  depends_on macos/ { print "\n  conflicts_with \"redkenrok/tap/" other "\", because: \"both install the `" program "` program\"" }
    ' "$temporary/$program.rb"
}

temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
gh repo clone RedKenrok/homebrew-tap "$temporary/tap" -- --quiet --depth 1
gh release download "v$version" --repo RedKenrok/oiu-mlx-daemon --pattern "$program.rb" --dir "$temporary"
formulas="$temporary/tap/Formula"
mkdir -p "$formulas"
name="$program-rc"
case "$version" in
    *-*) ;;
    *)
        name=$program
        formula "$class" "$program-rc" > "$formulas/$program.rb"
        ;;
esac

# A patch release can appear while candidates of a later version are out. Those testers keep the later version.
candidate=""
if [ -e "$formulas/$program-rc.rb" ]; then
    candidate=$(sed -n 's|^  url ".*/releases/download/v\([^/]*\)/.*|\1|p' "$formulas/$program-rc.rb")
fi
if [ -z "$candidate" ] || [ "$(newest "$candidate" "$version")" = "$version" ]; then
    formula "${class}Rc" "$program" > "$formulas/$program-rc.rb"
fi

cd "$temporary/tap"
git add Formula
if git diff --cached --quiet; then
    echo "publish-tap: the tap already holds $name $version"
    exit 0
fi
git commit --quiet -m "$name $version"
git push --quiet
echo "publish-tap: the tap now holds $name $version"
