#!/bin/sh
# Packages a compiled Release oiu binary together with MLX's .bundle shader resources,
# licenses, completions, and documentation into dist/oiu-VERSION-darwin-arm64.tar.gz,
# writes dist/SHA256SUMS, and optionally writes a Homebrew formula at dist/oiu.rb.
set -eu

version="${VERSION:-0.1.0-dev}"
expected_revision="${REVISION:-}"
base_url="${BASE_URL:-}"
binary="${OIU_BINARY:-.build/xcode/Build/Products/Release/oiu}"
dist_dir="${DIST_DIR:-dist}"

if ! printf '%s\n' "$version" | grep -Eq '^[A-Za-z0-9][A-Za-z0-9.+_-]*$'; then
    echo "package: invalid release version: $version" >&2
    exit 1
fi

if [ -n "$base_url" ]; then
    case "$base_url" in
        https://*/*) ;;
        *)
            echo "package: BASE_URL must be an HTTPS URL" >&2
            exit 1
            ;;
    esac
    case "$base_url" in
        *@*|*\?*|*#*)
            echo "package: BASE_URL must not contain credentials, query or fragment" >&2
            exit 1
            ;;
    esac
    base_url="${base_url%/}"
fi

if [ ! -x "$binary" ]; then
    echo "package: binary not found or not executable: $binary" >&2
    exit 1
fi

binary_dir=$(dirname "$binary")
daemon_binary="$binary_dir/oiud"
if [ ! -x "$daemon_binary" ]; then
    echo "package: sibling daemon binary not found or not executable: $daemon_binary" >&2
    exit 1
fi
shader_bundle="$binary_dir/mlx-swift_Cmlx.bundle"
if [ ! -d "$shader_bundle" ]; then
    echo "package: missing mlx-swift_Cmlx.bundle next to $binary" >&2
    exit 1
fi
metallib=""
for candidate in "$shader_bundle/Contents/Resources/default.metallib" "$shader_bundle/default.metallib"; do
    if [ -s "$candidate" ]; then
        metallib="$candidate"
        break
    fi
done
if [ -z "$metallib" ]; then
    echo "package: missing compiled default.metallib inside $shader_bundle" >&2
    exit 1
fi

# Verify that both oiu and sibling oiud report the exact version and revision the release archive is named after.
version_json=$("$binary" --version --json)
reported_version=$(printf '%s\n' "$version_json" | jq -r '.version // empty')
reported_revision=$(printf '%s\n' "$version_json" | jq -r '.revision // empty')
if [ "$reported_version" != "$version" ]; then
    echo "package: binary reports version '$reported_version', expected '$version'" >&2
    exit 1
fi
if [ -n "$expected_revision" ] && [ "$reported_revision" != "$expected_revision" ]; then
    echo "package: binary reports revision '$reported_revision', expected '$expected_revision'" >&2
    exit 1
fi
daemon_version_json=$("$daemon_binary" --version --json)
daemon_version=$(printf '%s\n' "$daemon_version_json" | jq -r '.version // empty')
daemon_revision=$(printf '%s\n' "$daemon_version_json" | jq -r '.revision // empty')
if [ "$daemon_version" != "$reported_version" ] || [ "$daemon_revision" != "$reported_revision" ]; then
    echo "package: oiud ($daemon_version $daemon_revision) does not match oiu ($reported_version $reported_revision)" >&2
    exit 1
fi

# Verify the shader bundle matches the binary's build (built alongside it, not left over from an older run).
if [ -f "vendor/mlx-swift/Source/Cmlx/mlx/.oiu-patches" ]; then
    stamp_mlx_patches=$(sed -n 's/^patches=//p' vendor/mlx-swift/Source/Cmlx/mlx/.oiu-patches)
    reported_mlx_patches=$(printf '%s\n' "$version_json" | jq -r '.mlx_patches // empty')
    if [ -n "$stamp_mlx_patches" ] && [ "$reported_mlx_patches" != "$stamp_mlx_patches" ]; then
        echo "package: binary mlx_patches '$reported_mlx_patches' differs from tree '$stamp_mlx_patches'" >&2
        exit 1
    fi
fi
if [ -f "vendor/mlx-swift-lm/.oiu-patches" ]; then
    stamp_lm_patches=$(sed -n 's/^patches=//p' vendor/mlx-swift-lm/.oiu-patches)
    reported_lm_patches=$(printf '%s\n' "$version_json" | jq -r '.mlx_swift_lm_patches // empty')
    if [ -n "$stamp_lm_patches" ] && [ "$reported_lm_patches" != "$stamp_lm_patches" ]; then
        echo "package: binary mlx_swift_lm_patches '$reported_lm_patches' differs from tree '$stamp_lm_patches'" >&2
        exit 1
    fi
fi
metallib_sha256=$(shasum -a 256 "$metallib" | awk '{print $1}')

for required in README.md LICENSE THIRD_PARTY_NOTICES completions/_oiu completions/oiu.bash man/oiu.1; do
    if [ ! -f "$required" ]; then
        echo "package: missing required release file: $required" >&2
        exit 1
    fi
done

mkdir -p "$dist_dir"
stage_dir=$(mktemp -d "${TMPDIR:-/tmp}/oiu-package.XXXXXX")
trap 'rm -rf "$stage_dir"' EXIT

cp "$binary" "$stage_dir/oiu"
chmod 755 "$stage_dir/oiu"
cp "$daemon_binary" "$stage_dir/oiud"
chmod 755 "$stage_dir/oiud"
for bundle in "$binary_dir"/*.bundle; do
    if [ -d "$bundle" ]; then
        cp -R "$bundle" "$stage_dir/"
    fi
done

cp README.md LICENSE THIRD_PARTY_NOTICES "$stage_dir/"
mkdir -p "$stage_dir/completions"
cp completions/_oiu completions/oiu.bash "$stage_dir/completions/"
mkdir -p "$stage_dir/man"
cp man/oiu.1 "$stage_dir/man/"
cp -R docs "$stage_dir/docs"
find "$stage_dir" -name '.DS_Store' -delete

archive_name="oiu-${version}-darwin-arm64.tar.gz"
archive_path="$dist_dir/$archive_name"
temp_archive="$dist_dir/.${archive_name}.tmp.$$"

# COPYFILE_DISABLE suppresses macOS AppleDouble (._*) metadata files in the tarball.
COPYFILE_DISABLE=1 tar -czf "$temp_archive" -C "$stage_dir" .
mv "$temp_archive" "$archive_path"

sha256=$(shasum -a 256 "$archive_path" | awk '{print $1}')
printf '%s  %s\n' "$sha256" "$archive_name" > "$dist_dir/SHA256SUMS"
echo "packaged $archive_path ($sha256)"

xcode_version=$(xcodebuild -version 2>/dev/null | tr '\n' ' ' | sed 's/ *$//' || echo unknown)
metal_version=$(xcrun metal -v 2>&1 | head -n 1 || echo unknown)
manifest_path="$dist_dir/oiu-${version}-darwin-arm64.manifest.json"
printf '%s\n' "$version_json" | jq \
    --arg archive "$archive_name" \
    --arg archive_sha256 "$sha256" \
    --arg metallib_sha256 "$metallib_sha256" \
    --arg xcode_version "$xcode_version" \
    --arg metal_toolchain_version "$metal_version" \
    '{
        version: .version,
        revision: .revision,
        archive: $archive,
        archive_sha256: $archive_sha256,
        metallib_sha256: $metallib_sha256,
        mlx_swift_lm_commit: .mlx_swift_lm_commit,
        mlx_swift_lm_patches: .mlx_swift_lm_patches,
        mlx_swift_commit: .mlx_swift_commit,
        mlx_commit: .mlx_commit,
        mlx_patches: .mlx_patches,
        xcode_version: $xcode_version,
        metal_toolchain_version: $metal_toolchain_version,
        disk_cache_format: .disk_cache_format
    }' > "$manifest_path"
echo "wrote $manifest_path"

if [ -n "$base_url" ]; then
    homepage="${base_url%%/releases/download/*}"
    cat > "$dist_dir/oiu.rb" <<EOF
class Oiu < Formula
  desc "Local MLX model server for Apple silicon Macs"
  homepage "$homepage"
  url "$base_url/$archive_name"
  sha256 "$sha256"
  license "AGPL-3.0-or-later"

  depends_on arch: :arm64
  depends_on macos: :tahoe

  def install
    libexec.install "oiu", "oiud", *Dir["*.bundle"]
    bin.write_exec_script libexec/"oiu"
    bash_completion.install "completions/oiu.bash" => "oiu"
    zsh_completion.install "completions/_oiu"
    man1.install "man/oiu.1"
    doc.install "README.md", "docs"
    prefix.install "LICENSE", "THIRD_PARTY_NOTICES"
  end

  def caveats
    <<~EOS
      If you installed the on-demand LaunchAgent with \`oiu install\`, run
      \`oiu install\` again after upgrading so launchd runs the new binary.
    EOS
  end

  test do
    assert_match "$version", shell_output("#{bin}/oiu --version")
    assert_match "$version", shell_output("#{libexec}/oiud --version")
    assert_path_exists libexec/"mlx-swift_Cmlx.bundle"
    shell_output("#{bin}/oiu --help")
  end
end
EOF
    echo "wrote $dist_dir/oiu.rb"
fi
