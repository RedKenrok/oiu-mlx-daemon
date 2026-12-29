# swift build does not compile MLX's Metal shaders, and the program then fails at run time
# because default.metallib is missing. xcodebuild compiles them, so every target uses it.
PATCH_SET ?= all
ifeq ($(PATCH_SET),required)
PATCH_SELECTION := --required
DERIVED_DATA := .build/xcode-required
EXTRA_SWIFT_FLAGS := -DOIU_REQUIRED_PATCHES_ONLY
else
PATCH_SELECTION :=
DERIVED_DATA := .build/xcode
EXTRA_SWIFT_FLAGS :=
endif

# The tests have a build folder of their own. In one folder, a Release build and the tests make each
# other compile most Swift code again each time they take turns.
TEST_DERIVED_DATA := $(DERIVED_DATA)-tests

XCODEBUILD := xcodebuild -destination platform=macOS -skipPackagePluginValidation -skipMacroValidation
SWIFT_SOURCES := Package.swift Sources Tests
VERSION ?= 0.1.0-dev
REVISION ?= $(shell git describe --always --dirty 2>/dev/null || echo unknown)
OIU_BINARY ?= $(DERIVED_DATA)/Build/Products/Release/oiu

.PHONY: build test test-engine test-vendor test-scripts fuzz smoke package docs check-docs lint format vendor verify-vendor metal-toolchain check hooks publish publish-tap

# mlx-swift-lm and mlx-swift are submodules at pinned commits, with the changes the daemon needs
# kept as patch files. Each pair below names a source tree and its patch folder, whose `series` file
# gives the order. MLX itself is a submodule of mlx-swift, so its patches apply in that nested tree. mlx-swift keeps generated copies
# of MLX's kernels, so a kernel change needs a patch in both. scripts/apply-vendor-patches.sh
# records the submodule commit, the patch checksum and the checksums of the patched files, refuses
# to overwrite unexpected local edits, and rehearses every series in temporary worktrees before
# any tree changes.
PATCHED := vendor/mlx-swift-lm patches/mlx-swift-lm vendor/mlx-swift patches/mlx-swift vendor/mlx-swift/Source/Cmlx/mlx patches/mlx

# The list of source files per model family, and the trees whose code decides what a saved prompt cache holds.
MODEL_CODE := patches/mlx-swift-lm/model-files vendor/mlx-swift-lm vendor/mlx-swift vendor/mlx-swift/Source/Cmlx/mlx

# Expands inside recipes (after `vendor` writes `.oiu-patches`) to embed the pinned vendor commits
# and patch series checksums into CLaunch's build metadata. Only the target CLaunch may get these
# definitions: the revision changes with every commit, and each change compiles every C and C++ file
# again that sees it.
BUILD_METADATA_DEFS = \
	OIU_VERSION=$(VERSION) \
	OIU_REVISION=$(REVISION) \
	OIU_LM_COMMIT=$$(sed -n 's/^commit=//p' vendor/mlx-swift-lm/.oiu-patches 2>/dev/null || echo unknown) \
	OIU_LM_PATCHES=$$(sed -n 's/^patches=//p' vendor/mlx-swift-lm/.oiu-patches 2>/dev/null || echo unknown) \
	OIU_MLX_SWIFT_COMMIT=$$(git -C vendor/mlx-swift rev-parse HEAD 2>/dev/null || echo unknown) \
	OIU_MLX_COMMIT=$$(sed -n 's/^commit=//p' vendor/mlx-swift/Source/Cmlx/mlx/.oiu-patches 2>/dev/null || echo unknown) \
	OIU_MLX_PATCHES=$$(sed -n 's/^patches=//p' vendor/mlx-swift/Source/Cmlx/mlx/.oiu-patches 2>/dev/null || echo unknown) \
	OIU_MODEL_CODE=$$(sh scripts/model-code-keys.sh $(MODEL_CODE) || echo unknown)

vendor:
	@if [ -e .git ] && [ ! -e vendor/mlx-swift-lm/Package.swift ]; then git submodule update --init vendor/mlx-swift-lm; fi
	@if [ -e .git ] && [ ! -e vendor/mlx-swift/Source/Cmlx/mlx/mlx ]; then git submodule update --init --recursive vendor/mlx-swift; fi
	@sh scripts/apply-vendor-patches.sh $(PATCH_SELECTION) $(PATCHED)

# Changes nothing: checks that each submodule is at its pinned commit and holds exactly the patches.
verify-vendor:
	@sh scripts/apply-vendor-patches.sh --verify $(PATCH_SELECTION) $(PATCHED)

# Since Xcode 26 the Metal compiler is a separate download. Without it xcodebuild fails thousands
# of log lines after the start, so check first and name the fix.
metal-toolchain:
	@xcrun metal -v >/dev/null 2>&1 || { echo "The Metal toolchain is missing. Install it with: xcodebuild -downloadComponent MetalToolchain" >&2; exit 1; }

# The program ends up in .build/xcode/Build/Products/Release, next to the shaders it loads. MLX's
# C++ code runs extra checks on every operation unless NDEBUG is set, and SwiftPM does not set it
# for a Release build. These checks took about 5% of a Qwen4 decode step. The generated package
# scheme also turns code coverage on, which adds a counter to most branches, so it is turned off here.
build: vendor metal-toolchain
	$(XCODEBUILD) -derivedDataPath $(DERIVED_DATA) -scheme oiu-Package -configuration Release build \
		CLANG_COVERAGE_MAPPING=NO CLANG_ENABLE_CODE_COVERAGE=NO ENABLE_CODE_COVERAGE=NO \
		"GCC_PREPROCESSOR_DEFINITIONS=\$$(inherited) NDEBUG=1 \$$(OIU_BUILD_METADATA_\$$(TARGET_NAME))" \
		"OIU_BUILD_METADATA_CLaunch=$(BUILD_METADATA_DEFS)" \
		"OTHER_SWIFT_FLAGS=\$$(inherited) $(EXTRA_SWIFT_FLAGS)"

smoke:
	sh scripts/smoke.sh "$(OIU_BINARY)"

package:
	VERSION="$(VERSION)" REVISION="$(REVISION)" BASE_URL="$(BASE_URL)" OIU_BINARY="$(OIU_BINARY)" sh scripts/package-release.sh

# MLX's C++ code is optimised, but keeps the checks of a Debug build: without the optimisation, those
# checks take most of the time of the model-backed tests. No test reads the build metadata, so it is
# left out.
test: vendor metal-toolchain test-scripts
	$(XCODEBUILD) -derivedDataPath $(TEST_DERIVED_DATA) -scheme oiu-Package test GCC_OPTIMIZATION_LEVEL=2 \
		$(if $(EXTRA_SWIFT_FLAGS),"OTHER_SWIFT_FLAGS=\$$(inherited) $(EXTRA_SWIFT_FLAGS)")

# Generates tiny random Qwen3.5, Qwen4, and Gemma3 checkpoints and runs the model-backed
# correctness suites against all three without needing any downloaded model.
test-engine: vendor metal-toolchain
	sh scripts/test-engine.sh

# Runs parser fuzzing against Foundation-only OIUProtocol (set FUZZ_SECONDS to override duration).
fuzz:
	sh scripts/fuzz.sh

# Checks the shell scripts that guard local work and saved caches, on throwaway git fixtures, that the list of source files per model family is right, and that mlx-swift's copy of the kernels equals MLX's.
test-scripts: vendor
	sh scripts/test-apply-vendor-patches.sh
	sh scripts/test-model-code-keys.sh
	sh scripts/check-generated-kernels.sh vendor/mlx-swift
	# The list names files that only the speed patches add, so a tree without them cannot be checked.
	$(if $(filter required,$(PATCH_SET)),,sh scripts/model-code-keys.sh --check $(MODEL_CODE))

# Runs the tests of the patched mlx-swift-lm submodule that guard oiu's patches, and fails when a
# selected test did not run. The tests link the patched vendor/mlx-swift, the MLX that oiu ships.
# Run `sh scripts/test-vendor.sh` by hand to check mlx-swift-lm against upstream MLX.
test-vendor: vendor metal-toolchain
	sh scripts/test-vendor.sh --patched-mlx

# Regenerates shell completions, the oiu(1) man page, and the settings reference table from SettingDescriptor.
docs: build
	"$(OIU_BINARY)" _generate-docs .

lint:
	xcrun swift-format lint --strict --recursive $(SWIFT_SOURCES)

format:
	xcrun swift-format format --in-place --recursive $(SWIFT_SOURCES)

check-docs:
	sh scripts/check-docs-links.sh

# Runs every check. `make publish` runs it before a release.
check: lint check-docs verify-vendor test test-engine test-vendor build smoke
	FUZZ_SECONDS=3 sh scripts/fuzz.sh

# Turns on the Git hook that checks each commit.
hooks:
	git config core.hooksPath .githooks

# Checks, builds and publishes a release from this Mac, such as `make publish VERSION=1.2.3`.
publish:
	@sh scripts/publish.sh '$(VERSION)'

# Repeats only the tap update of a published release.
publish-tap:
	@sh scripts/publish-tap.sh '$(VERSION)'
