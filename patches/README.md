# Patches

oiu keeps its changes to its dependencies as patch files. `make` applies them to the submodules in `vendor/` before every build. Each patch has a markdown file with the same name that explains what it changes, why, how it was checked, and what it gained. To find one, read `series` in the folder of its source tree, or run `grep -rl TERM patches --include='*.md'`.

## Licence

The patches and their markdown files do not use the AGPL of the rest of oiu. This folder holds both licences, and every patch's markdown file ends with a Licence section that links to the licence for that patch and its note:

- [MIT License](LICENSE-MIT): used by every patch that is not based on oMLX. MLX and mlx-swift-lm use the MIT License, so their maintainers can merge these patches without a licence change.
- [Apache License, Version 2.0](LICENSE-APACHE): used by patches that adapt code from oMLX, which uses the Apache License, Version 2.0. Each such patch's markdown file holds the oMLX attribution, and the modified Swift files carry the same copyright and modification notice.

## Layout

There is one folder per patched source tree:

| Folder | Source tree | Purpose |
|---|---|---|
| `mlx-swift-lm/` | `vendor/mlx-swift-lm` (`ml-explore/mlx-swift-lm` `main` `e186200`) | Features, fixes and speed for the models that oiu serves. |
| `mlx-swift/` | `vendor/mlx-swift` (`main` `7dae910`) | The generated kernel text that belongs to a kernel change in `mlx/`. |
| `mlx/` | `vendor/mlx-swift/Source/Cmlx/mlx` (`cfc675e9`) | MLX C++ fixes for file-backed tables and out-of-memory safety, upstream's INT8 products, and faster large products. |

`mlx-swift-lm/` has one folder per model family (`qwen4/`, `qwen35/` for Qwen3.5 and Qwen3.8, `muse-glimmer/`, `mistral/`), and `common/` for code that is not tied to one family. A patch has a name and no number, so two branches can each add a patch without a rename.

The file `series` in each source tree folder lists its patches in the order in which they apply. Each line holds the set and the file, such as `speed qwen4/ple-lookahead.patch`. There are two sets:

- `required`: features and bug fixes that oiu needs to compile, fit in memory and answer correctly. They come first.
- `speed`: optional patches that make a model faster. `make PATCH_SET=required test` leaves them out, and shows that oiu works without them.

A patch may depend on every patch above it in `series`. To keep that rare, a patch puts new code and new tests in files of their own, and changes an upstream file only where it calls them. A test for an upstream test class goes into an extension of that class in a new file. `scripts/patch-dependencies.sh vendor/mlx-swift-lm patches/mlx-swift-lm` leaves out each patch in turn, and prints which later patches then no longer apply.

`scripts/apply-vendor-patches.sh` stops when a patch file is missing from `series`, when a listed file does not exist, or when a patch has no markdown file. When the series changes, `make` resets the tree and applies every patch again. [Development](../docs/technical/development.md#dependencies) explains how to add, update and rebase patches.

The file `mlx-swift-lm/model-files` lists the source files that only some model families use. `scripts/model-code-keys.sh` turns it into one checksum per family, which is part of the [disk cache fingerprint](../docs/technical/architecture.md#disk-cache). So a patch for Qwen3.5 does not empty the saved conversations of Qwen4. A file that is not listed counts for every family, so forgetting one is safe. `make test-scripts` fails when a file uses the code of a file that is listed for fewer families.
