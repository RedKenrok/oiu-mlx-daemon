---
name: vendor-patches
description: "Use before you edit a file in vendor/ or patches/, when you add, reorder or remove a patch, when you update a submodule, and when `make vendor` or `make verify-vendor` refuses the tree."
---

# Updating vendor patches

1. Never edit files directly in `vendor/mlx-swift-lm` or `vendor/mlx-swift/Source/Cmlx/mlx` without a plan to regenerate the exact patch file, because `scripts/apply-vendor-patches.sh` refuses to overwrite unexpected local changes.
2. `patches/mlx-swift-lm/series` lists the patches in the order in which `scripts/apply-vendor-patches.sh` applies them. Each line holds the set, `required` (patches oiu needs to compile and run) or `speed` (optional speed patches and fused prompt kernels, with every Qwen4 prompt kernel in its own file behind `Qwen4PromptKernels`), and the file. The files are in a folder per model family, or in `common/`. All `required` patches come before the `speed` patches.
   `patches/mlx/` applies to `vendor/mlx-swift/Source/Cmlx/mlx`, and `patches/mlx-swift/` to `vendor/mlx-swift`. mlx-swift compiles a generated copy of MLX's kernel text, so a kernel change in `patches/mlx/` needs a partner in `patches/mlx-swift/`. `scripts/check-generated-kernels.sh vendor/mlx-swift` compares the two, and `make test` runs it.
3. Create a temporary detached worktree from the submodule's `HEAD` (or target upstream commit):
   ```sh
   tmp=$(mktemp -d /tmp/vendor-patch.XXXXXX)
   git -C vendor/mlx-swift-lm worktree add --detach "$tmp" HEAD
   ```
4. Apply the patches in the order of `series` up to the patch you want to change, committing each patch as one commit.
5. Make your edit, stage any newly created files with `git add -N`, and regenerate the patch with `git diff > "$REPO/patches/mlx-swift-lm/<family>/<name>.patch"`. Add a line for a new patch to `series`.
6. Apply all subsequent patches in the temporary worktree to verify that the full series applies cleanly.
7. Remove the temporary worktree with `git -C vendor/mlx-swift-lm worktree remove --force "$tmp"`.
8. Update the paired `.md` note next to the patch. It holds the relative gain of the patch, and the licence.
9. Run `make PATCH_SET=required test` (when changing a `required` patch or `oiu`'s speed-patch gates), then `make vendor`, `make verify-vendor`, `make test-vendor`, `make test`, `make build`, and `make smoke`. Watch Xcode build output for SwiftPM's `Conflicting identity for mlx-swift` warning whenever updating Xcode or vendor submodules.

## Lessons from mistakes

Add a line after a mistake that can happen again in other work. Write the rule first and then the reason, in one or two sentences, without dates, pull requests or the story. Improve an existing line before you add one. When a script or a test can catch the mistake, build that, and remove the line.

- Give a patch that changes a kernel a test that runs every kernel it touches, also the variants for other weight formats. MLX compiles kernels at run time, so a build does not show a mistake, and a user finds it as a crash.
