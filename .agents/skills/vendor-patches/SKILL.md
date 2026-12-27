---
name: vendor-patches
description: How to update, test, and regenerate patches in patches/mlx-swift-lm/ and patches/mlx/ without corrupting local submodules.
---

# Updating vendor patches

1. Never edit files directly in `vendor/mlx-swift-lm` or `vendor/mlx-swift/Source/Cmlx/mlx` without a plan to regenerate the exact patch file, because `scripts/apply-vendor-patches.sh` refuses to overwrite unexpected local changes.
2. `patches/mlx-swift-lm/` is split into `required/` (patches oiu needs to compile and run) and `speed/` (optional speed patches and fused prompt kernels, with every Qwen4 prompt kernel in its own file behind `Qwen4PromptKernels`). `scripts/apply-vendor-patches.sh` applies `required/` in order and then `speed/` in order.
   `patches/mlx/` applies to `vendor/mlx-swift/Source/Cmlx/mlx`, and `patches/mlx-swift/` to `vendor/mlx-swift`. mlx-swift compiles a generated copy of MLX's kernel text, so a kernel change in `patches/mlx/` needs a partner in `patches/mlx-swift/`.
3. Create a temporary detached worktree from the submodule's `HEAD` (or target upstream commit):
   ```sh
   tmp=$(mktemp -d /tmp/vendor-patch.XXXXXX)
   git -C vendor/mlx-swift-lm worktree add --detach "$tmp" HEAD
   ```
4. Apply patches in order (`required/` first, then `speed/`) up to the patch you want to change, committing each patch as one commit.
5. Make your edit, stage any newly created files with `git add -N`, and regenerate the patch with `git diff > "$REPO/patches/mlx-swift-lm/<required|speed>/NNNN-name.patch"`.
6. Apply all subsequent patches in the temporary worktree to verify that the full series applies cleanly.
7. Remove the temporary worktree with `git -C vendor/mlx-swift-lm worktree remove --force "$tmp"`.
8. Update the paired `.md` note next to the patch and `patches/README.md` if behaviour changed.
9. Run `make PATCH_SET=required test` (when changing `required/` or `oiu`'s speed-patch gates), then `make vendor`, `make verify-vendor`, `make test-vendor`, `make test`, `make build`, and `make smoke`. Watch Xcode build output for SwiftPM's `Conflicting identity for mlx-swift` warning whenever updating Xcode or vendor submodules.
