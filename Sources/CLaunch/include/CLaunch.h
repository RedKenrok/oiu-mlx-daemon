#ifndef CLAUNCH_H
#define CLAUNCH_H

#include <stddef.h>

/// Returns the file descriptors of the socket that the LaunchAgent declares under `name`.
///
/// launch.h is not part of Swift's Darwin module, and its own declaration of
/// launch_activate_socket marks the result pointer as never null, which Swift
/// cannot express for an output parameter. This wrapper gives Swift a nullable
/// pointer instead. The result is 0 on success, ESRCH when launchd did not start
/// the process, and ENOENT when the job declares no socket with this name. The
/// caller frees `descriptors` with free().
int oiu_activate_socket(const char *_Nonnull name, int *_Nullable *_Nonnull descriptors, size_t *_Nonnull count);

/// Returns the build version string embedded at compile time.
const char *_Nonnull oiu_build_version(void);

/// Returns the git revision string embedded at compile time.
const char *_Nonnull oiu_build_revision(void);

/// Returns the pinned vendor/mlx-swift-lm commit embedded at compile time.
const char *_Nonnull oiu_build_lm_commit(void);

/// Returns the checksum of the patches applied to vendor/mlx-swift-lm embedded at compile time.
const char *_Nonnull oiu_build_lm_patches(void);

/// Returns the pinned vendor/mlx-swift commit embedded at compile time.
const char *_Nonnull oiu_build_mlx_swift_commit(void);

/// Returns the pinned nested MLX commit embedded at compile time.
const char *_Nonnull oiu_build_mlx_commit(void);

/// Returns the checksum of the patches applied to nested MLX embedded at compile time.
const char *_Nonnull oiu_build_mlx_patches(void);

/// Returns the checksums of the vendor code per model family, from scripts/model-code-keys.sh, embedded at compile time.
const char *_Nonnull oiu_build_model_code(void);

#endif
