#include "CLaunch.h"

#include <launch.h>

#define OIU_STRINGIFY_INNER(x) #x
#define OIU_STRINGIFY(x) OIU_STRINGIFY_INNER(x)

#ifndef OIU_VERSION
#define OIU_VERSION 0.1.0-dev
#endif

#ifndef OIU_REVISION
#define OIU_REVISION unknown
#endif

#ifndef OIU_LM_COMMIT
#define OIU_LM_COMMIT unknown
#endif

#ifndef OIU_LM_PATCHES
#define OIU_LM_PATCHES unknown
#endif

#ifndef OIU_MLX_SWIFT_COMMIT
#define OIU_MLX_SWIFT_COMMIT unknown
#endif

#ifndef OIU_MLX_COMMIT
#define OIU_MLX_COMMIT unknown
#endif

#ifndef OIU_MLX_PATCHES
#define OIU_MLX_PATCHES unknown
#endif

#ifndef OIU_MODEL_CODE
#define OIU_MODEL_CODE unknown
#endif

int oiu_activate_socket(const char *name, int **descriptors, size_t *count) {
    return launch_activate_socket(name, descriptors, count);
}

const char *oiu_build_version(void) {
    return OIU_STRINGIFY(OIU_VERSION);
}

const char *oiu_build_revision(void) {
    return OIU_STRINGIFY(OIU_REVISION);
}

const char *oiu_build_lm_commit(void) {
    return OIU_STRINGIFY(OIU_LM_COMMIT);
}

const char *oiu_build_lm_patches(void) {
    return OIU_STRINGIFY(OIU_LM_PATCHES);
}

const char *oiu_build_mlx_swift_commit(void) {
    return OIU_STRINGIFY(OIU_MLX_SWIFT_COMMIT);
}

const char *oiu_build_mlx_commit(void) {
    return OIU_STRINGIFY(OIU_MLX_COMMIT);
}

const char *oiu_build_mlx_patches(void) {
    return OIU_STRINGIFY(OIU_MLX_PATCHES);
}

const char *oiu_build_model_code(void) {
    return OIU_STRINGIFY(OIU_MODEL_CODE);
}
