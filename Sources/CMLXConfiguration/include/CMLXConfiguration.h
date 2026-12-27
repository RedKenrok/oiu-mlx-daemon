#ifndef CMLX_CONFIGURATION_H
#define CMLX_CONFIGURATION_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Turns MLX's 8-bit integer path for dense quantized products on or off for the whole process
/// (`MLX_ENABLE_INT8_QMM`). mlx-c has no function for MLX's run-time settings.
void oiu_set_mlx_int8_products(bool enabled);

#ifdef __cplusplus
}
#endif

#endif
