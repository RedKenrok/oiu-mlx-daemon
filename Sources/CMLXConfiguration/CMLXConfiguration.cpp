#include "CMLXConfiguration.h"

// The declaration from mlx/config.h, because mlx-swift does not export MLX's C++ headers.
namespace mlx::core::config {
void update(const char *name, int value);
}

/// Sets the value that MLX reads before each quantized product.
void oiu_set_mlx_int8_products(bool enabled) {
    mlx::core::config::update("MLX_ENABLE_INT8_QMM", enabled ? 1 : 0);
}
