// swift-tools-version: 6.2

import PackageDescription

/// A small command-line program that writes what mlx-swift-lm renders and predicts, so the
/// scripts next to it can compare that with a Python reference. It is a package of its own,
/// so the daemon does not depend on it.
let package = Package(
    name: "oiu-compare",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(path: "../../vendor/mlx-swift-lm"),
        .package(path: "../../vendor/mlx-swift"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
        .package(url: "https://github.com/huggingface/swift-jinja.git", from: "3.4.0"),
        .package(url: "https://github.com/apple/swift-collections.git", from: "1.1.0"),
    ],
    targets: [
        .executableTarget(
            name: "oiu-compare",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Jinja", package: "swift-jinja"),
                .product(name: "OrderedCollections", package: "swift-collections"),
            ]
        )
    ],
    swiftLanguageModes: [.v5]
)
