// swift-tools-version: 6.2

import PackageDescription

/// oiu: a local model server for uio, built on mlx-swift-lm.
let package = Package(
    name: "oiu",
    platforms: [.macOS(.v26)],
    products: [
        .executable(name: "oiu", targets: ["oiu"]),
        .executable(name: "oiud", targets: ["oiud"]),
    ],
    dependencies: [
        // A submodule at a pinned commit, so a library change never arrives unnoticed, plus the patches in
        // patches/mlx-swift-lm, which `make` applies. docs/technical/mlx-swift-lm.md says what to check before
        // moving it.
        .package(path: "vendor/mlx-swift-lm"),
        // Pinned like mlx-swift-lm, with the patches in patches/mlx-swift, and those in patches/mlx for the MLX submodule inside it.
        // mlx-swift-lm asks for mlx-swift by URL, and this local copy takes its place.
        .package(path: "vendor/mlx-swift"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
        .package(url: "https://github.com/huggingface/swift-jinja.git", from: "3.4.0"),
        .package(url: "https://github.com/apple/swift-collections.git", from: "1.1.0"),
        .package(url: "https://github.com/apple/swift-nio.git", from: "2.80.0"),
        .package(url: "https://github.com/apple/swift-nio-ssl.git", from: "2.29.0"),
        .package(url: "https://github.com/apple/swift-certificates.git", from: "1.10.0"),
        .package(url: "https://github.com/dduan/TOMLDecoder.git", from: "0.4.5"),
    ],
    targets: [
        // A C wrapper around launch_activate_socket, which Swift cannot import directly.
        .target(name: "CLaunch"),
        // A C++ wrapper around MLX's run-time settings, which mlx-c and mlx-swift do not offer.
        .target(name: "CMLXConfiguration"),
        // Pure Foundation protocol parsers and response formatters (zero external SwiftPM dependencies).
        .target(
            name: "OIUProtocol",
            dependencies: []
        ),
        // Settings, configuration, offline model catalog, daemon state, and logging.
        .target(
            name: "OIUConfig",
            dependencies: [
                "CLaunch",
                "OIUProtocol",
                .product(name: "TOMLDecoder", package: "TOMLDecoder"),
            ]
        ),
        // Chat template rendering, segmented tokenization, tiktoken derivation, and pure-Swift image geometry.
        .target(
            name: "OIUPrompt",
            dependencies: [
                "OIUProtocol",
                "OIUConfig",
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Jinja", package: "swift-jinja"),
                .product(name: "OrderedCollections", package: "swift-collections"),
            ]
        ),
        // Single MLX owner: engine actor, memory governor, turn cache, disk cache, calibration, and model host.
        // Only this target imports MLX, MLXLLM, MLXVLM, or MLXLMCommon.
        .target(
            name: "OIUEngine",
            dependencies: [
                "CMLXConfiguration",
                "OIUProtocol",
                "OIUConfig",
                "OIUPrompt",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXEmbedders", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "NIOConcurrencyHelpers", package: "swift-nio"),
            ]
        ),
        // Lightweight NIO/TLS probes and TLS context builder shared by CLI and server (zero MLX linkage).
        .target(
            name: "OIUNetwork",
            dependencies: [
                "OIUConfig",
                .product(name: "NIOConcurrencyHelpers", package: "swift-nio"),
                .product(name: "NIOCore", package: "swift-nio"),
                .product(name: "NIOPosix", package: "swift-nio"),
                .product(name: "NIOHTTP1", package: "swift-nio"),
                .product(name: "NIOSSL", package: "swift-nio-ssl"),
            ]
        ),
        // SwiftNIO HTTP/HTTPS server, request coordinator, scheduler, idle monitor, and launchd activation.
        .target(
            name: "OIUServer",
            dependencies: [
                "CLaunch",
                "OIUProtocol",
                "OIUConfig",
                "OIUPrompt",
                "OIUNetwork",
                "OIUEngine",
                .product(name: "NIOConcurrencyHelpers", package: "swift-nio"),
                .product(name: "NIOCore", package: "swift-nio"),
                .product(name: "NIOPosix", package: "swift-nio"),
                .product(name: "NIOHTTP1", package: "swift-nio"),
                .product(name: "NIOSSL", package: "swift-nio-ssl"),
            ]
        ),
        // CLI subcommands, LaunchAgent lifecycle, and TLS certificate / network management (zero MLX linkage).
        .target(
            name: "OIUCommands",
            dependencies: [
                "CLaunch",
                "OIUProtocol",
                "OIUConfig",
                "OIUPrompt",
                "OIUNetwork",
                .product(name: "X509", package: "swift-certificates"),
            ]
        ),
        // Lightweight CLI executable with zero MLX or Metal linkage; execs sibling `oiud` for serve/calibrate.
        .executableTarget(
            name: "oiu",
            dependencies: [
                "OIUProtocol",
                "OIUConfig",
                "OIUPrompt",
                "OIUCommands",
            ]
        ),
        // MLX-linked daemon executable handling `serve` and `calibrate`.
        .executableTarget(
            name: "oiud",
            dependencies: [
                "OIUProtocol",
                "OIUConfig",
                "OIUPrompt",
                "OIUEngine",
                "OIUServer",
                "OIUCommands",
            ]
        ),
        .testTarget(
            name: "OIUProtocolTests",
            dependencies: ["OIUProtocol"]
        ),
        .testTarget(
            name: "OIUConfigTests",
            dependencies: ["OIUProtocol", "OIUConfig"]
        ),
        .testTarget(
            name: "OIUPromptTests",
            dependencies: [
                "OIUProtocol",
                "OIUConfig",
                "OIUPrompt",
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .testTarget(
            name: "OIUEngineTests",
            dependencies: [
                "CMLXConfiguration",
                "OIUProtocol",
                "OIUConfig",
                "OIUPrompt",
                "OIUEngine",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXEmbedders", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "NIOConcurrencyHelpers", package: "swift-nio"),
            ]
        ),
        .testTarget(
            name: "OIUServerTests",
            dependencies: [
                "OIUProtocol",
                "OIUConfig",
                "OIUPrompt",
                "OIUNetwork",
                "OIUEngine",
                "OIUServer",
                "OIUCommands",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "NIOConcurrencyHelpers", package: "swift-nio"),
                .product(name: "NIOCore", package: "swift-nio"),
                .product(name: "NIOEmbedded", package: "swift-nio"),
                .product(name: "NIOHTTP1", package: "swift-nio"),
                .product(name: "NIOPosix", package: "swift-nio"),
            ]
        ),
        .testTarget(
            name: "OIUCommandsTests",
            dependencies: [
                "OIUProtocol",
                "OIUConfig",
                "OIUPrompt",
                "OIUNetwork",
                "OIUEngine",
                "OIUServer",
                "OIUCommands",
                .product(name: "NIOConcurrencyHelpers", package: "swift-nio"),
                .product(name: "NIOCore", package: "swift-nio"),
                .product(name: "NIOHTTP1", package: "swift-nio"),
                .product(name: "NIOPosix", package: "swift-nio"),
            ]
        ),
    ],
    swiftLanguageModes: [.v6]
)
