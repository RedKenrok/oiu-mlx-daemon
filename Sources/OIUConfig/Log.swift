import CLaunch
import Foundation
import os

/// Build version, git revision, vendor commits, and patch series checksums embedded at compile time via `CLaunch`.
public enum BuildInfo {
    /// Semantic version string compiled into the binary.
    public static var version: String { String(cString: oiu_build_version()) }
    /// Git commit revision compiled into the binary.
    public static var revision: String { String(cString: oiu_build_revision()) }
    /// Pinned `vendor/mlx-swift-lm` commit compiled into the binary.
    public static var mlxSwiftLMCommit: String { String(cString: oiu_build_lm_commit()) }
    /// SHA-1 checksum of the patch series applied to `vendor/mlx-swift-lm`.
    public static var mlxSwiftLMPatches: String { String(cString: oiu_build_lm_patches()) }
    /// Pinned `vendor/mlx-swift` commit compiled into the binary.
    public static var mlxSwiftCommit: String { String(cString: oiu_build_mlx_swift_commit()) }
    /// Pinned nested MLX commit compiled into the binary.
    public static var mlxCommit: String { String(cString: oiu_build_mlx_commit()) }
    /// SHA-1 checksum of the patch series applied to nested MLX.
    public static var mlxPatches: String { String(cString: oiu_build_mlx_patches()) }

    /// Checksums of the vendor code that each model family can use, by `ModelFamily.identifier`, and `all` for the whole code. `scripts/model-code-keys.sh` makes them. Empty in a build without metadata.
    static let modelCode = parseModelCode(String(cString: oiu_build_model_code()))

    /// Splits `all.CHECKSUM.qwen4.CHECKSUM` into the checksum per name.
    static func parseModelCode(_ text: String) -> [String: String] {
        let parts = text.split(separator: ".").map(String.init)
        guard parts.count.isMultiple(of: 2) else { return [:] }
        return Dictionary(
            stride(from: 0, to: parts.count, by: 2).map { (parts[$0], parts[$0 + 1]) },
            uniquingKeysWith: { first, _ in first })
    }

    /// Short 12-character prefix of a commit or checksum for compact log lines.
    public static func short(_ value: String) -> String {
        value.count > 12 ? String(value.prefix(12)) : value
    }

    /// One-line startup banner naming the app version, revision, vendor commits, and patch checksums.
    public static var startupBanner: String {
        "oiu \(version) (\(revision)) lm=\(short(mlxSwiftLMCommit)):\(short(mlxSwiftLMPatches)) mlx=\(short(mlxCommit)):\(short(mlxPatches))"
    }
}

/// Categories used when writing operational entries to the macOS unified log (`local.oiu`).
public enum LogCategory: String, Sendable {
    case server
    case engine
    case cache
    case config
}

/// Task-local request identifier and optional test observer propagated across async request tasks.
public enum LogContext {
    /// Short random identifier for the active HTTP request, emitted as `req=ID` on every log line.
    @TaskLocal public static var requestID: String? = nil
    /// Optional observer invoked for every formatted log message in tests.
    @TaskLocal public static var observer: (@Sendable (String) -> Void)? = nil
}

/// Controls whether operational logs are also mirrored to standard error (for foreground `oiu serve`).
public enum LogConfiguration {
    /// Unified log subsystem matching the LaunchAgent label.
    public static let subsystem = "local.oiu"
    private static let mirrorStderr = OSAllocatedUnfairLock(initialState: true)

    /// Enables or disables mirroring log lines to standard error alongside `os_log`.
    public static func setMirrorToStandardError(_ enabled: Bool) {
        mirrorStderr.withLock { $0 = enabled }
    }

    /// Whether log lines currently mirror to standard error.
    public static var mirrorsToStandardError: Bool {
        mirrorStderr.withLock { $0 }
    }
}

/// Shared unified log writers keyed by category under subsystem `local.oiu`.
private enum UnifiedLoggers {
    static let server = Logger(subsystem: LogConfiguration.subsystem, category: LogCategory.server.rawValue)
    static let engine = Logger(subsystem: LogConfiguration.subsystem, category: LogCategory.engine.rawValue)
    static let cache = Logger(subsystem: LogConfiguration.subsystem, category: LogCategory.cache.rawValue)
    static let config = Logger(subsystem: LogConfiguration.subsystem, category: LogCategory.config.rawValue)

    /// Returns the `Logger` matching `category`.
    static func logger(for category: LogCategory) -> Logger {
        switch category {
        case .server: return server
        case .engine: return engine
        case .cache: return cache
        case .config: return config
        }
    }
}

/// Writes one operational log line to the macOS unified log (`local.oiu`) and, when running in
/// the foreground, also to standard error. Automatically prefixes `req=ID` when inside a request.
/// Never pass prompt or answer text to this function.
public func log(_ message: String, category: LogCategory = .server) {
    let formatted: String
    if let requestID = LogContext.requestID {
        formatted = "req=\(requestID) \(message)"
    } else {
        formatted = message
    }
    UnifiedLoggers.logger(for: category).info("\(formatted, privacy: .public)")
    if LogConfiguration.mirrorsToStandardError {
        let timestamp = Date().ISO8601Format()
        FileHandle.standardError.write(Data("\(timestamp) \(formatted)\n".utf8))
    }
    LogContext.observer?(formatted)
}

extension Duration {
    /// Duration converted to seconds as a `Double`.
    public var secondsDouble: Double {
        Double(components.seconds) + Double(components.attoseconds) * 1e-18
    }
}
