import Darwin
import Foundation

/// Atomic private (`0600`) and public (`0644`) file writers shared across configuration, state,
/// tokenizer caches, calibration records, and TLS key management.
public enum PrivateFile {
    /// Atomically writes secret or private data with mode 0600 from creation so it is never readable by other users.
    public static func write(_ data: Data, to path: String) throws {
        let destination = URL(fileURLWithPath: path)
        let directory = destination.deletingLastPathComponent()
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let temporaryPath = directory.appendingPathComponent(".tmp-\(UUID().uuidString)").path
        let descriptor = open(temporaryPath, O_WRONLY | O_CREAT | O_EXCL, S_IRUSR | S_IWUSR)
        guard descriptor >= 0 else {
            throw ConfigurationError(
                message: "cannot create private file at \(path): \(String(cString: strerror(errno)))")
        }
        var closed = false
        defer {
            if !closed { close(descriptor) }
            if FileManager.default.fileExists(atPath: temporaryPath) {
                try? FileManager.default.removeItem(atPath: temporaryPath)
            }
        }
        try data.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.baseAddress else { return }
            var offset = 0
            while offset < rawBuffer.count {
                let written = Darwin.write(descriptor, baseAddress.advanced(by: offset), rawBuffer.count - offset)
                guard written > 0 else {
                    throw ConfigurationError(
                        message: "cannot write private file at \(path): \(String(cString: strerror(errno)))")
                }
                offset += written
            }
        }
        guard fchmod(descriptor, S_IRUSR | S_IWUSR) == 0 else {
            throw ConfigurationError(
                message: "cannot set permissions on \(path): \(String(cString: strerror(errno)))")
        }
        close(descriptor)
        closed = true
        guard rename(temporaryPath, path) == 0 else {
            throw ConfigurationError(
                message: "cannot move private file into place at \(path): \(String(cString: strerror(errno)))")
        }
    }

    /// Atomically writes a non-secret file (such as a public certificate PEM) with mode 0644.
    public static func writePublic(_ data: Data, to path: String) throws {
        let destination = URL(fileURLWithPath: path)
        let directory = destination.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try data.write(to: destination, options: .atomic)
        chmod(path, 0o644)
    }
}

/// Safe operations on Unix domain socket paths so oiu never deletes regular files or live sockets
/// belonging to another daemon.
public enum SocketFile {
    /// Device and inode identity of a socket file on disk.
    public struct Identity: Equatable, Sendable {
        public let device: dev_t
        public let inode: ino_t

        /// Creates a socket identity from `stat` fields.
        public init(device: dev_t, inode: ino_t) {
            self.device = device
            self.inode = inode
        }
    }

    /// Probes whether a process is currently listening on the Unix domain socket at `path`.
    public static func socketAnswers(_ path: String) -> Bool {
        let descriptor = socket(AF_UNIX, SOCK_STREAM, 0)
        guard descriptor >= 0 else { return false }
        defer { close(descriptor) }
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let capacity = MemoryLayout.size(ofValue: address.sun_path)
        guard path.utf8.count < capacity else { return false }
        withUnsafeMutableBytes(of: &address.sun_path) { buffer in
            buffer.copyBytes(from: path.utf8)
        }
        return withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(descriptor, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) == 0
            }
        }
    }

    /// Returns the device and inode of `path` when it exists and is a Unix domain socket.
    public static func identity(of path: String) -> Identity? {
        var status = stat()
        guard lstat(path, &status) == 0, (status.st_mode & S_IFMT) == S_IFSOCK else {
            return nil
        }
        return Identity(device: status.st_dev, inode: status.st_ino)
    }

    /// Removes `path` only when it is an existing Unix socket that does not answer connections.
    /// Throws if `path` is a non-socket file or a live socket that answers.
    public static func removeStaleSocket(at path: String) throws {
        var status = stat()
        if lstat(path, &status) != 0 {
            if errno == ENOENT { return }
            throw ConfigurationError(message: "cannot inspect socket path \(path)")
        }
        guard (status.st_mode & S_IFMT) == S_IFSOCK else {
            throw ConfigurationError(message: "\(path) exists and is not a socket")
        }
        guard !socketAnswers(path) else {
            throw ConfigurationError(
                message:
                    "something already listens on \(path), such as the LaunchAgent. Choose another --socket, or run oiu uninstall first"
            )
        }
        unlink(path)
    }

    /// Removes `path` only when it is still the exact socket identified by `expected`.
    @discardableResult
    public static func removeOwnedSocket(at path: String, expected: Identity) -> Bool {
        guard identity(of: path) == expected else { return false }
        return unlink(path) == 0
    }
}
