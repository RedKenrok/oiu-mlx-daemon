import CLaunch
import Foundation
import OIUConfig

/// The listening sockets that launchd created for the LaunchAgent.
///
/// launchd creates the sockets when the job is loaded and starts the daemon on
/// the first connection. The daemon takes the sockets over instead of creating
/// its own, so connections that arrive while it starts or exits wait in the
/// socket's queue, which launchd keeps open.
public struct LaunchdSockets: Sendable {
    /// The name of the Unix socket in the LaunchAgent's Sockets dictionary.
    public static let unixName = "unix"
    /// The name of the TCP socket of the HTTPS listener.
    public static let httpsName = "https"
    /// The name of the TCP socket of the plain HTTP listener.
    public static let httpName = "http"

    public var unix: [Int32]
    public var https: [Int32]
    public var http: [Int32]

    /// Creates a container for activated launchd socket descriptors.
    public init(unix: [Int32], https: [Int32], http: [Int32] = []) {
        self.unix = unix
        self.https = https
        self.http = http
    }

    /// Takes the sockets over from launchd, or returns nil when launchd did not
    /// start this process, for example when it was started by hand.
    public static func activate() throws -> LaunchdSockets? {
        guard let unix = try descriptors(named: unixName) else { return nil }
        return LaunchdSockets(
            unix: unix,
            https: try descriptors(named: httpsName) ?? [],
            http: try descriptors(named: httpName) ?? []
        )
    }

    static func descriptors(named name: String) throws -> [Int32]? {
        var descriptors: UnsafeMutablePointer<Int32>?
        var count = 0
        let result = oiu_activate_socket(name, &descriptors, &count)
        defer { free(descriptors) }
        switch result {
        case 0:
            guard let descriptors else { return [] }
            return Array(UnsafeBufferPointer(start: descriptors, count: count))
        case ESRCH, ENOENT:
            return nil
        default:
            throw ConfigurationError(
                message: "launchd did not hand over the socket \(name): \(String(cString: strerror(result)))")
        }
    }
}
