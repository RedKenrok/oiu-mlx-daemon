import Foundation
import NIOSSL
import OIUConfig

/// Builds validated `NIOSSLContext` instances for HTTPS listeners without importing MLX or `OIUServer`.
public enum TLSContextBuilder {
    /// Parses PEM certificate chain and private key, verifies certificate validity dates against `now`,
    /// and returns a server `NIOSSLContext`.
    public static func makeTLSContext(
        _ tls: Configuration.TLS, now: Date = Date(), logWarnings: Bool = true
    ) throws -> NIOSSLContext {
        let parsedCertificates = try NIOSSLCertificate.fromPEMFile(tls.certificate)
        guard let leaf = parsedCertificates.first else {
            throw ConfigurationError(message: "TLS certificate file at \(tls.certificate) contains no certificates")
        }
        let notValidBefore = Date(timeIntervalSince1970: TimeInterval(leaf.notValidBefore))
        let notValidAfter = Date(timeIntervalSince1970: TimeInterval(leaf.notValidAfter))
        let daysRemaining = Int(floor(notValidAfter.timeIntervalSince(now) / 86_400))
        if daysRemaining < 0 {
            throw ConfigurationError(
                message:
                    "TLS certificate at \(tls.certificate) expired on \(ISO8601DateFormatter().string(from: notValidAfter)); run oiu remote renew"
            )
        }
        if now < notValidBefore {
            throw ConfigurationError(
                message:
                    "TLS certificate at \(tls.certificate) is not valid until \(ISO8601DateFormatter().string(from: notValidBefore))"
            )
        }
        if logWarnings, daysRemaining <= 14 {
            log(
                "warning: TLS certificate at \(tls.certificate) expires in \(daysRemaining) day(s); run oiu remote renew"
            )
        }
        let certificates = parsedCertificates.map { NIOSSLCertificateSource.certificate($0) }
        let key = try NIOSSLPrivateKey(file: tls.key, format: .pem)
        return try NIOSSLContext(
            configuration: .makeServerConfiguration(certificateChain: certificates, privateKey: .privateKey(key)))
    }
}
