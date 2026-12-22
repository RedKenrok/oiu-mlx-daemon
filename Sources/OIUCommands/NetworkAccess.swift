import CryptoKit
import Darwin
import Foundation
import OIUConfig
import SwiftASN1
import X509

/// Metadata extracted from a PEM-encoded X.509 leaf certificate.
public struct CertificateInfo: Sendable, Equatable {
    /// Subject distinguished name string.
    public let subject: String
    /// DNS names present in the Subject Alternative Name extension.
    public let dnsNames: [String]
    /// IP addresses present in the Subject Alternative Name extension.
    public let ipAddresses: [String]
    /// Start of validity period.
    public let notValidBefore: Date
    /// End of validity period.
    public let notValidAfter: Date
    /// Whole days left until expiry (negative when already expired).
    public let daysRemaining: Int
    /// Colon-separated uppercase SHA-256 fingerprint of the DER-encoded leaf certificate.
    public let sha256Fingerprint: String

    /// Whether the certificate has already expired at the inspection timestamp.
    public var isExpired: Bool { daysRemaining < 0 }

    /// Whether the certificate expires within `CertificateManager.expiryWarningDays` days.
    public var isExpiringSoon: Bool { !isExpired && daysRemaining <= CertificateManager.expiryWarningDays }
}

/// Generates self-signed TLS certificates, creates random API key files, and inspects X.509 expiry.
public enum CertificateManager {
    /// Threshold in days for logging an upcoming certificate expiry warning.
    public static let expiryWarningDays = 14
    /// Default validity lifetime in days for self-signed local and LAN certificates.
    public static let defaultSelfSignedValidityDays = 365

    /// Generates a P-256 self-signed server certificate and writes cert and key PEM files cleanly.
    @discardableResult
    public static func generateSelfSigned(
        commonName: String,
        dnsNames: [String],
        ipAddresses: [String],
        validityDays: Int = defaultSelfSignedValidityDays,
        certificatePath: String,
        keyPath: String,
        now: Date = Date()
    ) throws -> CertificateInfo {
        let signingKey = P256.Signing.PrivateKey()
        let certificatePrivateKey = Certificate.PrivateKey(signingKey)
        let distinguishedName = try DistinguishedName {
            CommonName(commonName)
        }

        var alternativeNames: [GeneralName] = []
        for dnsName in dnsNames where !dnsName.isEmpty {
            alternativeNames.append(.dnsName(dnsName))
        }
        for ipAddress in ipAddresses {
            if let bytes = NetworkAddressResolver.parseIPBytes(ipAddress) {
                alternativeNames.append(.ipAddress(ASN1OctetString(contentBytes: ArraySlice(bytes))))
            }
        }

        let notValidBefore = now.addingTimeInterval(-300)
        let notValidAfter = now.addingTimeInterval(Double(validityDays) * 86_400)
        let extensions = try Certificate.Extensions {
            Critical(BasicConstraints.notCertificateAuthority)
            Critical(KeyUsage(digitalSignature: true, keyEncipherment: true))
            try ExtendedKeyUsage([ExtendedKeyUsage.Usage.serverAuth])
            if !alternativeNames.isEmpty {
                SubjectAlternativeNames(alternativeNames)
            }
        }
        let certificate = try Certificate(
            version: .v3,
            serialNumber: Certificate.SerialNumber(),
            publicKey: certificatePrivateKey.publicKey,
            notValidBefore: notValidBefore,
            notValidAfter: notValidAfter,
            issuer: distinguishedName,
            subject: distinguishedName,
            signatureAlgorithm: .ecdsaWithSHA256,
            extensions: extensions,
            issuerPrivateKey: certificatePrivateKey
        )

        let certificatePEM = try certificate.serializeAsPEM().pemString + "\n"
        let keyPEM = signingKey.pemRepresentation + "\n"
        try writePrivateFile(Data(keyPEM.utf8), to: keyPath)
        try writePublicFile(Data(certificatePEM.utf8), to: certificatePath)
        return try inspectCertificate(certificate, now: now)
    }

    /// Reads the leaf X.509 certificate from a PEM file and reports its names, expiry, and SHA-256 fingerprint.
    public static func inspectCertificate(at path: String, now: Date = Date()) throws -> CertificateInfo {
        let pemText: String
        do {
            pemText = try String(contentsOfFile: path, encoding: .utf8)
        } catch {
            throw ConfigurationError(message: "cannot read certificate at \(path): \(error.localizedDescription)")
        }
        let documents: [PEMDocument]
        do {
            documents = try PEMDocument.parseMultiple(pemString: pemText)
        } catch {
            throw ConfigurationError(message: "invalid PEM certificate at \(path): \(error)")
        }
        guard let leafDocument = documents.first(where: { $0.discriminator == "CERTIFICATE" }) else {
            throw ConfigurationError(message: "no CERTIFICATE block found in \(path)")
        }
        let certificate: Certificate
        do {
            certificate = try Certificate(derEncoded: leafDocument.derBytes)
        } catch {
            throw ConfigurationError(message: "cannot decode X.509 certificate at \(path): \(error)")
        }
        return try inspectCertificate(certificate, now: now)
    }

    /// Extracts metadata and expiry information from a decoded `X509.Certificate`.
    static func inspectCertificate(_ certificate: Certificate, now: Date = Date()) throws -> CertificateInfo {
        var dnsNames: [String] = []
        var ipAddresses: [String] = []
        if let subjectAlternativeNames = try certificate.extensions.subjectAlternativeNames {
            for entry in subjectAlternativeNames {
                switch entry {
                case .dnsName(let name):
                    dnsNames.append(name)
                case .ipAddress(let octets):
                    if let formatted = NetworkAddressResolver.formatIPBytes(Array(octets.bytes)) {
                        ipAddresses.append(formatted)
                    }
                default:
                    continue
                }
            }
        }
        var serializer = DER.Serializer()
        try certificate.serialize(into: &serializer)
        let digest = SHA256.hash(data: serializer.serializedBytes)
        let fingerprint = digest.map { String(format: "%02X", $0) }.joined(separator: ":")
        let remainingSeconds = certificate.notValidAfter.timeIntervalSince(now)
        let daysRemaining = remainingSeconds < 0 ? -1 : Int(floor(remainingSeconds / 86_400))
        return CertificateInfo(
            subject: certificate.subject.description,
            dnsNames: dnsNames,
            ipAddresses: ipAddresses,
            notValidBefore: certificate.notValidBefore,
            notValidAfter: certificate.notValidAfter,
            daysRemaining: daysRemaining,
            sha256Fingerprint: fingerprint
        )
    }

    /// Creates a random 256-bit hex API key file with mode 0600 if one does not already exist with non-empty content.
    @discardableResult
    public static func ensureAPIKeyFile(at path: String) throws -> Bool {
        if FileManager.default.fileExists(atPath: path) {
            let existing = try String(contentsOfFile: path, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !existing.isEmpty {
                chmod(path, 0o600)
                return false
            }
        }
        let keyBytes = SymmetricKey(size: .bits256).withUnsafeBytes { Array($0) }
        let hexKey = keyBytes.map { String(format: "%02x", $0) }.joined() + "\n"
        try writePrivateFile(Data(hexKey.utf8), to: path)
        return true
    }

    /// Atomically writes secret material with mode 0600 from creation so it is never readable by other users.
    public static func writePrivateFile(_ data: Data, to path: String) throws {
        try PrivateFile.write(data, to: path)
    }

    /// Atomically writes a non-secret file (such as a public certificate PEM) with mode 0644.
    public static func writePublicFile(_ data: Data, to path: String) throws {
        try PrivateFile.writePublic(data, to: path)
    }
}
