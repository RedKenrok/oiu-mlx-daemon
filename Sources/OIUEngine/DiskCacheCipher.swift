import CryptoKit
import Foundation
import MLX
import NIOConcurrencyHelpers
import OIUConfig
import Security

/// Encrypts what the disk cache writes, and names it with hashes that need a key.
///
/// The keys come from a private key in the Secure Enclave, a separate security chip area of the Mac. Its file holds only a form that works on the Mac that made it, so copied cache files are of no use elsewhere. Every part is sealed with AES-256-GCM, which also detects changed data.
struct DiskCacheCipher: Sendable {
    /// Seals the files and the tokens in the index.
    let contentKey: SymmetricKey
    /// Names blocks, points and conversations. With a hash without a key, someone who guesses a text could check whether it was in the cache.
    let nameKey: SymmetricKey

    /// The name of the key file, next to the index.
    static let keyFileName = "key"

    /// Derives both keys from one secret of the Secure Enclave.
    private init(key: SecureEnclave.P256.KeyAgreement.PrivateKey, publicKey: P256.KeyAgreement.PublicKey) throws {
        let secret = try key.sharedSecretFromKeyAgreement(with: publicKey)
        /// The key for one purpose.
        func derive(_ purpose: String) -> SymmetricKey {
            secret.hkdfDerivedSymmetricKey(
                using: SHA256.self, salt: Data(), sharedInfo: Data("oiu disk cache \(purpose)".utf8),
                outputByteCount: 32)
        }
        contentKey = derive("contents")
        nameKey = derive("names")
    }

    /// Reads the keys from `data`, the contents of a key file that `prepare` wrote on this Mac. Throws a `DiskCacheKeyError` when the Secure Enclave does not answer.
    private init(data: Data) throws {
        self = try Self.askingEnclave { try DiskCacheCipher(fileContents: data) }
    }

    /// Restores the private key from what the key file holds, and derives the keys.
    private init(fileContents data: Data) throws {
        // The first 64 bytes are the public key. Without its private half, which nobody keeps, it only serves to derive the secret.
        guard data.count > 64 else { throw DiskCacheError(message: "the key file of the disk cache is damaged") }
        try self.init(
            key: SecureEnclave.P256.KeyAgreement.PrivateKey(dataRepresentation: Data(data.dropFirst(64))),
            publicKey: P256.KeyAgreement.PublicKey(rawRepresentation: data.prefix(64)))
    }

    /// Makes new keys in the Secure Enclave, or throws a `DiskCacheKeyError`.
    private static func makeKeyData() throws -> Data {
        do { return try askingEnclave(makeEnclaveKey) } catch let error as DiskCacheKeyError { throw error } catch {
            throw DiskCacheKeyError(reason: error)
        }
    }

    /// Runs `request`, which asks the Secure Enclave, and throws a `DiskCacheKeyError` when there is no answer.
    ///
    /// The Secure Enclave answers through a service of macOS in milliseconds, but that call has no time limit of its own. Without one, a service that hangs would keep the model from loading.
    private static func askingEnclave<Value: Sendable>(
        _ request: @escaping @Sendable () throws -> Value
    ) throws -> Value {
        let answer = NIOLockedValueBox<Result<Value, any Error>?>(nil)
        let done = DispatchSemaphore(value: 0)
        // A thread of its own, because a call that hangs never gives its thread back.
        Thread.detachNewThread {
            let result = Result { try request() }
            answer.withLockedValue { $0 = result }
            done.signal()
        }
        guard done.wait(timeout: .now() + 10) == .success, let result = answer.withLockedValue({ $0 }) else {
            throw DiskCacheKeyError(reason: DiskCacheError(message: "the Secure Enclave does not answer"))
        }
        return try result.get()
    }

    /// Makes a private key in the Secure Enclave, and returns what the key file holds.
    private static func makeEnclaveKey() throws -> Data {
        guard SecureEnclave.isAvailable else { throw DiskCacheError(message: "this Mac has no Secure Enclave") }
        // The daemon also works behind a locked screen.
        var error: Unmanaged<CFError>?
        guard
            let access = SecAccessControlCreateWithFlags(
                nil, kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly, .privateKeyUsage, &error)
        else {
            throw error?.takeRetainedValue() ?? DiskCacheError(message: "no access rule for the key") as Error
        }
        let key = try SecureEnclave.P256.KeyAgreement.PrivateKey(accessControl: access)
        return P256.KeyAgreement.PrivateKey().publicKey.rawRepresentation + key.dataRepresentation
    }

    /// Gets the cache folder `root` ready for encrypted or plain files, and returns the cipher for encrypted ones.
    ///
    /// The key file exists exactly while the files are encrypted. So a switch in either direction removes all files of all models first, and so does a key from another Mac. When there is no key, this throws and leaves no plain files.
    static func prepare(root: URL, encrypted: Bool) throws -> DiskCacheCipher? {
        do {
            return try prepareFiles(root: root, encrypted: encrypted)
        } catch let error as DiskCacheKeyError {
            throw error
        } catch {
            throw DiskCacheKeyError(reason: error)
        }
    }

    /// Does the work of `prepare`, and can also throw the errors of files and keys.
    private static func prepareFiles(root: URL, encrypted: Bool) throws -> DiskCacheCipher? {
        let file = root.appendingPathComponent(keyFileName)
        let hasKey = FileManager.default.fileExists(atPath: file.path)
        guard encrypted else {
            if hasKey { try removeAll(in: root, reason: "the encryption was turned off") }
            return nil
        }
        if hasKey {
            // A key file that cannot be read now may be fine later, so that error leaves the files as well.
            let data = try Data(contentsOf: file)
            // Tried twice, because the other way out removes all files.
            for _ in 1...2 {
                do {
                    return try DiskCacheCipher(data: data)
                } catch let error as DiskCacheKeyError {
                    // No answer says nothing about the key, so the files stay for the next time.
                    throw error
                } catch {
                    log("could not use the key of the disk cache: \(error)", category: .cache)
                }
            }
            // When the Secure Enclave cannot make a key either, this throws, and the files stay as well.
            let newData = try makeKeyData()
            try removeAll(in: root, reason: "their key does not work on this Mac")
            try write(newData, to: file)
        } else {
            try removeAll(in: root, reason: "the encryption was turned on")
            try write(makeKeyData(), to: file)
        }
        return try DiskCacheCipher(data: Data(contentsOf: file))
    }

    /// Writes the key file, readable by the user only from the start.
    private static func write(_ data: Data, to file: URL) throws {
        let temporary = file.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).key")
        guard
            FileManager.default.createFile(
                atPath: temporary.path, contents: data, attributes: [.posixPermissions: 0o600])
        else { throw DiskCacheError(message: "could not write the key file of the disk cache") }
        try FileManager.default.moveItem(at: temporary, to: file)
    }

    /// Removes everything in the cache folder. The key goes last, so that an interrupted switch starts again.
    private static func removeAll(in root: URL, reason: String) throws {
        let manager = FileManager.default
        let children = try manager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        guard !children.isEmpty else { return }
        for child in children where child.lastPathComponent != keyFileName { try manager.removeItem(at: child) }
        let file = root.appendingPathComponent(keyFileName)
        if manager.fileExists(atPath: file.path) { try manager.removeItem(at: file) }
        log("removed the prompt caches on disk, because \(reason)", category: .cache)
    }

    /// Encrypts `data`. `place` says where it belongs, and opening it for another place fails.
    func seal(_ data: some DataProtocol, place: String) throws -> Data {
        guard let sealed = try AES.GCM.seal(data, using: contentKey, authenticating: Data(place.utf8)).combined else {
            throw DiskCacheError(message: "could not encrypt a part of the disk cache")
        }
        return sealed
    }

    /// Decrypts what `seal` made for the same `place`.
    func open(_ data: Data, place: String) throws -> Data {
        try AES.GCM.open(AES.GCM.SealedBox(combined: data), using: contentKey, authenticating: Data(place.utf8))
    }
}

/// There is no key for the disk cache, for example because the Secure Enclave does not answer. The model works without the cache.
struct DiskCacheKeyError: Error, CustomStringConvertible {
    let reason: any Error

    var description: String { "there is no key for the disk cache: \(reason)" }
}

/// The hash that names a part of the disk cache, with the key of an encrypted cache.
struct DiskCacheNameHasher {
    private var plain = SHA256()
    private var keyed: HMAC<SHA256>?

    /// Starts a name. Without a cipher, the hash needs no key.
    init(cipher: DiskCacheCipher?) { keyed = cipher.map { HMAC<SHA256>(key: $0.nameKey) } }

    /// Adds bytes to the hash.
    mutating func update(_ data: Data) {
        if keyed == nil { plain.update(data: data) } else { keyed?.update(data: data) }
    }

    /// Adds tokens to the hash.
    mutating func update(_ tokens: ArraySlice<Int>) { update(tokens.withUnsafeBytes { Data($0) }) }

    /// The first 16 bytes of the hash as text.
    func name() -> String {
        let bytes = keyed.map { Data($0.finalize()) } ?? Data(plain.finalize())
        return bytes.prefix(16).map { String(format: "%02x", $0) }.joined()
    }
}

/// An encrypted file with arrays. Each array is sealed on its own, so that a load decrypts one layer at a time and needs no second copy of the whole cache.
///
/// The file starts with a mark of 8 bytes and the length of the header. The sealed header lists the arrays, and the sealed arrays follow.
struct SealedArrayFile {
    /// One array in the header.
    private struct Item: Codable {
        let name: String
        let shape: [Int]
        let type: DType
        let offset: Int
        let length: Int
    }

    /// The sealed first part of the file.
    private struct Header: Codable {
        let items: [Item]
        let metadata: [String: String]
    }

    private static let mark = Data("OIUSEAL1".utf8)
    /// The bytes that sealing adds to each part: a nonce of 12 and a tag of 16.
    private static let sealBytes = 28

    let url: URL
    private let cipher: DiskCacheCipher
    private let header: Header
    private let dataStart: Int

    /// The values that `save` stored next to the arrays.
    var metadata: [String: String] { header.metadata }

    /// Where a part belongs: the folder of the model, the file and the part.
    private static func place(_ part: String, in url: URL) -> String {
        url.pathComponents.suffix(3).joined(separator: "/") + "#" + part
    }

    /// Opens `url` and decrypts its header.
    init(url: URL, cipher: DiskCacheCipher) throws {
        self.url = url
        self.cipher = cipher
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let start = Self.mark.count + MemoryLayout<UInt64>.size
        guard let prefix = try handle.read(upToCount: start), prefix.count == start, prefix.starts(with: Self.mark)
        else { throw DiskCacheError(message: "\(url.lastPathComponent) is not an encrypted cache file") }
        let length = prefix.suffix(MemoryLayout<UInt64>.size).withUnsafeBytes {
            UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self))
        }
        // A damaged length must not reserve memory for more than the file holds.
        guard length <= (try handle.seekToEnd()) else {
            throw DiskCacheError(message: "\(url.lastPathComponent) has a damaged header")
        }
        try handle.seek(toOffset: UInt64(start))
        let sealed = try handle.read(upToCount: Int(length)) ?? Data()
        header = try JSONDecoder().decode(
            Header.self, from: cipher.open(sealed, place: Self.place("header", in: url)))
        dataStart = start + Int(length)
    }

    /// Reads and decrypts the arrays whose names start with `prefix`.
    func arrays(prefix: String) throws -> [String: MLXArray] {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var arrays: [String: MLXArray] = [:]
        for item in header.items where item.name.hasPrefix(prefix) {
            // Foundation can keep the buffers of a read until the pool ends, which is otherwise after the whole load.
            arrays[item.name] = try autoreleasepool {
                try handle.seek(toOffset: UInt64(dataStart + item.offset))
                let sealed = try handle.read(upToCount: item.length) ?? Data()
                let data = try cipher.open(sealed, place: Self.place("array " + item.name, in: url))
                return MLXArray(data, item.shape, dtype: item.type)
            }
        }
        return arrays
    }

    /// Writes `arrays` to `file`, sealed for their final place `url`.
    static func write(
        arrays: [String: MLXArray], metadata: [String: String], to file: URL, finally url: URL,
        cipher: DiskCacheCipher
    ) throws {
        try checkedEval(Array(arrays.values))
        var items: [Item] = []
        var offset = 0
        let names = arrays.keys.sorted()
        for name in names {
            guard let array = arrays[name] else { continue }
            let length = array.nbytes + sealBytes
            items.append(Item(name: name, shape: array.shape, type: array.dtype, offset: offset, length: length))
            offset += length
        }
        let header = try cipher.seal(
            JSONEncoder().encode(Header(items: items, metadata: metadata)), place: place("header", in: url))
        guard FileManager.default.createFile(atPath: file.path, contents: nil, attributes: [.posixPermissions: 0o600])
        else { throw DiskCacheError(message: "could not create \(file.lastPathComponent)") }
        let handle = try FileHandle(forWritingTo: file)
        defer { try? handle.close() }
        try handle.write(contentsOf: mark)
        try handle.write(contentsOf: withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) })
        try handle.write(contentsOf: header)
        for item in items {
            guard let array = arrays[item.name] else { continue }
            try autoreleasepool {
                let sealed = try cipher.seal(
                    array.asData(access: .noCopyIfContiguous).data, place: place("array " + item.name, in: url))
                guard sealed.count == item.length else {
                    throw DiskCacheError(message: "array \(item.name) has another size than its type and shape")
                }
                try handle.write(contentsOf: sealed)
            }
        }
    }
}
