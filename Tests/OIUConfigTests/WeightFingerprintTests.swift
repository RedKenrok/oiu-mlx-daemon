import Foundation
import Testing

@testable import OIUConfig

/// Checks that the cache fingerprint tells two versions of the weights apart, because a cache of one is wrong for the other.
@Suite struct WeightFingerprintTests {
    /// The size of each made-up tensor.
    private static let tensorBytes = 32 * 1024

    /// Writes a weight file with `count` tensors of zeros, and gives the tensor `changed` another value.
    private static func write(tensors count: Int, changed: Int?, to file: URL) throws {
        let entries = (0..<count).map { index in
            #""layer.\#(index)":{"dtype":"U8","shape":[\#(tensorBytes)],"data_offsets":[\#(index * tensorBytes),\#((index + 1) * tensorBytes)]}"#
        }
        let header = Data("{\(entries.joined(separator: ","))}".utf8)
        var data = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header
        for index in 0..<count { data.append(Data(repeating: index == changed ? 1 : 0, count: tensorBytes)) }
        try data.write(to: file)
    }

    /// A new version can have the same size, the same header and the same bytes in the samples of the file, while one tensor differs.
    @Test func everyTensorCounts() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-weights-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent("config.json"))
        var fingerprints: [String] = []
        for changed in [nil, 0, 9, 10, 23, 39] as [Int?] {
            try Self.write(tensors: 40, changed: changed, to: folder.appendingPathComponent("model.safetensors"))
            for _ in 0..<2 {
                fingerprints.append(
                    try CacheDirectorySupport.checkpointFingerprint(
                        modelDirectory: folder, modelCode: ["all": "test"]))
            }
        }
        #expect(Set(fingerprints).count == 6)
        #expect(stride(from: 0, to: 12, by: 2).allSatisfy { fingerprints[$0] == fingerprints[$0 + 1] })
    }

    /// A damaged header can name places outside the file. The loader reports it, so the fingerprint only has to survive it.
    @Test(arguments: ["[-9000,10]", "[0,9223372036854775807]", "[10,5]", "[1]", "\"text\""])
    func survivesADamagedHeader(offsets: String) throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-weights-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent("config.json"))
        let header = Data(#"{"a":{"data_offsets":\#(offsets)}}"#.utf8)
        let size = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
        try (size + header + Data(repeating: 1, count: 100)).write(
            to: folder.appendingPathComponent("model.safetensors"))
        let fingerprint = try CacheDirectorySupport.checkpointFingerprint(
            modelDirectory: folder, modelCode: ["all": "test"])
        #expect(!fingerprint.isEmpty)
    }

    /// A download that stops early can end inside the header, and a damaged file can name a header of any length.
    @Test(arguments: [0, 3, 8, 20], [30, UInt64(1) << 40, UInt64.max])
    func survivesACutOffHeader(bytes: Int, headerLength: UInt64) throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-weights-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try Data(#"{"model_type":"llama"}"#.utf8).write(to: folder.appendingPathComponent("config.json"))
        let header = Data(#"{"a":{"data_offsets":[0,10]}}"#.utf8)
        let file = withUnsafeBytes(of: headerLength.littleEndian) { Data($0) } + header
        try file.prefix(bytes).write(to: folder.appendingPathComponent("model.safetensors"))
        let fingerprint = try CacheDirectorySupport.checkpointFingerprint(
            modelDirectory: folder, modelCode: ["all": "test"])
        #expect(!fingerprint.isEmpty)
    }
}
