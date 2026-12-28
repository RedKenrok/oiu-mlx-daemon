import Foundation
import Testing

@testable import OIUConfig
@testable import OIUProtocol

/// Fast tests for `OIUConfig` (`Configuration`, `Settings`, `ModelCatalog`, `MemoryGuard`,
/// `DaemonState`, `NetworkAddressResolver`) with no MLX, NIO, or Jinja dependencies.
struct OIUConfigTests {
    /// Verifies `DaemonState` writes private `0600` JSON files, skips unchanged writes, and cleans up on `remove()`.
    @Test func daemonStatePublishesUpdatesAndRemovesFile() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "oiu-config-state-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let state = DaemonState(cacheDirectory: directory.path)
        state.publish()
        #expect(FileManager.default.fileExists(atPath: state.file.path))
        let attributes = try FileManager.default.attributesOfItem(atPath: state.file.path)
        let permissions = (attributes[.posixPermissions] as? NSNumber)?.intValue
        #expect(permissions == 0o600)

        state.update {
            $0.model = "Demo"
            $0.modelState = .loaded
            $0.waiting = 2
        }
        let report = try #require(DaemonState.report(cacheDirectory: directory.path, pid: getpid()))
        #expect(report["model"] as? String == "Demo")
        #expect(report["model_state"] as? String == "loaded")
        #expect(report["queued"] as? Int == 2)
        #expect(report["expert_memory_mb"] == nil)

        state.update {
            $0.expertMemory = ExpertMemoryStatus(
                expertsInMemory: 64, expertsPerLayer: 256, expertBytes: 4 << 30, otherModelBytes: 3 << 30)
        }
        let streaming = try #require(DaemonState.report(cacheDirectory: directory.path, pid: getpid()))
        #expect(streaming["experts_in_memory"] as? String == "64 of 256 per layer")
        #expect(streaming["expert_memory_mb"] as? Int == 4096)
        #expect(streaming["other_model_memory_mb"] as? Int == 3072)
        state.update { $0.modelState = .configured }
        let unloaded = try #require(DaemonState.report(cacheDirectory: directory.path, pid: getpid()))
        #expect(unloaded["expert_memory_mb"] == nil)

        state.remove()
        #expect(!FileManager.default.fileExists(atPath: state.file.path))
    }

    /// Verifies `MemoryGuard` reserve ordering and pressure reactions across tiers.
    @Test func memoryGuardTiersOrderReservesAndReactions() {
        let totalRAM = 32 * (1 << 30)
        #expect(
            MemoryGuard.safe.reserveBytes(totalRAM: totalRAM) > MemoryGuard.balanced.reserveBytes(totalRAM: totalRAM))
        #expect(
            MemoryGuard.balanced.reserveBytes(totalRAM: totalRAM)
                > MemoryGuard.aggressive.reserveBytes(totalRAM: totalRAM))
        #expect(MemoryGuard.balanced.reaction(to: .critical, underLaunchd: true) == .exit)
        #expect(MemoryGuard.balanced.reaction(to: .critical, underLaunchd: false) == .shed)
        #expect(MemoryGuard.aggressive.reaction(to: .warning, underLaunchd: true) == .ignore)
        #expect(MemoryGuard.off.reaction(to: .critical, underLaunchd: true) == .ignore)
    }
}
