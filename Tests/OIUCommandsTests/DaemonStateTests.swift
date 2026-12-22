import Foundation
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUProtocol
@testable import OIUServer

/// `oiu status` and `oiu unload` must see what the daemon does without a connection to its socket.
struct DaemonStateTests {
    /// The file follows the queue and the running request, holds no text, and is gone after the exit.
    @Test func followsTheQueueAndTheRunningRequest() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let state = DaemonState(cacheDirectory: directory.path)
        state.publish()
        let pid = getpid()
        var report = try #require(DaemonState.report(cacheDirectory: directory.path, pid: pid))
        #expect(report["queued"] as? Int == 0)
        #expect(report["request"] as? String == "none")

        state.update {
            $0.waiting = 2
            $0.model = "small"
            $0.running = DaemonState.Running(
                model: "small", promptTokens: 1234, since: Date(timeIntervalSinceNow: -3))
        }
        report = try #require(DaemonState.report(cacheDirectory: directory.path, pid: pid))
        #expect(report["queued"] as? Int == 2)
        #expect(report["model"] as? String == "small")
        #expect(report["request"] as? String == "reading prompt")
        #expect(report["request_prompt_tokens"] as? Int == 1234)
        #expect((report["request_seconds"] as? Double ?? 0) >= 3)

        state.update { $0.running?.generating = true }
        report = try #require(DaemonState.report(cacheDirectory: directory.path, pid: pid))
        #expect(report["request"] as? String == "generating")

        // A file left by another process says nothing about this one.
        #expect(DaemonState.report(cacheDirectory: directory.path, pid: pid + 1) == nil)
        state.remove()
        #expect(DaemonState.report(cacheDirectory: directory.path, pid: pid) == nil)
    }

    /// The process number comes from the `pid = N` line of `launchctl print`.
    @Test func readsTheProcessFromLaunchctl() {
        let details = "local.oiu = {\n\tactive count = 1\n\tstate = running\n\tpid = 4321\n\tprogram = oiu\n}"
        #expect(Commands.processIdentifier(details) == 4321)
        #expect(Commands.processIdentifier("state = waiting") == nil)
        #expect(Commands.footprintBytes(getpid()).map { $0 > 0 } == true)
    }

    /// A stop request ends the watch like an idle exit, and requests that have not started get 503.
    @Test func stopsOnRequest() async throws {
        let root = try CommandTests.checkpoints()
        defer { try? FileManager.default.removeItem(at: root) }
        let configuration = try Configuration.load(arguments: [], directory: root)
        let server = try Server(configuration: configuration, sockets: nil)
        #expect(server.stoppingError == nil)
        let (events, continuation) = AsyncStream<MemoryPressureLevel>.makeStream()
        defer { continuation.finish() }
        server.stop()
        let reason = await server.watch(events, idleSeconds: nil)
        #expect(reason == .stopRequested(stopRunning: false, deadline: nil))
        server.stoppingOnRequest.withLockedValue { $0 = true }
        #expect(server.stoppingError == .shuttingDown)
        #expect(APIError.shuttingDown.status == 503)
        #expect(APIError.shuttingDown.retryAfter == 1)
    }
}
