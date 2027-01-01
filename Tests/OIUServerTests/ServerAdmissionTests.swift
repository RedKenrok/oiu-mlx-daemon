import Foundation
import Testing

@testable import OIUCommands
@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol
@testable import OIUServer

/// Admission over a real socket: a request that waits for the model must hear from the daemon at
/// once, a full queue must answer 429 at once, and a client that leaves must free its place.
@Suite(.serialized) struct ServerAdmissionTests {

    @Test func waitingRequestGetsItsHeadersAtOnce() async throws {
        let gate = Gate()
        let engine = FakeHostedEngine(gate: gate)
        let daemon = try await TestDaemon.start(queueSize: 4, engine: engine)
        let first = try await daemon.request(stream: true)
        #expect(await daemon.eventually { engine.started.withLockedValue { $0 } == 1 })
        let second = try await daemon.request(stream: true)
        #expect(await second.waitFor("HTTP/1.1 200", seconds: 2))
        #expect(await second.waitFor(#""role":"assistant""#, seconds: 2))
        #expect(await daemon.eventually { daemon.waiting == 1 })
        gate.open()
        #expect(await first.waitFor("[DONE]"))
        #expect(await second.waitFor("[DONE]"))
        #expect(await daemon.eventually { daemon.waiting == 0 })
        await first.close()
        await second.close()
        await daemon.stop()
    }

    @Test func fullQueueAnswers429AtOnce() async throws {
        let gate = Gate()
        let engine = FakeHostedEngine(gate: gate)
        let daemon = try await TestDaemon.start(queueSize: 0, engine: engine)
        let first = try await daemon.request(stream: true)
        #expect(await daemon.eventually { engine.started.withLockedValue { $0 } == 1 })
        let second = try await daemon.request(stream: false)
        #expect(await second.waitFor("HTTP/1.1 429", seconds: 2))
        gate.open()
        #expect(await first.waitFor("[DONE]"))
        await first.close()
        await second.close()
        await daemon.stop()
    }

    @Test func waitingClientThatLeavesFreesItsPlace() async throws {
        let gate = Gate()
        let engine = FakeHostedEngine(gate: gate)
        let daemon = try await TestDaemon.start(queueSize: 1, engine: engine)
        let first = try await daemon.request(stream: true)
        #expect(await daemon.eventually { engine.started.withLockedValue { $0 } == 1 })
        let leaving = try await daemon.request(stream: true)
        #expect(await leaving.waitFor("HTTP/1.1 200", seconds: 2))
        #expect(await daemon.eventually { daemon.waiting == 1 })
        await leaving.close()
        #expect(await daemon.eventually { daemon.waiting == 0 })
        // The place the client left is free again, so the queue of one has room.
        let next = try await daemon.request(stream: true)
        #expect(await next.waitFor("HTTP/1.1 200", seconds: 2))
        gate.open()
        #expect(await first.waitFor("[DONE]"))
        #expect(await next.waitFor("[DONE]"))
        #expect(engine.started.withLockedValue { $0 } == 2)
        await first.close()
        await next.close()
        await daemon.stop()
    }

    @Test func promptThatCanNeverFitIsRefusedBeforeAdmission() async throws {
        let gate = Gate()
        let engine = FakeHostedEngine(gate: gate)
        let daemon = try await TestDaemon.start(queueSize: 4, engine: engine)
        let first = try await daemon.request(stream: true)
        #expect(await daemon.eventually { engine.started.withLockedValue { $0 } == 1 })
        // A terabyte per token: no prompt fits, whatever the cache gives up.
        engine.facts.withLockedValue { $0 = MemoryFacts(bytesPerToken: 1 << 40) }
        let second = try await daemon.request(stream: true)
        #expect(await second.waitFor("HTTP/1.1 503", seconds: 2))
        #expect(await second.waitFor("insufficient_memory", seconds: 2))
        #expect(daemon.waiting == 0)
        gate.open()
        #expect(await first.waitFor("[DONE]"))
        await first.close()
        await second.close()
        await daemon.stop()
    }

    @Test func criticalPressureStopsTheRequestWhileAWarningWaitsForTheModel() async throws {
        let gate = Gate()
        let engine = FakeHostedEngine(gate: gate)
        let daemon = try await TestDaemon.start(queueSize: 4, engine: engine)
        let first = try await daemon.request(stream: true)
        #expect(await daemon.eventually { engine.started.withLockedValue { $0 } == 1 })
        // A watcher as launchd's daemon runs it, where a critical event means an exit. It
        // belongs to a second server on the same host, because the running daemon's own
        // watcher already waits for that server's stop requests.
        let launchdServer = try Server(
            configuration: daemon.server.configuration, sockets: nil, readTimeout: .seconds(30),
            host: daemon.server.host)
        let (events, send) = AsyncStream<MemoryPressureLevel>.makeStream()
        let watcher = Task { await launchdServer.watch(events, exitAfter: TimeSpan(seconds: 3600)) }
        send.yield(.warning)
        // The shed waits for the model, which the held generation keeps.
        #expect(await daemon.eventually { engine.shedCalls.withLockedValue { $0 } == 1 })
        send.yield(.critical)
        send.yield(.warning)
        #expect(await daemon.eventually { engine.stopped.withLockedValue { $0 } })
        #expect(launchdServer.stoppingForPressure.withLockedValue { $0 })
        #expect(engine.started.withLockedValue { $0 } == 1)
        gate.open()
        #expect(await watcher.value == .memoryPressure)
        #expect(await first.waitFor(#""code":"memory_pressure""#))
        await first.close()
        await daemon.stop()
    }
}
