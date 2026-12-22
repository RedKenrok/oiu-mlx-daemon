import Foundation
import NIOConcurrencyHelpers
import Testing

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUProtocol
@testable import OIUServer

/// End-to-end tests for `observability.md` and `discovery.md`:
/// daemon counters in a fake-engine run, `X-Request-Id` matching `req=ID` log lines,
/// zero prompt-marker leakage into logs, and `endpoint.json` written on daemon start.
struct ObservabilityAndDiscoveryTests {
    /// Counters add up accurately in a fake-engine run and persist to `daemon.json`,
    /// `X-Request-Id` matches `req=ID` in log lines, and prompt markers never appear in logs.
    @Test func countersRequestIDsAndNoPromptTextInLogs() async throws {
        let recordedLogs = NIOLockedValueBox<[String]>([])
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("oiu-obs-\(UUID().uuidString)")
        let modelDir = try LazyModelTests.makeCheckpoint(in: root, name: "Alpha")
        let endpointFile = root.appendingPathComponent("endpoint.json")
        defer { try? FileManager.default.removeItem(at: root) }

        var configuration = Configuration()
        configuration.model = modelDir.path
        configuration.cacheDirectory = root.appendingPathComponent("cache").path
        configuration.socket = "/tmp/oiu-obs-\(UUID().uuidString.prefix(8)).sock"
        defer { try? FileManager.default.removeItem(atPath: configuration.socket) }

        let engine = FakeHostedEngine(
            script: [.content("alpha")],
            simulatedReusedTokens: 2,
            simulatedFinish: .loop)
        let host = ModelHost(
            readMemoryLimit: { 1 << 34 }, writeMemoryLimit: { _ in }, clearMLXCache: {},
            releaseWiredBuffers: {},
            engineLoader: { _, _, _ in engine })
        let server = try Server(
            configuration: configuration, sockets: nil, readTimeout: .seconds(5),
            endpointFile: endpointFile, counterWriteInterval: .zero, host: host)

        let observer: @Sendable (String) -> Void = { line in
            recordedLogs.withLockedValue { $0.append(line) }
        }
        try await LogContext.$observer.withValue(observer) {
            let running = Task { try await server.run() }
            for _ in 0..<250
            where !FileManager.default.fileExists(atPath: configuration.socket)
                || !FileManager.default.fileExists(atPath: endpointFile.path)
            {
                try await Task.sleep(for: .milliseconds(20))
            }
            defer {
                server.stop()
                Task { _ = try? await running.value }
            }

            // 1. Discovery file was written on daemon startup with mode 0600 and version 1.
            let discovery = try #require(EndpointDiscovery.read(from: endpointFile))
            #expect(discovery["version"] as? Int == 1)
            #expect(discovery["socket"] as? String == configuration.socket)
            #expect(discovery["apis"] as? [String] == EndpointDiscovery.servedAPIs)
            #expect(discovery["models"] == nil)
            let attrs = try FileManager.default.attributesOfItem(atPath: endpointFile.path)
            #expect((attrs[.posixPermissions] as? Int) == 0o600)

            // 2. Send a Chat Completions request containing a unique secret marker string.
            let secretMarker = "PRIVATE_PROMPT_MARKER_987654321"
            let body = #"{"model":"Alpha","stream":false,"messages":[{"role":"user","content":"\#(secretMarker)"}]}"#
            let chat = try await RawConnection(
                path: configuration.socket,
                request:
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(body.utf8.count)\r\n\r\n\(body)"
            )
            #expect(await chat.waitFor("\"finish_reason\":\"length\""))

            // Extract X-Request-Id header and verify matching req=ID log line.
            let headerLine = try #require(
                chat.text.split(separator: "\r\n").first { $0.lowercased().hasPrefix("x-request-id:") })
            let requestID = headerLine.split(separator: ":", maxSplits: 1)[1].trimmingCharacters(in: .whitespaces)
            #expect(requestID.hasPrefix("req_"))
            await chat.close()

            // 3. Send a refused request (HTTP 400) and a health check (HTTP 200).
            let badBody = #"{"model":"Alpha","n":2,"messages":[{"role":"user","content":"hi"}]}"#
            let refused = try await RawConnection(
                path: configuration.socket,
                request:
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(badBody.utf8.count)\r\n\r\n\(badBody)"
            )
            #expect(await refused.waitFor("400 Bad Request"))
            await refused.close()

            let health = try await RawConnection(
                path: configuration.socket, request: "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            #expect(await health.waitFor("200 OK"))
            await health.close()

            // Allow deferred metric recording tasks to finish and flush to daemon.json.
            try await Task.sleep(for: .milliseconds(80))
            server.state.flush()

            let logs = recordedLogs.withLockedValue { $0 }
            #expect(logs.contains { $0.contains("req=\(requestID)") && $0.contains("finish=loop") })
            #expect(!logs.contains { $0.contains(secretMarker) })

            let report = try #require(DaemonState.report(cacheDirectory: configuration.cacheDirectory, pid: getpid()))
            let counters = try #require(report["counters"] as? [String: Any])
            let requests = try #require(counters["requests"] as? [String: [String: Int]])
            #expect(requests["/v1/chat/completions"]?["200"] == 1)
            #expect(requests["/v1/chat/completions"]?["400"] == 1)
            #expect(requests["/health"]?["200"] == 1)
            #expect((counters["prompt_tokens"] as? Int ?? 0) > 0)
            #expect(counters["answer_tokens"] as? Int == 1)
            #expect((counters["cache"] as? [String: Int])?["hit"] == 1)
            #expect(counters["loop_stops"] as? Int == 1)
            #expect(counters["model_loads"] as? Int == 1)
            #expect(counters["model_switches"] as? Int == 0)
            let summary = try #require(report["counters_summary"] as? String)
            #expect(summary.contains("loops=1"))
            #expect(summary.contains("loads=1"))

            server.stop()
            _ = try? await running.value
        }
    }
}
