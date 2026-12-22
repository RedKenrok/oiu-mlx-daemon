import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOHTTP1
import NIOPosix
import NIOSSL
import OIUConfig

/// Native SwiftNIO HTTP/HTTPS probe used by `oiu doctor --live` instead of spawning `/usr/bin/curl`.
/// Verifies live Unix socket endpoints (`/health`, `/v1/models`) and confirms that configured HTTPS
/// and plain HTTP listeners complete handshakes and reject unauthenticated requests with HTTP 401.
public enum LiveListenerProbe {
    /// Captures the HTTP status code of the first response head on a short-lived probe connection.
    private final class StatusCaptureHandler: ChannelInboundHandler, @unchecked Sendable {
        typealias InboundIn = HTTPClientResponsePart

        private let promise: EventLoopPromise<Int>
        private var completed = false

        /// Creates a handler completing `promise` with the received HTTP response status code.
        init(promise: EventLoopPromise<Int>) {
            self.promise = promise
        }

        /// Succeeds `promise` as soon as the response status line arrives.
        func channelRead(context: ChannelHandlerContext, data: NIOAny) {
            let part = unwrapInboundIn(data)
            if case .head(let head) = part, !completed {
                completed = true
                promise.succeed(Int(head.status.code))
                context.close(promise: nil)
            }
        }

        /// Fails `promise` on connection or TLS handshake errors.
        func errorCaught(context: ChannelHandlerContext, error: Error) {
            if !completed {
                completed = true
                promise.fail(error)
            }
            context.close(promise: nil)
        }

        /// Fails `promise` if the peer closes the connection before returning an HTTP head.
        func channelInactive(context: ChannelHandlerContext) {
            if !completed {
                completed = true
                promise.fail(ConfigurationError(message: "connection closed before receiving an HTTP status line"))
            }
        }
    }

    /// Captures the full HTTP status code and response body on a short-lived Unix-socket management request.
    private final class ResponseCaptureHandler: ChannelInboundHandler, @unchecked Sendable {
        typealias InboundIn = HTTPClientResponsePart

        private let promise: EventLoopPromise<(status: Int, body: Data)>
        private var statusCode: Int?
        private var body = Data()
        private var completed = false

        /// Creates a handler completing `promise` when the full HTTP response arrives.
        init(promise: EventLoopPromise<(status: Int, body: Data)>) {
            self.promise = promise
        }

        /// Collects status, body chunks, and completes `promise` on `.end`.
        func channelRead(context: ChannelHandlerContext, data: NIOAny) {
            switch unwrapInboundIn(data) {
            case .head(let head):
                statusCode = Int(head.status.code)
            case .body(var buffer):
                if let bytes = buffer.readBytes(length: buffer.readableBytes) {
                    body.append(contentsOf: bytes)
                }
            case .end:
                if !completed {
                    completed = true
                    promise.succeed((status: statusCode ?? 0, body: body))
                    context.close(promise: nil)
                }
            }
        }

        /// Fails `promise` on transport errors.
        func errorCaught(context: ChannelHandlerContext, error: Error) {
            if !completed {
                completed = true
                promise.fail(error)
            }
            context.close(promise: nil)
        }

        /// Fails `promise` if the peer closes before completing the response.
        func channelInactive(context: ChannelHandlerContext) {
            if !completed {
                completed = true
                if let statusCode {
                    promise.succeed((status: statusCode, body: body))
                } else {
                    promise.fail(ConfigurationError(message: "connection closed before receiving an HTTP response"))
                }
            }
        }
    }

    /// Timing and token-usage summary captured from one streaming `/v1/chat/completions` turn over a Unix socket.
    public struct ChatStreamMeasurement: Sendable, Equatable {
        public let status: Int
        public let ttftSeconds: Double
        public let totalSeconds: Double
        public let promptTokens: Int
        public let cachedTokens: Int
        public let completionTokens: Int
        public let errorMessage: String?

        /// Creates a streaming chat measurement snapshot.
        public init(
            status: Int,
            ttftSeconds: Double,
            totalSeconds: Double,
            promptTokens: Int,
            cachedTokens: Int,
            completionTokens: Int,
            errorMessage: String? = nil
        ) {
            self.status = status
            self.ttftSeconds = ttftSeconds
            self.totalSeconds = totalSeconds
            self.promptTokens = promptTokens
            self.cachedTokens = cachedTokens
            self.completionTokens = completionTokens
            self.errorMessage = errorMessage
        }
    }

    /// Parses SSE chat-completion chunks as they arrive on a Unix socket to measure exact TTFT,
    /// total turn duration, and final token usage without buffering the whole response in memory.
    private final class ChatStreamCaptureHandler: ChannelInboundHandler, @unchecked Sendable {
        typealias InboundIn = HTTPClientResponsePart

        private let promise: EventLoopPromise<ChatStreamMeasurement>
        private let startInstant: ContinuousClock.Instant
        private var firstTokenInstant: ContinuousClock.Instant?
        private var statusCode: Int?
        private var lineBuffer = Data()
        private var errorBody = Data()
        private var promptTokens = 0
        private var cachedTokens = 0
        private var completionTokens = 0
        private var completed = false

        /// Creates a streaming SSE handler anchored at `startInstant`.
        init(promise: EventLoopPromise<ChatStreamMeasurement>, startInstant: ContinuousClock.Instant) {
            self.promise = promise
            self.startInstant = startInstant
        }

        /// Consumes response parts, recording the first emitted delta timestamp and final usage block.
        func channelRead(context: ChannelHandlerContext, data: NIOAny) {
            switch unwrapInboundIn(data) {
            case .head(let head):
                statusCode = Int(head.status.code)
            case .body(var buffer):
                guard let bytes = buffer.readBytes(length: buffer.readableBytes), !bytes.isEmpty else { return }
                if statusCode == 200 {
                    lineBuffer.append(contentsOf: bytes)
                    drainLines()
                } else {
                    errorBody.append(contentsOf: bytes)
                }
            case .end:
                finish(context: context)
            }
        }

        /// Fails `promise` on transport errors.
        func errorCaught(context: ChannelHandlerContext, error: Error) {
            if !completed {
                completed = true
                promise.fail(error)
            }
            context.close(promise: nil)
        }

        /// Completes or fails `promise` if the peer closes the socket.
        func channelInactive(context: ChannelHandlerContext) {
            guard !completed else { return }
            if statusCode != nil {
                finish(context: context)
            } else {
                completed = true
                promise.fail(ConfigurationError(message: "connection closed before receiving an HTTP response"))
            }
        }

        /// Parses all newline-delimited SSE lines currently buffered.
        private func drainLines() {
            while let newlineIndex = lineBuffer.firstIndex(of: 0x0A) {
                let lineData = lineBuffer.subdata(in: lineBuffer.startIndex..<newlineIndex)
                lineBuffer.removeSubrange(lineBuffer.startIndex...newlineIndex)
                processLine(lineData)
            }
        }

        /// Processes a single SSE `data:` line to detect the first generated token and final usage counts.
        private func processLine(_ lineData: Data) {
            guard var line = String(data: lineData, encoding: .utf8) else { return }
            if line.hasSuffix("\r") { line.removeLast() }
            guard line.hasPrefix("data: ") else { return }
            let payload = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
            guard !payload.isEmpty, payload != "[DONE]",
                let object = try? JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any]
            else { return }
            if firstTokenInstant == nil,
                let choices = object["choices"] as? [[String: Any]],
                let delta = choices.first?["delta"] as? [String: Any]
            {
                let hasContent = (delta["content"] as? String)?.isEmpty == false
                let hasReasoning =
                    (delta["reasoning"] as? String)?.isEmpty == false
                    || (delta["reasoning_content"] as? String)?.isEmpty == false
                let hasToolCalls = (delta["tool_calls"] as? [Any])?.isEmpty == false
                if hasContent || hasReasoning || hasToolCalls {
                    firstTokenInstant = ContinuousClock.now
                }
            }
            if let usage = object["usage"] as? [String: Any] {
                if let prompt = usage["prompt_tokens"] as? Int { promptTokens = prompt }
                if let completion = usage["completion_tokens"] as? Int { completionTokens = completion }
                if let details = usage["prompt_tokens_details"] as? [String: Any],
                    let cached = details["cached_tokens"] as? Int
                {
                    cachedTokens = cached
                }
            }
        }

        /// Finalizes timing and completes `promise`.
        private func finish(context: ChannelHandlerContext) {
            guard !completed else { return }
            completed = true
            if !lineBuffer.isEmpty {
                processLine(lineBuffer)
                lineBuffer.removeAll()
            }
            let endInstant = ContinuousClock.now
            let totalSeconds = LiveListenerProbe.durationSeconds(startInstant.duration(to: endInstant))
            let ttftSeconds =
                firstTokenInstant.map {
                    LiveListenerProbe.durationSeconds(startInstant.duration(to: $0))
                } ?? totalSeconds
            let status = statusCode ?? 0
            var errorMessage: String?
            if status != 200 {
                let object = (try? JSONSerialization.jsonObject(with: errorBody)) as? [String: Any]
                errorMessage =
                    (object?["error"] as? [String: Any])?["message"] as? String
                    ?? "HTTP \(status)"
            }
            promise.succeed(
                ChatStreamMeasurement(
                    status: status,
                    ttftSeconds: ttftSeconds,
                    totalSeconds: totalSeconds,
                    promptTokens: promptTokens,
                    cachedTokens: cachedTokens,
                    completionTokens: completionTokens,
                    errorMessage: errorMessage))
            context.close(promise: nil)
        }
    }

    /// Converts a Swift `Duration` into seconds as a `Double`.
    private static func durationSeconds(_ duration: Duration) -> Double {
        let (seconds, attoseconds) = duration.components
        return Double(seconds) + Double(attoseconds) / 1e18
    }

    /// Streams one `POST /v1/chat/completions` request over a Unix domain socket and returns its
    /// exact TTFT, total latency, and reported token usage.
    public static func streamUnixSocketChat(
        at socketPath: String, body: Data, timeoutSeconds: Int64 = 600
    ) throws -> ChatStreamMeasurement {
        let targetDescription = "Unix socket \(socketPath) /v1/chat/completions"
        let group = MultiThreadedEventLoopGroup(numberOfThreads: 1)
        defer { try? group.syncShutdownGracefully() }
        let eventLoop = group.next()
        let measurementPromise = eventLoop.makePromise(of: ChatStreamMeasurement.self)
        let deadlineTask = eventLoop.scheduleTask(in: .seconds(timeoutSeconds)) {
            measurementPromise.fail(ConfigurationError(message: "timed out calling \(targetDescription)"))
        }
        defer { deadlineTask.cancel() }

        let startInstant = ContinuousClock.now
        let bootstrap = ClientBootstrap(group: eventLoop)
            .connectTimeout(.seconds(min(timeoutSeconds, 15)))
            .channelInitializer { channel in
                channel.eventLoop.makeCompletedFuture {
                    try channel.pipeline.syncOperations.addHTTPClientHandlers()
                    try channel.pipeline.syncOperations.addHandler(
                        ChatStreamCaptureHandler(promise: measurementPromise, startInstant: startInstant))
                }
            }

        let channel: Channel
        do {
            channel = try bootstrap.connect(unixDomainSocketPath: socketPath).wait()
        } catch {
            throw ConfigurationError(message: "could not connect to \(targetDescription): \(error)")
        }
        defer { try? channel.close().wait() }

        var head = HTTPRequestHead(version: .http1_1, method: .POST, uri: "/v1/chat/completions")
        head.headers.add(name: "Host", value: "localhost")
        head.headers.add(name: "Content-Type", value: "application/json")
        head.headers.add(name: "Accept", value: "text/event-stream")
        head.headers.add(name: "Content-Length", value: String(body.count))
        head.headers.add(name: "Connection", value: "close")
        channel.write(HTTPClientRequestPart.head(head), promise: nil)
        if !body.isEmpty {
            var buffer = channel.allocator.buffer(capacity: body.count)
            buffer.writeBytes(body)
            channel.write(HTTPClientRequestPart.body(.byteBuffer(buffer)), promise: nil)
        }
        channel.writeAndFlush(HTTPClientRequestPart.end(nil), promise: nil)
        do {
            return try measurementPromise.futureResult.wait()
        } catch let error as ConfigurationError {
            throw error
        } catch {
            throw ConfigurationError(message: "request failed on \(targetDescription): \(error)")
        }
    }

    /// Sends one HTTP/1.1 `POST` request with a JSON body over a Unix domain socket and returns its status and body.
    public static func postUnixSocket(
        at socketPath: String, endpoint: String, body: Data = Data(), timeoutSeconds: Int64 = 600
    ) throws -> (status: Int, body: Data) {
        let targetDescription = "Unix socket \(socketPath) \(endpoint)"
        let group = MultiThreadedEventLoopGroup(numberOfThreads: 1)
        defer { try? group.syncShutdownGracefully() }
        let eventLoop = group.next()
        let responsePromise = eventLoop.makePromise(of: (status: Int, body: Data).self)
        let deadlineTask = eventLoop.scheduleTask(in: .seconds(timeoutSeconds)) {
            responsePromise.fail(ConfigurationError(message: "timed out calling \(targetDescription)"))
        }
        defer { deadlineTask.cancel() }

        let bootstrap = ClientBootstrap(group: eventLoop)
            .connectTimeout(.seconds(min(timeoutSeconds, 15)))
            .channelInitializer { channel in
                channel.eventLoop.makeCompletedFuture {
                    try channel.pipeline.syncOperations.addHTTPClientHandlers()
                    try channel.pipeline.syncOperations.addHandler(ResponseCaptureHandler(promise: responsePromise))
                }
            }

        let channel: Channel
        do {
            channel = try bootstrap.connect(unixDomainSocketPath: socketPath).wait()
        } catch {
            throw ConfigurationError(message: "could not connect to \(targetDescription): \(error)")
        }
        defer { try? channel.close().wait() }

        var head = HTTPRequestHead(version: .http1_1, method: .POST, uri: endpoint)
        head.headers.add(name: "Host", value: "localhost")
        head.headers.add(name: "Content-Type", value: "application/json")
        head.headers.add(name: "Content-Length", value: String(body.count))
        head.headers.add(name: "Connection", value: "close")
        channel.write(HTTPClientRequestPart.head(head), promise: nil)
        if !body.isEmpty {
            var buffer = channel.allocator.buffer(capacity: body.count)
            buffer.writeBytes(body)
            channel.write(HTTPClientRequestPart.body(.byteBuffer(buffer)), promise: nil)
        }
        channel.writeAndFlush(HTTPClientRequestPart.end(nil), promise: nil)
        do {
            return try responsePromise.futureResult.wait()
        } catch let error as ConfigurationError {
            throw error
        } catch {
            throw ConfigurationError(message: "request failed on \(targetDescription): \(error)")
        }
    }

    /// Probes a Unix domain socket endpoint with `GET` and returns its HTTP status code.
    public static func probeUnixSocket(
        at socketPath: String, endpoint: String, timeoutSeconds: Int64 = 15
    ) throws -> Int {
        try runProbe(
            targetDescription: "Unix socket \(socketPath) \(endpoint)",
            timeoutSeconds: timeoutSeconds,
            connect: { bootstrap in bootstrap.connect(unixDomainSocketPath: socketPath) },
            tlsConfiguration: nil,
            hostHeader: "localhost",
            endpoint: endpoint)
    }

    /// Probes an HTTPS listener over TCP + TLS, confirming the TLS handshake succeeds, verifying that
    /// the live server presents the exact leaf certificate configured at `certificatePath`, sending
    /// `GET <endpoint>` without an API key, and returning its HTTP status code.
    public static func probeHTTPS(
        host: String, port: Int, certificatePath: String, endpoint: String = "/health", timeoutSeconds: Int64 = 15
    ) throws -> Int {
        let expectedLeafDER: [UInt8]
        do {
            let certs = try NIOSSLCertificate.fromPEMFile(certificatePath)
            guard let leaf = certs.first else {
                throw ConfigurationError(message: "no certificate found in \(certificatePath)")
            }
            expectedLeafDER = try leaf.toDERBytes()
        } catch let error as ConfigurationError {
            throw error
        } catch {
            throw ConfigurationError(message: "cannot read certificate at \(certificatePath): \(error)")
        }
        var tlsConfiguration = TLSConfiguration.makeClientConfiguration()
        // Use a custom verification callback that pins directly to the configured leaf certificate DER bytes
        // so both self-signed leaf certificates (CA=false) and CA-signed certificates are verified accurately.
        tlsConfiguration.certificateVerification = .none
        let sslContext: NIOSSLContext
        do {
            sslContext = try NIOSSLContext(configuration: tlsConfiguration)
        } catch {
            throw ConfigurationError(
                message: "cannot build TLS probe context for \(certificatePath): \(error)")
        }
        let verifyCertificate: @Sendable ([NIOSSLCertificate], EventLoopPromise<NIOSSLVerificationResult>) -> Void = {
            peerCertificates, promise in
            guard let peerLeaf = peerCertificates.first,
                let peerDER = try? peerLeaf.toDERBytes(),
                peerDER == expectedLeafDER
            else {
                promise.succeed(.failed)
                return
            }
            promise.succeed(.certificateVerified)
        }
        return try runProbe(
            targetDescription: "HTTPS listener \(host):\(port) \(endpoint)",
            timeoutSeconds: timeoutSeconds,
            connect: { bootstrap in bootstrap.connect(host: host, port: port) },
            tlsConfiguration: (sslContext, verifyCertificate),
            hostHeader: "localhost",
            endpoint: endpoint)
    }

    /// Probes a plain HTTP listener over TCP, sending `GET <endpoint>` without an API key, and returns its HTTP status code.
    public static func probePlainHTTP(
        host: String, port: Int, endpoint: String = "/health", timeoutSeconds: Int64 = 15
    ) throws -> Int {
        try runProbe(
            targetDescription: "HTTP listener \(host):\(port) \(endpoint)",
            timeoutSeconds: timeoutSeconds,
            connect: { bootstrap in bootstrap.connect(host: host, port: port) },
            tlsConfiguration: nil,
            hostHeader: "localhost",
            endpoint: endpoint)
    }

    /// Chooses a concrete loopback or explicit IP address to connect to for a listener setting value.
    public static func probeHost(for configuredAddress: String, resolvedAddresses: [String]) -> String {
        if NetworkAddressResolver.isFixedIPAddress(configuredAddress) {
            return configuredAddress
        }
        if resolvedAddresses.contains("127.0.0.1") || resolvedAddresses.contains("0.0.0.0") {
            return "127.0.0.1"
        }
        if resolvedAddresses.contains("::1") || resolvedAddresses.contains("::") {
            return "::1"
        }
        return resolvedAddresses.first ?? "127.0.0.1"
    }

    /// Executes one HTTP/1.1 `GET` request over SwiftNIO with an optional client TLS handler and returns its HTTP status code.
    private static func runProbe(
        targetDescription: String,
        timeoutSeconds: Int64,
        connect: (ClientBootstrap) -> EventLoopFuture<Channel>,
        tlsConfiguration: (
            context: NIOSSLContext,
            verify: @Sendable ([NIOSSLCertificate], EventLoopPromise<NIOSSLVerificationResult>) -> Void
        )?,
        hostHeader: String,
        endpoint: String
    ) throws -> Int {
        let group = MultiThreadedEventLoopGroup(numberOfThreads: 1)
        defer { try? group.syncShutdownGracefully() }
        let eventLoop = group.next()
        let statusPromise = eventLoop.makePromise(of: Int.self)
        let deadlineTask = eventLoop.scheduleTask(in: .seconds(timeoutSeconds)) {
            statusPromise.fail(ConfigurationError(message: "timed out probing \(targetDescription)"))
        }
        defer { deadlineTask.cancel() }

        let bootstrap = ClientBootstrap(group: eventLoop)
            .connectTimeout(.seconds(timeoutSeconds))
            .channelInitializer { channel in
                channel.eventLoop.makeCompletedFuture {
                    if let tls = tlsConfiguration {
                        try channel.pipeline.syncOperations.addHandler(
                            NIOSSLClientHandler(
                                context: tls.context, serverHostname: nil,
                                customVerificationCallback: tls.verify))
                    }
                    try channel.pipeline.syncOperations.addHTTPClientHandlers()
                    try channel.pipeline.syncOperations.addHandler(StatusCaptureHandler(promise: statusPromise))
                }
            }

        let channel: Channel
        do {
            channel = try connect(bootstrap).wait()
        } catch {
            throw ConfigurationError(message: "probe failed to connect to \(targetDescription): \(error)")
        }
        defer { try? channel.close().wait() }

        var head = HTTPRequestHead(version: .http1_1, method: .GET, uri: endpoint)
        head.headers.add(name: "Host", value: hostHeader)
        head.headers.add(name: "Connection", value: "close")
        channel.write(HTTPClientRequestPart.head(head), promise: nil)
        channel.writeAndFlush(HTTPClientRequestPart.end(nil), promise: nil)
        do {
            return try statusPromise.futureResult.wait()
        } catch let error as ConfigurationError {
            throw error
        } catch {
            throw ConfigurationError(message: "probe failed on \(targetDescription): \(error)")
        }
    }
}
