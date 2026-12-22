import Foundation
import NIOConcurrencyHelpers
import NIOCore
import NIOHTTP1
import OIUConfig
import OIUProtocol

/// Sends HTTP response parts over a connection and closes the connection when a write stalls.
public protocol ResponseTransport: Sendable {
    /// Writes one HTTP response part to the connection.
    func write(_ part: HTTPServerResponsePart) async throws
    /// Ends the response and returns once every byte has left for the client.
    func finish() async throws
    /// Closes the underlying connection immediately.
    func close()
}

extension ResponseTransport {
    /// A transport that keeps nothing back only has to write the end part.
    public func finish() async throws {
        try await write(.end(nil))
    }
}

/// Real SwiftNIO transport backed by an outbound writer and its optional channel.
public struct NIOResponseTransport: ResponseTransport {
    let outbound: NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>
    let channel: (any Channel)?

    /// Writes `part` through the NIO outbound writer.
    public func write(_ part: HTTPServerResponsePart) async throws {
        try await outbound.write(part)
    }

    /// Ends the response and waits until the channel has written everything. The outbound writer returns
    /// as soon as the channel accepts a part, and closing a channel drops what it has not sent yet.
    /// So without this wait, the client would lose the end of a large response.
    public func finish() async throws {
        guard let channel else { return try await outbound.write(.end(nil)) }
        try await channel.writeAndFlush(HTTPServerResponsePart.end(nil))
    }

    /// Closes the underlying channel so any stalled write fails and the peer disconnects.
    public func close() {
        channel?.close(promise: nil)
    }
}

/// Writes the parts of one HTTP response. Several tasks write to a streaming
/// response (the generation and the keep-alive comments), and the actor keeps
/// their writes in order.
public actor ResponseWriter: ResponseSink {
    /// Default time a connection may go without making write progress before the daemon closes it.
    public static let defaultWriteTimeout: Duration = .seconds(60)

    /// Size of the pieces that a complete body is sent in.
    private static let bodyPieceBytes = 64 * 1024

    let transport: any ResponseTransport
    let writeTimeout: Duration
    let requestID: String?
    public private(set) var headSent = false
    public private(set) var lastStatus: Int?
    public private(set) var lastWrite: ContinuousClock.Instant = .now
    public private(set) var failed = false
    private let failureSignal: AsyncStream<Void>.Continuation
    /// Emits once and finishes as soon as a write fails or times out, so the request cancels at once.
    public nonisolated let failures: AsyncStream<Void>

    /// Creates a writer backed by a SwiftNIO outbound writer and optional channel.
    public init(
        outbound: NIOAsyncChannelOutboundWriter<HTTPServerResponsePart>,
        channel: (any Channel)? = nil,
        writeTimeout: Duration = ResponseWriter.defaultWriteTimeout,
        requestID: String? = nil
    ) {
        self.transport = NIOResponseTransport(outbound: outbound, channel: channel)
        self.writeTimeout = writeTimeout
        self.requestID = requestID
        let (stream, continuation) = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
        self.failures = stream
        self.failureSignal = continuation
    }

    /// Creates a writer backed by an explicit transport, used by tests to simulate stalled clients.
    public init(
        transport: any ResponseTransport, writeTimeout: Duration = ResponseWriter.defaultWriteTimeout,
        requestID: String? = nil
    ) {
        self.transport = transport
        self.writeTimeout = writeTimeout
        self.requestID = requestID
        let (stream, continuation) = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
        self.failures = stream
        self.failureSignal = continuation
    }

    deinit {
        failureSignal.finish()
    }

    /// Sends an interim HTTP 100 Continue response so clients sending `Expect: 100-continue`
    /// transmit the request body immediately without waiting for a client-side timeout.
    public func sendContinue() async {
        await write(.head(HTTPResponseHead(version: .http1_1, status: .continue)))
    }

    /// Sends the HTTP response status line and headers, always requesting Connection: close
    /// and attaching `X-Request-Id` when configured.
    public func head(status: Int, headers: [(String, String)]) async {
        var fields = HTTPHeaders(headers)
        fields.replaceOrAdd(name: "connection", value: "close")
        if let requestID {
            fields.replaceOrAdd(name: "x-request-id", value: requestID)
        }
        headSent = true
        lastStatus = status
        await write(.head(HTTPResponseHead(version: .http1_1, status: .init(statusCode: status), headers: fields)))
    }

    /// Sends one chunk of UTF-8 response body text.
    public func body(_ text: String) async {
        await write(.body(.byteBuffer(ByteBuffer(string: text))))
    }

    /// Finishes the HTTP response once the client has been sent all of it.
    public func end() async {
        await send { try await $0.finish() }
    }

    /// Sends a body that is complete, in pieces, so a slow client that still reads makes progress
    /// and does not run into the write timeout. Streamed parts must not use this, because another
    /// task could write between two pieces.
    private func completeBody(_ text: String) async {
        var remaining = ByteBuffer(string: text)
        while remaining.readableBytes > 0 {
            let length = min(remaining.readableBytes, Self.bodyPieceBytes)
            guard let piece = remaining.readSlice(length: length) else { return }
            await write(.body(.byteBuffer(piece)))
        }
    }

    /// A complete JSON response.
    public func json(status: Int, _ value: OrderedJSON, headers: [(String, String)] = []) async {
        let text = value.serialized
        await head(
            status: status,
            headers: headers + [("content-type", "application/json"), ("content-length", String(text.utf8.count))])
        await completeBody(text)
        await end()
    }

    /// Sends a complete non-JSON HTTP response with an explicit `Content-Type` and `Content-Length`.
    public func raw(status: Int, contentType: String, body text: String, headers: [(String, String)] = []) async {
        await head(
            status: status,
            headers: headers + [("content-type", contentType), ("content-length", String(text.utf8.count))])
        await completeBody(text)
        await end()
    }

    /// Sends only the HTTP head and `content-length` for a `HEAD` request matching a JSON payload.
    public func jsonHead(status: Int, _ value: OrderedJSON, headers: [(String, String)] = []) async {
        let text = value.serialized
        await head(
            status: status,
            headers: headers + [("content-type", "application/json"), ("content-length", String(text.utf8.count))])
        await end()
    }

    /// Sends an API error formatted for `format`, including Retry-After when present.
    public func error(_ error: APIError, format: APIFormat = .openAIChat) async {
        var headers: [(String, String)] = []
        if let retryAfter = error.retryAfter { headers.append(("retry-after", String(retryAfter))) }
        await json(status: error.status, error.json(for: format), headers: headers)
    }

    /// Writes one response part.
    private func write(_ part: HTTPServerResponsePart) async {
        await send { try await $0.write(part) }
    }

    /// Runs one transport write with a progress timeout so a stalled client cannot hold the GPU.
    private func send(_ operation: @Sendable (any ResponseTransport) async throws -> Void) async {
        guard !failed else { return }
        let transport = self.transport
        let timeout = self.writeTimeout
        let failureSignal = self.failureSignal
        let timedOut = NIOLockedValueBox(false)
        let watchdog = Task {
            try? await Task.sleep(for: timeout)
            guard !Task.isCancelled else { return }
            timedOut.withLockedValue { $0 = true }
            transport.close()
            failureSignal.yield()
            failureSignal.finish()
        }
        defer { watchdog.cancel() }
        do {
            try await operation(transport)
            lastWrite = .now
        } catch {
            // Either the client closed the connection or the write timeout closed it.
            failed = true
            if timedOut.withLockedValue({ $0 }) {
                log(
                    String(
                        format: "closed a stalled connection after %.1f s with no write progress",
                        timeout.secondsDouble))
            } else {
                transport.close()
            }
            failureSignal.yield()
            failureSignal.finish()
        }
    }
}
