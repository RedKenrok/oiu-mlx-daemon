import Foundation
import MLXLMCommon

/// Recovery of well-formed calls to tools that the request did not declare.
extension Engine {
    /// Returns the call inside `rejected` when its only fault is that the request did not declare the tool, or `nil` for anything else.
    ///
    /// mlx-swift-lm rejects such a call. Passing its text on would make a client take it for the final answer and stop, while a client that gets the call can run it under another name or tell the model which tools exist. The argument values stay as the parser reads them without a schema, so formats without types, such as Qwen's XML, give strings.
    static func undeclaredToolCall(in rejected: RejectedToolCall) -> ToolCall? {
        guard rejected.reason == .undeclaredTool, !rejected.isPreviewTruncated, let name = rejected.toolName
        else { return nil }
        if rejected.format == .gptOSS {
            // Harmony names the tool in the frame header, so the text holds only the arguments.
            guard
                let arguments = try? JSONDecoder().decode(
                    [String: JSONValue].self, from: Data(rejected.rawTextPreview.utf8))
            else { return nil }
            return ToolCall(function: .init(name: name, arguments: arguments))
        }
        // The ATEM parser refuses a name without a declaration, so it gets one that says nothing about the arguments.
        let tools: [[String: any Sendable]]? = rejected.format == .atem ? [["name": name]] : nil
        guard let call = rejected.format.createParser().parse(content: rejected.rawTextPreview, tools: tools),
            call.function.name == name
        else { return nil }
        return call
    }
}
