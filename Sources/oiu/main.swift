import Darwin
import Foundation
import OIUCommands
import OIUConfig

let arguments = Array(CommandLine.arguments.dropFirst())
do {
    switch arguments.first {
    case "serve" where arguments.dropFirst() != ["--help"],
        "calibrate" where arguments.dropFirst() != ["--help"]:
        try execDaemon(arguments: arguments)
    case "install" where arguments.dropFirst() != ["--help"]:
        try LaunchAgent.install(arguments: Array(arguments.dropFirst()))
    case "uninstall" where arguments.count == 1:
        try LaunchAgent.uninstall()
    case "models" where arguments.dropFirst().first == "template" && !arguments.contains("--help"):
        exit(try await Commands.runModelsTemplate(Array(arguments.dropFirst(2))))
    case "_generate-docs":
        let root =
            arguments.dropFirst().first.map { URL(fileURLWithPath: $0) }
            ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        try Commands.generateDocs(in: root)
        exit(0)
    default:
        exit(try Commands.run(arguments))
    }
} catch {
    FileHandle.standardError.write(Data("oiu: \(error)\n".utf8))
    exit(1)
}

/// Replaces this lightweight CLI process with the sibling `oiud` daemon executable (which links MLX and Metal)
/// so `oiu serve` and `oiu calibrate` keep identical CLI ergonomics and signal semantics.
func execDaemon(arguments: [String]) throws -> Never {
    guard let executableURL = Bundle.main.executableURL?.resolvingSymlinksInPath() else {
        throw ConfigurationError(message: "cannot locate the oiu executable path")
    }
    let daemonURL = executableURL.deletingLastPathComponent().appending(path: "oiud")
    guard FileManager.default.isExecutableFile(atPath: daemonURL.path) else {
        throw ConfigurationError(
            message: "cannot find sibling oiud executable at \(daemonURL.path); rebuild with make build")
    }
    let argvStrings = [daemonURL.path] + arguments
    var cArgs: [UnsafeMutablePointer<CChar>?] = argvStrings.map { strdup($0) }
    cArgs.append(nil)
    execv(daemonURL.path, &cArgs)
    let errorText = String(cString: strerror(errno))
    for pointer in cArgs { free(pointer) }
    throw ConfigurationError(message: "failed to exec \(daemonURL.path): \(errorText)")
}
