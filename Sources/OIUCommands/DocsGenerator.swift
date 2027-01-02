import Foundation
import OIUConfig

/// Generated shell completions, `oiu(1)` man page, and settings reference table output for `Commands`.
extension Commands {
    /// Generates a standard `oiu(1)` roff man page from `Commands.help` and `SettingDescriptor.all`.
    public static func manPage() -> String {
        var lines: [String] = [
            #".\" Generated from Commands and SettingDescriptor; verified by OIUServerTests."#,
            #".TH OIU 1 "2026" "oiu" "User Commands""#,
            ".SH NAME",
            #"oiu \- local MLX model server for macOS"#,
            ".SH SYNOPSIS",
            ".B oiu",
            ".I COMMAND",
            "[OPTIONS]",
            ".SH DESCRIPTION",
            "oiu serves local MLX checkpoints on Apple silicon over a Unix socket and optional HTTPS or loopback HTTP listeners, using the OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages APIs.",
            ".SH COMMANDS",
        ]
        for name in help.keys.sorted() {
            let escaped = (help[name] ?? "").replacingOccurrences(of: "-", with: #"\-"#)
            lines.append(".TP")
            lines.append(".B \(name.replacingOccurrences(of: "-", with: #"\-"#))")
            lines.append(escaped)
        }
        for (title, group) in [("BASIC SETTINGS", SettingGroup.basic), ("TUNING SETTINGS", SettingGroup.tuning)] {
            lines.append(".SH \(title)")
            let entries = SettingDescriptor.all.filter {
                $0.group == group && !$0.scopes.isDisjoint(with: [.global, .tls, .http])
            }
            for descriptor in entries {
                let flagText = descriptor.flag.map { ", \\-\\-\($0.replacingOccurrences(of: "-", with: #"\-"#))" } ?? ""
                let defaultText = descriptor.defaultDisplay
                    .replacingOccurrences(of: "`", with: "")
                    .replacingOccurrences(of: "-", with: #"\-"#)
                let purposeText = descriptor.purpose.replacingOccurrences(of: "-", with: #"\-"#)
                lines.append(".TP")
                lines.append(".B \(descriptor.key)\(flagText)")
                lines.append("\(purposeText) Default: \(defaultText).")
            }
        }
        lines.append(contentsOf: [
            ".SH ENVIRONMENT",
            "Without model and models_directory, oiu looks for models in the Hugging Face cache. The first of these variables that is set and not empty gives its path. Otherwise the path is ~/.cache/huggingface/hub. oiu install saves the variables in the LaunchAgent, because launchd does not pass on those of the shell.",
            ".TP",
            ".B HF_HUB_CACHE",
            "The path of the cache.",
            ".TP",
            ".B HUGGINGFACE_HUB_CACHE",
            "The old name of HF_HUB_CACHE.",
            ".TP",
            ".B HF_HOME",
            "The folder that holds the cache as hub.",
            ".TP",
            ".B XDG_CACHE_HOME",
            "The folder that holds the cache as huggingface/hub.",
            ".SH FILES",
            ".TP",
            ".I ~/.cache/huggingface/hub",
            "The Hugging Face cache, where hf download puts models. oiu reads it and never writes to it.",
            ".TP",
            ".I ~/.config/oiu/config.toml",
            "Main configuration file.",
            ".TP",
            ".I ~/Library/Application Support/oiu/endpoint.json",
            "Versioned discovery file (mode 0600) listing active listener endpoints.",
            ".TP",
            ".I ~/Library/Caches/oiu",
            "Prompt caches, daemon state, and optional recorded requests.",
            ".SH SEE ALSO",
            "log(1), launchctl(1)",
        ])
        return lines.joined(separator: "\n") + "\n"
    }

    /// Writes generated shell completions, the `man/oiu.1` man page, and the generated settings
    /// section of `docs/reference/configuration.md` inside `root`.
    public static func generateDocs(in root: URL) throws {
        try Data((zshCompletion() + "\n").utf8).write(
            to: root.appending(path: "completions/_oiu"), options: .atomic)
        try Data((bashCompletion() + "\n").utf8).write(
            to: root.appending(path: "completions/oiu.bash"), options: .atomic)
        let manDirectory = root.appending(path: "man")
        try FileManager.default.createDirectory(at: manDirectory, withIntermediateDirectories: true)
        try Data(manPage().utf8).write(
            to: manDirectory.appending(path: "oiu.1"), options: .atomic)

        let configDocURL = root.appending(path: "docs/reference/configuration.md")
        let doc = try String(contentsOf: configDocURL, encoding: .utf8)
        let beginMarker = "<!-- BEGIN GENERATED SETTINGS -->"
        let endMarker = "<!-- END GENERATED SETTINGS -->"
        guard let beginRange = doc.range(of: beginMarker),
            let endRange = doc.range(of: endMarker),
            beginRange.upperBound <= endRange.lowerBound
        else {
            throw ConfigurationError(
                message: "docs/reference/configuration.md is missing \(beginMarker) / \(endMarker) markers")
        }
        let generated = "\n" + SettingDescriptor.markdownSettingsTable() + "\n"
        var updated = doc
        updated.replaceSubrange(beginRange.upperBound..<endRange.lowerBound, with: generated)
        try Data(updated.utf8).write(to: configDocURL, options: .atomic)
    }

    /// Generates a zsh completion script from the registered commands and flags.
    static func zshCompletion() -> String {
        let commands = help.keys.filter { !$0.hasPrefix("-") }.sorted()
        let flags = (["config"] + Configuration.knownFlagKeys.sorted()).map {
            "--" + $0.replacingOccurrences(of: "_", with: "-")
        }
        let commandEntries = commands.map { name in
            let summary = (help[name] ?? name).replacingOccurrences(of: "'", with: "'\\''")
            return "        '\(name):\(summary)'"
        }.joined(separator: "\n")
        let flagList = flags.joined(separator: " ")
        return """
            #compdef oiu
            # Generated from Commands and Configuration; verified by OIUCoreTests.

            _oiu() {
                local -a commands
                commands=(
            \(commandEntries)
                )
                if (( CURRENT == 2 )); then
                    _describe 'command' commands
                    return
                fi
                case "$words[2]" in
                    serve|install)
                        compadd -- \(flagList)
                        ;;
                    unload)
                        compadd -- --timeout --weights-only --if-idle --config --json
                        ;;
                    load)
                        compadd -- --config --json
                        ;;
                    bench)
                        compadd -- --prompt-tokens --output-tokens --runs --config --json
                        ;;
                    status)
                        compadd -- --watch --interval --config --json
                        ;;
                esac
            }

            _oiu "$@"
            """
    }

    /// Generates a bash completion script from the registered commands and flags.
    static func bashCompletion() -> String {
        let commands = help.keys.filter { !$0.hasPrefix("-") }.sorted().joined(separator: " ")
        let flags = (["config"] + Configuration.knownFlagKeys.sorted()).map {
            "--" + $0.replacingOccurrences(of: "_", with: "-")
        }.joined(separator: " ")
        return """
            # Generated from Commands and Configuration; verified by OIUCoreTests.

            _oiu() {
                local cur prev
                cur="${COMP_WORDS[COMP_CWORD]}"
                if [[ ${COMP_CWORD} -eq 1 ]]; then
                    COMPREPLY=( $(compgen -W "\(commands) --version --help" -- "${cur}") )
                    return
                fi
                case "${COMP_WORDS[1]}" in
                    serve|install)
                        COMPREPLY=( $(compgen -W "\(flags)" -- "${cur}") )
                        ;;
                    unload)
                        COMPREPLY=( $(compgen -W "--timeout --weights-only --if-idle --config --json" -- "${cur}") )
                        ;;
                    load)
                        COMPREPLY=( $(compgen -W "--config --json" -- "${cur}") )
                        ;;
                    bench)
                        COMPREPLY=( $(compgen -W "--prompt-tokens --output-tokens --runs --config --json" -- "${cur}") )
                        ;;
                    status)
                        COMPREPLY=( $(compgen -W "--watch --interval --config --json" -- "${cur}") )
                        ;;
                esac
            }

            complete -F _oiu oiu
            """
    }
}
