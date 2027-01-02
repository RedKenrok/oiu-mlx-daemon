import Foundation

/// The folder in which `hf download` and mlx-lm keep their models. oiu looks there when the settings name neither a model nor a directory.
public struct HuggingFaceCache: Equatable, Sendable {
    /// The environment variables that can move the cache, and the folder below the value of each. The first one that is set decides, as in the Hugging Face tools.
    private static let locations = [
        (variable: "HF_HUB_CACHE", subfolder: ""), (variable: "HUGGINGFACE_HUB_CACHE", subfolder: ""),
        (variable: "HF_HOME", subfolder: "hub"),
        (variable: "XDG_CACHE_HOME", subfolder: "huggingface/hub"),
    ]

    /// The path of the cache.
    public let path: String
    /// The environment variable that gave the path, or nil for the standard folder.
    public let variable: String?

    /// Finds the cache for a program that runs with the variables in `environment`. An empty value counts as not set.
    public init(environment: [String: String]) {
        for (variable, subfolder) in Self.locations {
            guard let value = environment[variable], !value.isEmpty else { continue }
            path = (Self.expand(value, environment, below: subfolder) as NSString).appendingPathComponent(subfolder)
            self.variable = variable
            return
        }
        path = Configuration.expand("~/.cache/huggingface/hub")
        variable = nil
    }

    /// The variables in `environment` that can move the cache, with absolute paths, so that they mean the same in a program that runs in another folder.
    public static func variables(in environment: [String: String]) -> [String: String] {
        locations.reduce(into: [:]) { result, location in
            guard let value = environment[location.variable], !value.isEmpty else { return }
            result[location.variable] = URL(fileURLWithPath: expand(value, environment, below: location.subfolder)).path
        }
    }

    /// Replaces `~`, `$NAME` and `${NAME}` in `value`, as the Hugging Face tools do. A variable that is not set stays as it is.
    private static func expand(_ value: String, _ environment: [String: String], below subfolder: String) -> String {
        let once = expand(value, environment)
        // The tools join a variable for a folder above the cache with the rest of the path, and expand the result again.
        return subfolder.isEmpty ? once : expand(once, environment)
    }

    /// Replaces them once.
    private static func expand(_ value: String, _ environment: [String: String]) -> String {
        Configuration.expand(value).replacing(/\$(?:([A-Za-z0-9_]+)|\{([^}]*)\})/) { match in
            environment[String(match.1 ?? match.2 ?? "")] ?? String(match.0)
        }
    }
}
