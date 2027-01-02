import Darwin
import Foundation

/// What a models directory looked like at one moment. Two equal states mean that a new scan would find the same checkpoints.
///
/// The daemon compares it on every request, so it only looks at the dates of folders, at the dates and sizes of a few small files, and at `refs/main`. A file that arrives, leaves or is replaced by another changes the date of its folder. A program can also write into a file in its place, which only changes the file itself. The Hugging Face tools never do that, so only plain folders need the dates of files, and only of those that decide what the catalog says. The calls of the system are used directly, because those of Foundation take several times as long.
public struct ModelsDirectoryState: Equatable, Sendable {
    /// When a file or the contents of a folder changed last, with the precision of the file system, and its size.
    private struct Change: Equatable {
        var seconds: Int
        var nanoseconds: Int
        var size: Int64
    }

    /// The files of a plain folder from which the catalog takes the type, the limits, the template and the image size of the model.
    private static let watchedFiles = [
        "config.json", "chat_template.jinja", "tokenizer_config.json", "preprocessor_config.json",
        "processor_config.json", ChatTemplateLookup.compatibilityPath,
    ]

    /// The names in the directory. Its date would also change with a new dataset.
    private var names: Set<String> = []
    /// The last change of each folder and watched file, by path.
    private var changes: [String: Change] = [:]
    /// The commit in `refs/main`, by the name of the cache entry.
    private var commits: [String: String] = [:]

    /// Reads the state of `directory`. A folder that does not exist has an empty state.
    public init(directory: String) {
        for (name, _) in Self.contents(of: directory) where !ModelDiscovery.isDatasetOrSpace(name) {
            names.insert(name)
            let folder = "\(directory)/\(name)"
            guard CheckpointName(cacheEntry: name) != nil else {
                addCheckpoint(folder)
                for file in Self.watchedFiles { add("\(folder)/\(file)", type: S_IFREG) }
                continue
            }
            commits[name] = try? String(contentsOfFile: "\(folder)/refs/main", encoding: .utf8)
            // A file that is still downloading is only visible here.
            add("\(folder)/blobs")
            let snapshots = "\(folder)/snapshots"
            add(snapshots)
            for (commit, _) in Self.contents(of: snapshots) { addCheckpoint("\(snapshots)/\(commit)") }
        }
    }

    /// Adds a checkpoint and the folders in it. A file such as `optiq/mtp.safetensors` can arrive after the model is complete, and changes only the date of its own folder.
    private mutating func addCheckpoint(_ folder: String) {
        guard add(folder) else { return }
        for (name, isFolder) in Self.contents(of: folder) where isFolder { add("\(folder)/\(name)") }
    }

    /// Adds the last change of one folder, or of one file with `S_IFREG`, also behind a symbolic link. Returns false when `path` does not exist or has another type.
    @discardableResult
    private mutating func add(_ path: String, type: mode_t = S_IFDIR) -> Bool {
        var status = stat()
        guard stat(path, &status) == 0, status.st_mode & S_IFMT == type else { return false }
        changes[path] = Change(
            seconds: status.st_mtimespec.tv_sec, nanoseconds: status.st_mtimespec.tv_nsec, size: status.st_size)
        return true
    }

    /// The names of the visible items in `folder`, and whether each is a folder itself. It is empty when `folder` cannot be read.
    private static func contents(of folder: String) -> [(name: String, isFolder: Bool)] {
        guard let stream = opendir(folder) else { return [] }
        defer { closedir(stream) }
        var items: [(name: String, isFolder: Bool)] = []
        while let item = readdir(stream) {
            let name = withUnsafePointer(to: &item.pointee.d_name) { pointer in
                pointer.withMemoryRebound(to: CChar.self, capacity: Int(item.pointee.d_namlen) + 1) {
                    String(cString: $0)
                }
            }
            if !name.hasPrefix(".") { items.append((name, item.pointee.d_type == UInt8(DT_DIR))) }
        }
        return items
    }
}
