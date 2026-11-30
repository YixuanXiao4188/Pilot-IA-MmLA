import CryptoKit
import Foundation

public struct ExportFileRecord: Codable, Equatable, Sendable {
    public let sha256: String
    public let size: Int64
}

public struct ExportManifest: Codable, Equatable, Sendable {
    public let format: String
    public let participantID: UUID
    public let exportedAt: String
    public let metadata: [String: String]
    public let files: [String: ExportFileRecord]

    private enum CodingKeys: String, CodingKey {
        case format, participantID = "participant_id", exportedAt = "exported_at", metadata, files
    }
}

public struct SessionExportResult: Sendable {
    public let archiveURL: URL
    public let manifest: ExportManifest
}

public enum SessionExportError: LocalizedError {
    case invalidSource
    case outputInsideSource
    case unsafeEntry(String)
    case changedDuringSnapshot(String)
    case unavailableEnumerator
    case missingSessionDocument
    case archiveMembersDiffer
    case toolFailed(String)

    public var errorDescription: String? {
        switch self {
        case .invalidSource: return "The saved session folder is missing, invalid, or a symbolic link."
        case .outputInsideSource: return "The export destination must be outside the saved session folder."
        case .unsafeEntry(let name): return "The session contains an unsupported file or symbolic link: \(name). Original files were kept."
        case .changedDuringSnapshot(let name): return "A session file changed during export: \(name). Stop recording and editing, then retry."
        case .unavailableEnumerator: return "The saved session folder could not be read."
        case .missingSessionDocument: return "The session document is missing. Original files were kept; contact the researcher before exporting."
        case .archiveMembersDiffer: return "The archive contents do not match the export manifest. Original files were kept."
        case .toolFailed(let detail): return "The export archive could not be completed: \(detail)"
        }
    }
}

/// Builds an immutable private snapshot without modifying the original session.
/// Callers must stop capture and disable edits while taking the snapshot. This
/// rejects symlinks and hidden entries, writes a new manifest inside the snapshot,
/// validates ZIP integrity and member names, then atomically publishes the ZIP.
public enum SessionExporter {
    public static func export(
        sessionDirectory: URL,
        exportsDirectory: URL,
        participantID: UUID,
        metadata: [String: String] = [:]
    ) throws -> SessionExportResult {
        let manager = FileManager.default
        let requestedSource = sessionDirectory.standardizedFileURL
        let sourceValues = try requestedSource.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard sourceValues.isDirectory == true, sourceValues.isSymbolicLink != true else {
            throw SessionExportError.invalidSource
        }
        // Foundation's enumerator canonicalizes /var to /private/var. Resolve
        // benign ancestor aliases before calculating archive-relative paths.
        let source = requestedSource.resolvingSymlinksInPath()
        let output = exportsDirectory.standardizedFileURL.resolvingSymlinksInPath()
        let resolvedSource = source.path
        let resolvedOutput = output.path
        guard resolvedOutput != resolvedSource, !resolvedOutput.hasPrefix(resolvedSource + "/") else {
            throw SessionExportError.outputInsideSource
        }
        try manager.createDirectory(at: output, withIntermediateDirectories: true)

        let token = UUID().uuidString
        let staging = output.appendingPathComponent(".export-\(token)", isDirectory: true)
        let rootName = participantID.uuidString
        let snapshot = staging.appendingPathComponent(rootName, isDirectory: true)
        let partial = staging.appendingPathComponent("archive.partial.zip")
        try manager.createDirectory(at: snapshot, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: staging) }

        let keys: Set<URLResourceKey> = [.isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey, .contentModificationDateKey]
        var enumerationError: Error?
        guard let enumerator = manager.enumerator(
            at: source, includingPropertiesForKeys: Array(keys), options: [.skipsHiddenFiles],
            errorHandler: { _, error in enumerationError = error; return false }
        ) else { throw SessionExportError.unavailableEnumerator }

        var files: [String: ExportFileRecord] = [:]
        for case let file as URL in enumerator {
            let values = try file.resourceValues(forKeys: keys)
            // The enumerator may emit /private/var while Foundation resolves the
            // root to /var. Resolve the parent consistently but NOT the entry
            // itself, so symbolic links are detected rather than followed.
            let identified = file.deletingLastPathComponent().resolvingSymlinksInPath()
                .appendingPathComponent(file.lastPathComponent)
            let relative = String(identified.path.dropFirst(source.path.count + 1))
            guard identified.path.hasPrefix(source.path + "/"), safeRelativePath(relative), values.isSymbolicLink != true else {
                throw SessionExportError.unsafeEntry(relative)
            }
            if values.isDirectory == true { continue }
            guard values.isRegularFile == true else { throw SessionExportError.unsafeEntry(relative) }
            // A previous export must never become input to the next manifest.
            if relative == "manifest.json" { continue }
            let copy = snapshot.appendingPathComponent(relative)
            try manager.createDirectory(at: copy.deletingLastPathComponent(), withIntermediateDirectories: true)
            try manager.copyItem(at: file, to: copy)
            let after = try file.resourceValues(forKeys: keys)
            guard values.fileSize == after.fileSize,
                  values.contentModificationDate == after.contentModificationDate else {
                throw SessionExportError.changedDuringSnapshot(relative)
            }
            files[relative] = try digest(copy)
        }
        if let enumerationError { throw enumerationError }
        guard files["session.json"] != nil else { throw SessionExportError.missingSessionDocument }

        let manifest = ExportManifest(
            format: "interview-pilot-export-v1",
            participantID: participantID,
            exportedAt: ISO8601DateFormatter().string(from: Date()),
            metadata: metadata,
            files: files
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: snapshot.appendingPathComponent("manifest.json"), options: .atomic)
        _ = try run("/usr/bin/ditto", ["-c", "-k", "--norsrc", "--noextattr", "--noqtn", "--keepParent", snapshot.path, partial.path])
        _ = try run("/usr/bin/unzip", ["-tqq", partial.path])
        let listing = try run("/usr/bin/zipinfo", ["-1", partial.path])
        guard let text = String(data: listing, encoding: .utf8) else { throw SessionExportError.archiveMembersDiffer }
        let entries = text.split(separator: "\n").map(String.init)
        let actual = entries.filter { !$0.hasSuffix("/") }
        let expected = Set(files.keys.map { rootName + "/" + $0 }).union([rootName + "/manifest.json"])
        guard actual.count == Set(actual).count, Set(actual) == expected,
              entries.allSatisfy({ $0 == rootName + "/" || $0.hasPrefix(rootName + "/") }) else {
            throw SessionExportError.archiveMembersDiffer
        }

        let destination = output.appendingPathComponent("InterviewPilot-\(participantID.uuidString)-\(token).zip")
        try manager.moveItem(at: partial, to: destination)
        return SessionExportResult(archiveURL: destination, manifest: manifest)
    }

    private static func safeRelativePath(_ path: String) -> Bool {
        guard !path.isEmpty, !path.hasPrefix("/"), !path.contains("\\"),
              !path.unicodeScalars.contains(where: { CharacterSet.controlCharacters.contains($0) }) else { return false }
        return path.split(separator: "/", omittingEmptySubsequences: false)
            .allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }

    private static func digest(_ file: URL) throws -> ExportFileRecord {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var hash = SHA256()
        var size: Int64 = 0
        while let data = try handle.read(upToCount: 1_048_576), !data.isEmpty {
            hash.update(data: data)
            size += Int64(data.count)
        }
        return ExportFileRecord(sha256: hash.finalize().map { String(format: "%02x", $0) }.joined(), size: size)
    }

    private static func run(_ executable: String, _ arguments: [String]) throws -> Data {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: executable)
        task.arguments = arguments
        let output = Pipe(), errors = Pipe()
        task.standardOutput = output
        task.standardError = errors
        try task.run()
        let result = output.fileHandleForReading.readDataToEndOfFile()
        let diagnostic = errors.fileHandleForReading.readDataToEndOfFile()
        task.waitUntilExit()
        guard task.terminationStatus == 0 else {
            let detail = String(data: diagnostic, encoding: .utf8) ?? "archive tool failed"
            throw SessionExportError.toolFailed(detail.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return result
    }
}
