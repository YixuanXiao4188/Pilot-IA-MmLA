import Foundation
import XCTest
@testable import StudyCore

final class SessionExporterTests: XCTestCase {
    private var directory: URL!
    private var source: URL { directory.appendingPathComponent("session") }
    private var output: URL { directory.appendingPathComponent("exports") }

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("StudyCoreExportTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: source.appendingPathComponent("recordings"), withIntermediateDirectories: true)
        try Data("{\"study\":\"synthetic export fixture\"}".utf8).write(to: source.appendingPathComponent("session.json"))
    }

    override func tearDownWithError() throws {
        if FileManager.default.fileExists(atPath: directory.path) { try FileManager.default.removeItem(at: directory) }
    }

    func testSnapshotExportDoesNotModifyOriginalsAndManifestMatchesPayload() throws {
        let participant = UUID()
        let bytes = Data((0..<4096).map { UInt8($0 % 256) })
        try bytes.write(to: source.appendingPathComponent("recordings/synthetic.mov"))
        let staleManifest = Data("a previous manifest must remain unchanged in the source".utf8)
        try staleManifest.write(to: source.appendingPathComponent("manifest.json"))
        try Data("not exported".utf8).write(to: source.appendingPathComponent(".DS_Store"))
        try FileManager.default.createDirectory(at: source.appendingPathComponent(".private"), withIntermediateDirectories: true)
        try Data("not exported either".utf8).write(to: source.appendingPathComponent(".private/notes.txt"))

        let result = try SessionExporter.export(sessionDirectory: source, exportsDirectory: output,
            participantID: participant, metadata: ["verification": "synthetic-fixture"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: result.archiveURL.path))
        XCTAssertEqual(result.manifest.participantID, participant)
        XCTAssertEqual(result.manifest.format, "interview-pilot-export-v1")
        XCTAssertEqual(result.manifest.metadata["verification"], "synthetic-fixture")
        XCTAssertEqual(Set(result.manifest.files.keys), Set(["session.json", "recordings/synthetic.mov"]))
        XCTAssertEqual(result.manifest.files["recordings/synthetic.mov"]?.size, Int64(bytes.count))
        XCTAssertEqual(result.manifest.files["recordings/synthetic.mov"]?.sha256.count, 64)
        XCTAssertEqual(try Data(contentsOf: source.appendingPathComponent("manifest.json")), staleManifest)
        XCTAssertEqual(try Data(contentsOf: source.appendingPathComponent("recordings/synthetic.mov")), bytes)

        let archivedManifest = try archiveMember(result.archiveURL, "\(participant.uuidString)/manifest.json")
        XCTAssertEqual(try JSONDecoder().decode(ExportManifest.self, from: archivedManifest), result.manifest)
        XCTAssertEqual(try archiveMember(result.archiveURL, "\(participant.uuidString)/recordings/synthetic.mov"), bytes)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: output.path).filter { $0.hasPrefix(".export-") }.count, 0)
    }

    func testRepeatedExportsUseDistinctNamesAndPreserveEarlierArchive() throws {
        let participant = UUID()
        let first = try SessionExporter.export(sessionDirectory: source, exportsDirectory: output, participantID: participant)
        let firstBytes = try Data(contentsOf: first.archiveURL)
        let second = try SessionExporter.export(sessionDirectory: source, exportsDirectory: output, participantID: participant)
        XCTAssertNotEqual(first.archiveURL, second.archiveURL)
        XCTAssertEqual(try Data(contentsOf: first.archiveURL), firstBytes)
        XCTAssertTrue(FileManager.default.fileExists(atPath: second.archiveURL.path))
    }

    func testSymlinkIsRejectedAndNoArchiveIsPublished() throws {
        let outside = directory.appendingPathComponent("outside.txt")
        try Data("must not be followed into export".utf8).write(to: outside)
        try FileManager.default.createSymbolicLink(at: source.appendingPathComponent("recordings/link.txt"), withDestinationURL: outside)
        do {
            _ = try SessionExporter.export(sessionDirectory: source, exportsDirectory: output, participantID: UUID())
            XCTFail("Symlink must not be exported")
        } catch SessionExportError.unsafeEntry(let name) {
            XCTAssertEqual(name, "recordings/link.txt")
        } catch { XCTFail("Unexpected failure for symlink check: \(error)") }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: output.path), [])
        XCTAssertEqual(try Data(contentsOf: outside), Data("must not be followed into export".utf8))
    }

    func testNestedOutputAndAmbiguousArchiveNamesAreRejected() throws {
        let nested = source.appendingPathComponent("Exports")
        do {
            _ = try SessionExporter.export(sessionDirectory: source, exportsDirectory: nested, participantID: UUID())
            XCTFail("Nested output must not be created")
        } catch SessionExportError.outputInsideSource {} catch { XCTFail("Unexpected nested-output failure: \(error)") }
        XCTAssertFalse(FileManager.default.fileExists(atPath: nested.path))
        try Data("unexpected".utf8).write(to: source.appendingPathComponent("bad\nname.txt"))
        do {
            _ = try SessionExporter.export(sessionDirectory: source, exportsDirectory: output, participantID: UUID())
            XCTFail("Control characters must not be allowed in archive names")
        } catch SessionExportError.unsafeEntry(let name) {
            XCTAssertEqual(name, "bad\nname.txt")
        } catch { XCTFail("Unexpected filename-validation failure: \(error)") }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: output.path), [])
    }

    func testMissingSessionDocumentCannotProduceSuccessfulEmptyExport() throws {
        try FileManager.default.removeItem(at: source.appendingPathComponent("session.json"))
        do {
            _ = try SessionExporter.export(sessionDirectory: source, exportsDirectory: output, participantID: UUID())
            XCTFail("An export must contain session.json")
        } catch SessionExportError.missingSessionDocument {} catch { XCTFail("Unexpected missing-session failure: \(error)") }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: output.path), [])
    }

    private func archiveMember(_ archive: URL, _ member: String) throws -> Data {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/bin/unzip")
        task.arguments = ["-p", archive.path, member]
        let pipe = Pipe()
        task.standardOutput = pipe
        try task.run()
        let result = pipe.fileHandleForReading.readDataToEndOfFile()
        task.waitUntilExit()
        guard task.terminationStatus == 0 else { throw NSError(domain: "SessionExporterTests", code: 1) }
        return result
    }
}
