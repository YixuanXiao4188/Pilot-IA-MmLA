import Foundation
import XCTest
@testable import StudyCore

final class AssignmentTests: XCTestCase {
    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("StudyCoreAssignmentTests-\(UUID().uuidString)")
    }

    override func tearDownWithError() throws {
        if FileManager.default.fileExists(atPath: directory.path) {
            try FileManager.default.removeItem(at: directory)
        }
    }

    func testRandomAssignmentSurvivesRelaunchAndConflictingRequestWithoutAnotherDraw() throws {
        var draws = 0
        let original = try AssignmentStore(directoryURL: directory).resolve(
            participantCode: " p-07 ", request: .randomize,
            coin: { draws += 1; return true }
        )
        XCTAssertEqual(draws, 1)
        XCTAssertEqual(original.condition, .assisted)
        XCTAssertEqual(original.source, .randomized)
        XCTAssertEqual(original.participantCode, "P-07")

        let relaunched = AssignmentStore(directoryURL: directory)
        let repeated = try relaunched.resolve(
            participantCode: "P-07", request: .randomize,
            coin: { draws += 1; return false }
        )
        let conflicting = try relaunched.resolve(
            participantCode: "p-07", request: .researcherAssigned(.unassisted),
            coin: { draws += 1; return false }
        )
        XCTAssertEqual(draws, 1)
        XCTAssertEqual(repeated, original)
        XCTAssertEqual(conflicting, original)
    }

    func testResearcherAssignmentNeverUsesCoinAndDistinctParticipantsRemainIndependent() throws {
        let store = AssignmentStore(directoryURL: directory)
        var draws = 0
        let assigned = try store.resolve(
            participantCode: "A", request: .researcherAssigned(.unassisted),
            coin: { draws += 1; return true }
        )
        let randomized = try store.resolve(
            participantCode: "B", request: .randomize,
            coin: { draws += 1; return false }
        )
        XCTAssertEqual(draws, 1)
        XCTAssertEqual(assigned.condition, .unassisted)
        XCTAssertEqual(assigned.source, .researcherAssigned)
        XCTAssertEqual(randomized.condition, .unassisted)
        XCTAssertNotEqual(assigned.participantID, randomized.participantID)
        XCTAssertEqual(try store.existingAssignment(participantCode: "A"), assigned)
    }

    func testCorruptStoreFailsClosedAndDoesNotDrawOrOverwriteEvidence() throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let original = Data("interrupted or corrupt JSON".utf8)
        let file = directory.appendingPathComponent("assignments.json")
        try original.write(to: file)
        var draws = 0
        XCTAssertThrowsError(try AssignmentStore(directoryURL: directory).resolve(
            participantCode: "P01", request: .randomize,
            coin: { draws += 1; return true }
        ))
        XCTAssertEqual(draws, 0)
        XCTAssertEqual(try Data(contentsOf: file), original)
    }

    func testInvalidParticipantCodeCannotCreateAssignment() throws {
        let store = AssignmentStore(directoryURL: directory)
        for code in ["", "   ", "../someone", "A/B", "ß", "ı", "ſ", String(repeating: "A", count: 65)] {
            XCTAssertThrowsError(try store.resolve(
                participantCode: code, request: .randomize,
                coin: { XCTFail("Invalid codes must not reach the draw"); return true }
            ))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.path))
    }

    func testUnsupportedSchemaAndDuplicateParticipantIdentityFailBeforeRandomization() throws {
        let store = AssignmentStore(directoryURL: directory)
        let first = try store.resolve(participantCode: "ONE", request: .researcherAssigned(.assisted))
        _ = try store.resolve(participantCode: "TWO", request: .researcherAssigned(.unassisted))
        let file = directory.appendingPathComponent("assignments.json")
        let original = try Data(contentsOf: file)
        var envelope = try XCTUnwrap(JSONSerialization.jsonObject(with: original) as? [String: Any])
        envelope["schemaVersion"] = 99
        try JSONSerialization.data(withJSONObject: envelope).write(to: file)
        XCTAssertThrowsError(try store.resolve(participantCode: "THREE", request: .randomize, coin: {
            XCTFail("Unsupported data must not draw a new condition")
            return true
        }))

        envelope = try XCTUnwrap(JSONSerialization.jsonObject(with: original) as? [String: Any])
        var participants = try XCTUnwrap(envelope["participants"] as? [String: [String: Any]])
        participants["TWO"]?["participantID"] = first.participantID.uuidString
        envelope["participants"] = participants
        try JSONSerialization.data(withJSONObject: envelope).write(to: file)
        XCTAssertThrowsError(try store.resolve(participantCode: "THREE", request: .randomize, coin: {
            XCTFail("Duplicate identities must not draw a new condition")
            return false
        }))
    }

    func testSeparateStoreInstancesCannotRaceToRerollOneParticipant() throws {
        let resultLock = NSLock()
        var assignments: [ParticipantAssignment] = []
        var errors: [Error] = []
        var draws = 0
        DispatchQueue.concurrentPerform(iterations: 12) { index in
            do {
                let assignment = try AssignmentStore(directoryURL: directory).resolve(
                    participantCode: "SAME-PARTICIPANT", request: .randomize, coin: {
                        resultLock.lock(); draws += 1; resultLock.unlock()
                        // Keep the first transaction open long enough to expose
                        // races between separate objects that only lock locally.
                        Thread.sleep(forTimeInterval: 0.01)
                        return index.isMultiple(of: 2)
                    }
                )
                resultLock.lock(); assignments.append(assignment); resultLock.unlock()
            } catch {
                resultLock.lock(); errors.append(error); resultLock.unlock()
            }
        }
        XCTAssertEqual(errors.count, 0)
        XCTAssertEqual(assignments.count, 12)
        XCTAssertEqual(draws, 1)
        let first = try XCTUnwrap(assignments.first)
        XCTAssertTrue(assignments.allSatisfy { $0 == first })
    }
}
