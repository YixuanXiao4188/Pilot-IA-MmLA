import Foundation
import XCTest
@testable import StudyCore

final class AnnotationTests: XCTestCase {
    private func annotation(
        _ start: Double, _ end: Double,
        label: String = "thinking", uncertain: Bool = false,
        createdAt: Date = Date(timeIntervalSince1970: 1)
    ) throws -> AnnotationInterval {
        try AnnotationInterval(
            start: start, end: end, labelID: label, labelText: label,
            isUncertain: uncertain, createdAt: createdAt
        )
    }

    func testSameLabelOverlapKeepsEarlierTimelineQuoteAndTrimsLaterQuote() throws {
        let earlier = try annotation(0, 10)
        let later = try annotation(8, 18)
        let contained = try annotation(2, 4)
        let result = AnnotationNormalizer.normalize([later, contained, earlier])
        XCTAssertEqual(result.count, 2)
        XCTAssertEqual(result[0], earlier)
        XCTAssertEqual(result[1].id, later.id)
        XCTAssertEqual(result[1].start, 10)
        XCTAssertEqual(result[1].end, 18)
        XCTAssertEqual(later.start, 8, "Raw submitted evidence remains unchanged")
        XCTAssertEqual(AnnotationNormalizer.normalize(result), result)
    }

    func testAdjacentQuotesStaySeparateAndDifferentLabelsCanOverlap() throws {
        let quotes = try [annotation(0, 10), annotation(10, 20), annotation(5, 15, label: "reading")]
        let result = AnnotationNormalizer.normalize(quotes)
        XCTAssertEqual(result.count, 3)
        XCTAssertEqual(result.filter { $0.labelID == "thinking" }.map(\.duration), [10, 10])
        XCTAssertEqual(result.first { $0.labelID == "reading" }?.start, 5)
    }

    func testEqualStartTiesKeepEarlierCreatedQuoteForOverlap() throws {
        let firstCreated = try annotation(0, 6, createdAt: Date(timeIntervalSince1970: 1))
        let laterCreated = try annotation(0, 10, createdAt: Date(timeIntervalSince1970: 2))
        let result = AnnotationNormalizer.normalize([laterCreated, firstCreated])
        XCTAssertEqual(result.map(\.id), [firstCreated.id, laterCreated.id])
        XCTAssertEqual(result.map(\.start), [0, 6])
        XCTAssertEqual(result.map(\.end), [6, 10])
    }

    func testCoverageCountsUniqueEligibleTimeAndSeparatesUncertainOnlyTime() throws {
        let quotes = try [
            annotation(0, 10),
            annotation(5, 15, label: "reading"),
            annotation(15, 20, label: "uncertain", uncertain: true),
            annotation(25, 30, label: "outside-answer"),
        ]
        // The overlapping answer ranges themselves must not inflate the denominator.
        let answers = try [TimeRange(start: 0, end: 12), TimeRange(start: 10, end: 20)]
        let coverage = AnnotationNormalizer.coverage(of: quotes, within: answers)
        XCTAssertEqual(coverage.eligibleSeconds, 20)
        XCTAssertEqual(coverage.coveredSeconds, 20)
        XCTAssertEqual(coverage.substantiveSeconds, 15)
        XCTAssertEqual(coverage.uncertainOnlySeconds, 5)
        XCTAssertEqual(coverage.fraction, 1)
        XCTAssertEqual(coverage.substantiveFraction, 0.75)
        XCTAssertTrue(coverage.meetsTarget())
    }

    func testCoverageExcludesPromptGapsAndDoesNotReachTargetByDuplicatingLabels() throws {
        let quotes = try [annotation(0, 10), annotation(0, 10, label: "other"), annotation(10, 20)]
        let answers = try [TimeRange(start: 0, end: 8), TimeRange(start: 22, end: 32)]
        let coverage = AnnotationNormalizer.coverage(of: quotes, within: answers)
        XCTAssertEqual(coverage.eligibleSeconds, 18)
        XCTAssertEqual(coverage.coveredSeconds, 8)
        XCTAssertFalse(coverage.meetsTarget())
        XCTAssertEqual(AnnotationNormalizer.coverage(of: quotes, within: []).fraction, 0)
        XCTAssertFalse(AnnotationNormalizer.coverage(of: [], within: []).meetsTarget())
    }

    func testValidationRejectsLongInvalidAndCorruptDecodedSelections() throws {
        XCTAssertNoThrow(try annotation(0, 10))
        XCTAssertThrowsError(try annotation(0, 10.01))
        XCTAssertThrowsError(try annotation(-1, 2))
        XCTAssertThrowsError(try annotation(4, 4))
        XCTAssertThrowsError(try annotation(.nan, 2))
        XCTAssertThrowsError(try annotation(0, .infinity))
        XCTAssertThrowsError(try annotation(0, 2, label: " "))

        let valid = try annotation(0, 10)
        let encoder = JSONEncoder()
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoder.encode(valid)) as? [String: Any])
        object["end"] = 50
        let corrupted = try JSONSerialization.data(withJSONObject: object)
        XCTAssertThrowsError(try JSONDecoder().decode(AnnotationInterval.self, from: corrupted))
    }

    func testNormalizationIsSortedAndIdempotentAfterConcurrentLabelClipping() throws {
        let quotes = try [annotation(0, 10), annotation(8, 18), annotation(9, 12, label: "reading")]
        let result = AnnotationNormalizer.normalize(quotes)
        XCTAssertEqual(result.map(\.start), [0, 9, 10])
        XCTAssertEqual(AnnotationNormalizer.normalize(result), result)
    }

    func testRestoredOrUndoSnapshotMustRespectRecordingBoundsAndUniqueIDs() throws {
        let quote = try annotation(0, 10)
        XCTAssertThrowsError(try AnnotationValidator.validate([quote], recordingDuration: 8))
        XCTAssertThrowsError(try AnnotationValidator.normalize([quote, quote], recordingDuration: 20))
        for duration in [0.0, -1, .nan, .infinity] {
            XCTAssertThrowsError(try RecordingAnnotations(duration: duration, annotations: []))
        }
        let normalized = try AnnotationValidator.normalize([annotation(0, 10), annotation(8, 18)], recordingDuration: 20)
        XCTAssertEqual(normalized.map(\.start), [0, 10])

        let snapshot = try RecordingAnnotations(duration: 10, annotations: [quote])
        var encoded = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(snapshot)) as? [String: Any])
        encoded["duration"] = 5
        XCTAssertThrowsError(try JSONDecoder().decode(RecordingAnnotations.self, from: JSONSerialization.data(withJSONObject: encoded)))
    }

    func testGlobalCoverageUsesIndependentTimelinesAndDurationWeighting() throws {
        let short = try RecordingAnnotations(duration: 10, annotations: [annotation(0, 10)])
        let long = try RecordingAnnotations(duration: 90, annotations: [annotation(0, 10), annotation(10, 20)])
        let coverage = AnnotationNormalizer.coverage(ofRecordings: [short, long])
        XCTAssertEqual(coverage.eligibleSeconds, 100)
        XCTAssertEqual(coverage.coveredSeconds, 30)
        XCTAssertEqual(coverage.fraction, 0.3)
        XCTAssertFalse(coverage.meetsTarget())
        XCTAssertThrowsError(try RecordingAnnotations(duration: 10, annotations: [annotation(8, 18)]), "A quote cannot spill into the following recording")
        XCTAssertEqual(AnnotationNormalizer.coverage(ofRecordings: []).eligibleSeconds, 0)
    }

    func testCoverageThresholdIsInclusiveButRejectsInvalidTargets() throws {
        let values = try (0..<8).map { try annotation(Double($0 * 10), Double(($0 + 1) * 10)) }
        let coverage = AnnotationNormalizer.coverage(of: values, within: [try TimeRange(start: 0, end: 100)])
        XCTAssertEqual(coverage.fraction, 0.8)
        XCTAssertTrue(coverage.meetsTarget())
        XCTAssertFalse(coverage.meetsTarget(0.81))
        XCTAssertFalse(coverage.meetsTarget(-1))
        XCTAssertFalse(coverage.meetsTarget(1.1))
        XCTAssertFalse(coverage.meetsTarget(.nan))
    }

    func testNormalizationPreservesUniqueCoverageAcrossDeterministicOverlapCases() throws {
        // Integer quarter-seconds avoid numeric tolerance hiding coverage errors.
        var state: UInt64 = 21
        func next() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            return state
        }
        let eligible = [try TimeRange(start: 0, end: 40)]
        for _ in 0..<80 {
            let quotes = try (0..<25).map { _ -> AnnotationInterval in
                let start = Double(next() % 100) / 4
                let duration = Double(1 + next() % 40) / 4
                let label = "label-\(next() % 4)"
                return try annotation(start, start + duration, label: label)
            }
            let normalized = AnnotationNormalizer.normalize(quotes)
            XCTAssertEqual(AnnotationNormalizer.normalize(normalized), normalized)
            XCTAssertTrue(normalized.allSatisfy { $0.duration > 0 && $0.duration <= 10 })
            XCTAssertEqual(
                AnnotationNormalizer.coverage(of: quotes, within: eligible).coveredSeconds,
                AnnotationNormalizer.coverage(of: normalized, within: eligible).coveredSeconds
            )
            for label in Set(quotes.map(\.labelID)) {
                let sameLabel = normalized.filter { $0.labelID == label }
                XCTAssertTrue(zip(sameLabel, sameLabel.dropFirst()).allSatisfy { $0.end <= $1.start })
            }
        }
    }
}
