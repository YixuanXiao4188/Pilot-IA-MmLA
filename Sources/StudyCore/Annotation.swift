import Foundation

public enum AnnotationError: LocalizedError {
    case invalidRange
    case selectionTooLong
    case emptyLabel
    case invalidRecordingDuration
    case outsideRecording
    case duplicateIdentifier

    public var errorDescription: String? {
        switch self {
        case .invalidRange: return "Choose a valid interval with its end after its start."
        case .selectionTooLong: return "Each selection can be at most 10 seconds long."
        case .emptyLabel: return "Choose a label or enter your own wording."
        case .invalidRecordingDuration: return "This recording has an invalid duration. Keep the files and contact the researcher."
        case .outsideRecording: return "An annotation extends outside its recording. Keep the files and contact the researcher."
        case .duplicateIdentifier: return "Two annotations have the same identifier. Keep the files and contact the researcher."
        }
    }
}

/// A half-open interval on the original recording timeline: [start, end).
public struct TimeRange: Codable, Equatable, Sendable {
    public let start: Double
    public let end: Double
    public var duration: Double { end - start }

    public init(start: Double, end: Double) throws {
        guard start.isFinite, end.isFinite, start >= 0, end > start else {
            throw AnnotationError.invalidRange
        }
        self.start = start
        self.end = end
    }

    private enum CodingKeys: String, CodingKey { case start, end }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            start: container.decode(Double.self, forKey: .start),
            end: container.decode(Double.self, forKey: .end)
        )
    }
}

public struct AnnotationInterval: Codable, Equatable, Identifiable, Sendable {
    public static let maximumDuration: Double = 10

    public let id: UUID
    public let start: Double
    public let end: Double
    /// Stable category identifier. Custom labels should receive their own ID; this
    /// layer never guesses whether differently worded labels mean the same thing.
    public let labelID: String
    public let labelText: String
    public let isUncertain: Bool
    public let createdAt: Date
    public var duration: Double { end - start }

    public init(
        id: UUID = UUID(),
        start: Double,
        end: Double,
        labelID: String,
        labelText: String,
        isUncertain: Bool = false,
        createdAt: Date = Date()
    ) throws {
        _ = try TimeRange(start: start, end: end)
        guard end - start <= Self.maximumDuration + 0.000_000_001 else {
            throw AnnotationError.selectionTooLong
        }
        guard !labelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !labelText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw AnnotationError.emptyLabel
        }
        self.id = id
        self.start = start
        self.end = end
        self.labelID = labelID
        self.labelText = labelText
        self.isUncertain = isUncertain
        self.createdAt = createdAt
    }

    private enum CodingKeys: String, CodingKey {
        case id, start, end, labelID, labelText, isUncertain, createdAt
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            id: container.decode(UUID.self, forKey: .id),
            start: container.decode(Double.self, forKey: .start),
            end: container.decode(Double.self, forKey: .end),
            labelID: container.decode(String.self, forKey: .labelID),
            labelText: container.decode(String.self, forKey: .labelText),
            isUncertain: container.decode(Bool.self, forKey: .isUncertain),
            createdAt: container.decode(Date.self, forKey: .createdAt)
        )
    }

    fileprivate init(derivedFrom source: AnnotationInterval, start: Double) {
        id = source.id
        self.start = start
        end = source.end
        labelID = source.labelID
        labelText = source.labelText
        isUncertain = source.isUncertain
        createdAt = source.createdAt
    }
}

public struct AnnotationCoverage: Codable, Equatable, Sendable {
    public let eligibleSeconds: Double
    public let coveredSeconds: Double
    public let substantiveSeconds: Double
    /// Covered time with no overlapping substantive label. Mixed known/uncertain
    /// intervals are counted as substantive if any substantive label is present.
    public let uncertainOnlySeconds: Double

    public var fraction: Double {
        eligibleSeconds > 0 ? min(1, coveredSeconds / eligibleSeconds) : 0
    }

    public var substantiveFraction: Double {
        eligibleSeconds > 0 ? min(1, substantiveSeconds / eligibleSeconds) : 0
    }

    public func meetsTarget(_ target: Double = 0.8) -> Bool {
        target.isFinite && (0...1).contains(target) && eligibleSeconds > 0 && fraction + 0.000_000_001 >= target
    }
}

/// The same boundary validation is used for new edits, undo snapshots, restored
/// sessions, and decoded recordings. Invalid restored data must not earn coverage.
public enum AnnotationValidator {
    public static func validate(_ intervals: [AnnotationInterval], recordingDuration: Double) throws {
        guard recordingDuration.isFinite, recordingDuration > 0 else {
            throw AnnotationError.invalidRecordingDuration
        }
        var identifiers: Set<UUID> = []
        for interval in intervals {
            guard interval.start >= 0, interval.end <= recordingDuration else {
                throw AnnotationError.outsideRecording
            }
            guard identifiers.insert(interval.id).inserted else {
                throw AnnotationError.duplicateIdentifier
            }
        }
    }

    public static func normalize(_ intervals: [AnnotationInterval], recordingDuration: Double) throws -> [AnnotationInterval] {
        try validate(intervals, recordingDuration: recordingDuration)
        return AnnotationNormalizer.normalize(intervals)
    }
}

/// Independent media timelines must remain independent when computing a cohort-
/// or session-level percentage. Sum unique covered seconds in each recording;
/// never shift unchecked annotations into the next recording's timeline.
public struct RecordingAnnotations: Codable, Equatable, Sendable {
    public let duration: Double
    public let annotations: [AnnotationInterval]

    public init(duration: Double, annotations: [AnnotationInterval]) throws {
        try AnnotationValidator.validate(annotations, recordingDuration: duration)
        self.duration = duration
        self.annotations = annotations
    }

    private enum CodingKeys: String, CodingKey { case duration, annotations }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            duration: container.decode(Double.self, forKey: .duration),
            annotations: container.decode([AnnotationInterval].self, forKey: .annotations)
        )
    }
}

public enum AnnotationNormalizer {
    /// Earlier timeline start wins for same-label overlap. Creation time breaks
    /// equal-start ties. Adjacent quotes stay separate; distinct labels may overlap.
    /// Keep the original submitted intervals separately for an annotation edit log.
    public static func normalize(_ intervals: [AnnotationInterval]) -> [AnnotationInterval] {
        let ordered = intervals.sorted {
            if $0.start != $1.start { return $0.start < $1.start }
            if $0.createdAt != $1.createdAt { return $0.createdAt < $1.createdAt }
            return $0.id.uuidString < $1.id.uuidString
        }
        var coveredThrough: [String: Double] = [:]
        var result: [AnnotationInterval] = []
        for interval in ordered {
            let start = max(interval.start, coveredThrough[interval.labelID] ?? interval.start)
            guard start < interval.end else { continue }
            result.append(AnnotationInterval(derivedFrom: interval, start: start))
            coveredThrough[interval.labelID] = interval.end
        }
        return result.sorted {
            if $0.start != $1.start { return $0.start < $1.start }
            if $0.createdAt != $1.createdAt { return $0.createdAt < $1.createdAt }
            return $0.id.uuidString < $1.id.uuidString
        }
    }

    public static func coverage(ofRecordings recordings: [RecordingAnnotations]) -> AnnotationCoverage {
        var eligible = 0.0, covered = 0.0, substantive = 0.0
        for recording in recordings {
            // RecordingAnnotations validates the duration before construction.
            let range = try! TimeRange(start: 0, end: recording.duration)
            let value = coverage(of: recording.annotations, within: [range])
            eligible += value.eligibleSeconds
            covered += value.coveredSeconds
            substantive += value.substantiveSeconds
        }
        return AnnotationCoverage(
            eligibleSeconds: eligible,
            coveredSeconds: covered,
            substantiveSeconds: substantive,
            uncertainOnlySeconds: max(0, covered - substantive)
        )
    }

    /// Coverage is the union of selected time intersected with eligible answer
    /// ranges. Pauses inside eligible answers count; prompt/setup/review ranges
    /// should not be included by the caller. Overlap never inflates coverage.
    public static func coverage(
        of annotations: [AnnotationInterval],
        within eligibleRanges: [TimeRange]
    ) -> AnnotationCoverage {
        let eligible = union(eligibleRanges.map { ($0.start, $0.end) })
        let total = duration(eligible)
        func clipped(_ selected: [AnnotationInterval]) -> [(Double, Double)] {
            var ranges: [(Double, Double)] = []
            for interval in selected {
                for answer in eligible {
                    let start = max(interval.start, answer.0)
                    let end = min(interval.end, answer.1)
                    if start < end { ranges.append((start, end)) }
                }
            }
            return union(ranges)
        }
        let covered = duration(clipped(annotations))
        let substantive = duration(clipped(annotations.filter { !$0.isUncertain }))
        return AnnotationCoverage(
            eligibleSeconds: total,
            coveredSeconds: covered,
            substantiveSeconds: substantive,
            uncertainOnlySeconds: max(0, covered - substantive)
        )
    }

    private static func duration(_ ranges: [(Double, Double)]) -> Double {
        ranges.reduce(0) { $0 + $1.1 - $1.0 }
    }

    private static func union(_ ranges: [(Double, Double)]) -> [(Double, Double)] {
        let sorted = ranges.sorted {
            $0.0 == $1.0 ? $0.1 < $1.1 : $0.0 < $1.0
        }
        var result: [(Double, Double)] = []
        for range in sorted {
            if let last = result.last, range.0 <= last.1 {
                result[result.count - 1] = (last.0, max(last.1, range.1))
            } else {
                result.append(range)
            }
        }
        return result
    }
}
