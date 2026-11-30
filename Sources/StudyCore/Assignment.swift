import Foundation
import Darwin

public enum StudyCondition: String, Codable, CaseIterable, Sendable {
    case assisted
    case unassisted

    public var title: String {
        switch self {
        case .assisted: return "Use Cluely"
        case .unassisted: return "Answer without assistance"
        }
    }
}

public enum AssignmentSource: String, Codable, Sendable {
    case researcherAssigned
    case randomized
}

public enum AssignmentRequest: Sendable {
    case researcherAssigned(StudyCondition)
    case randomize
}

public struct ParticipantAssignment: Codable, Equatable, Identifiable, Sendable {
    public let participantID: UUID
    public let participantCode: String
    public let condition: StudyCondition
    public let source: AssignmentSource
    public let assignedAt: Date

    public var id: UUID { participantID }

    public init(
        participantID: UUID = UUID(),
        participantCode: String,
        condition: StudyCondition,
        source: AssignmentSource,
        assignedAt: Date = Date()
    ) {
        self.participantID = participantID
        self.participantCode = participantCode
        self.condition = condition
        self.source = source
        self.assignedAt = assignedAt
    }
}

public enum AssignmentStoreError: LocalizedError {
    case invalidParticipantCode
    case unsupportedSchema(Int)
    case inconsistentRecord

    public var errorDescription: String? {
        switch self {
        case .invalidParticipantCode:
            return "Use a study code of 1–64 A–Z letters, numbers, hyphens, or underscores."
        case .unsupportedSchema(let version):
            return "This assignment file uses an unsupported format (version \(version))."
        case .inconsistentRecord:
            return "The saved assignment is inconsistent. Keep the file and contact the researcher; a new condition has not been drawn."
        }
    }
}

/// Local persistence shared by app instances on this Mac. Every resolve reads disk
/// under an OS file lock before considering a new draw. A corrupt/unreadable store
/// is an error, never a reason to rerandomize.
/// Atomic file replacement protects the previous complete JSON from partial writes;
/// this is not a claim of power-loss durability or coordination across Macs.
public final class AssignmentStore {
    private struct Envelope: Codable {
        let schemaVersion: Int
        var participants: [String: ParticipantAssignment]
    }

    private let directoryURL: URL
    private let fileURL: URL
    private let lock = NSLock()

    public init(directoryURL: URL) {
        self.directoryURL = directoryURL
        self.fileURL = directoryURL.appendingPathComponent("assignments.json")
    }

    public static func canonicalParticipantCode(_ value: String) throws -> String {
        let code = value.trimmingCharacters(in: .whitespacesAndNewlines)
        // Validate before case folding: Unicode letters such as ß otherwise
        // uppercase to an ASCII code and could select somebody else's record.
        let permitted = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
        guard !code.isEmpty, code.count <= 64,
              code.unicodeScalars.allSatisfy({ permitted.contains($0) }) else {
            throw AssignmentStoreError.invalidParticipantCode
        }
        return code.uppercased()
    }

    public func existingAssignment(participantCode: String) throws -> ParticipantAssignment? {
        lock.lock()
        defer { lock.unlock() }
        let code = try Self.canonicalParticipantCode(participantCode)
        return try withFileLock { try read().participants[code] }
    }

    /// `true` from coin means assisted. Production's Bool.random() is an independent
    /// 50/50 draw; it does not guarantee exact balance across a finite cohort.
    @discardableResult
    public func resolve(
        participantCode: String,
        request: AssignmentRequest,
        coin: () -> Bool = { Bool.random() }
    ) throws -> ParticipantAssignment {
        lock.lock()
        defer { lock.unlock() }
        let code = try Self.canonicalParticipantCode(participantCode)
        return try withFileLock {
            var envelope = try read()
            if let saved = envelope.participants[code] { return saved }

            let condition: StudyCondition
            let source: AssignmentSource
            switch request {
            case .researcherAssigned(let assigned):
                condition = assigned
                source = .researcherAssigned
            case .randomize:
                condition = coin() ? .assisted : .unassisted
                source = .randomized
            }
            let assignment = ParticipantAssignment(
                participantCode: code,
                condition: condition,
                source: source
            )
            envelope.participants[code] = assignment
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(envelope).write(to: fileURL, options: .atomic)
            return assignment
        }
    }

    private func withFileLock<T>(_ operation: () throws -> T) throws -> T {
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
        let lockURL = directoryURL.appendingPathComponent(".assignments.lock")
        // O_EXLOCK acquires a BSD advisory lock as part of open(), including
        // between independently opened descriptors in the same process.
        let descriptor = Darwin.open(lockURL.path, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_EXLOCK, mode_t(0o600))
        guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        defer { Darwin.close(descriptor) }
        return try operation()
    }

    private func read() throws -> Envelope {
        let data: Data
        do {
            data = try Data(contentsOf: fileURL)
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            return Envelope(schemaVersion: 1, participants: [:])
        }
        let decoder = JSONDecoder()
        let envelope = try decoder.decode(Envelope.self, from: data)
        guard envelope.schemaVersion == 1 else {
            throw AssignmentStoreError.unsupportedSchema(envelope.schemaVersion)
        }
        var identifiers: Set<UUID> = []
        for (key, assignment) in envelope.participants {
            guard key == assignment.participantCode,
                  (try? Self.canonicalParticipantCode(key)) == key,
                  assignment.assignedAt.timeIntervalSinceReferenceDate.isFinite,
                  identifiers.insert(assignment.participantID).inserted else {
                throw AssignmentStoreError.inconsistentRecord
            }
        }
        return envelope
    }
}
