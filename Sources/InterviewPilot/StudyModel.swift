import AppKit
import AVFoundation
import Combine
import Foundation
import StudyCore

enum StudyStage: String, Codable { case checks, practice, question, annotation, reading, coverageReview, complete }
enum ResponseRole: String, Codable { case practice, interview, reading }

struct ResponseDocument: Codable, Identifiable {
    var id: UUID
    var questionID: String
    var role: ResponseRole
    var relativeFile: String
    var duration: Double
    var startedAt: Date
    var annotations: [AnnotationInterval]
    var followUpShown: Bool
    var mediaMetadata: CaptureMediaMetadata? = nil
}

struct RecordingDraft: Codable {
    var id: UUID
    var questionID: String
    var role: ResponseRole
    var relativeFile: String
    var startedAt: Date
    var followUpShown: Bool
}

struct StudyDocument: Codable {
    var schemaVersion = 1
    var assignment: ParticipantAssignment
    var bank: QuestionBank
    var startedAt = Date()
    var stage: StudyStage = .checks
    var questionIndex = 0
    var responses: [ResponseDocument] = []
    var interruptedRecordings: [RecordingDraft] = []
    var activeRecording: RecordingDraft?
    var reviewingResponseID: UUID?
    var reviewReturnsToCoverage = false
    var resumeStageAfterChecks: StudyStage?
    var preflightVerified = false
    var annotationProtocolVersion = "quotes-10s-union80-v1"
}

@MainActor
final class StudyModel: ObservableObject {
    @Published var document: StudyDocument?
    @Published var participantCode = ""
    @Published var assignmentChoice = "unassigned"
    @Published var errorMessage: String?
    @Published var notice: String?
    @Published var busy = false
    @Published var recording = false
    @Published var followUpShown = false
    @Published var checkRecording = false
    @Published var checkURL: URL?
    @Published var cluelyReady = false
    @Published var cluelyHeardPrompt = false
    @Published var cluelyStoppedForReview = false
    @Published var cluelyStartedForAnswer = false
    @Published var consented = false
    @Published var exportedURL: URL?

    let capture: CaptureEngine
    let dataRoot: URL
    private let speech = AVSpeechSynthesizer()
    private let bootUptime = ProcessInfo.processInfo.systemUptime

    init(dataDirectory: URL? = nil, capture: CaptureEngine? = nil) {
        self.capture = capture ?? CaptureEngine()
        if let dataDirectory {
            dataRoot = dataDirectory
        } else if let override = ProcessInfo.processInfo.environment["INTERVIEW_PILOT_DATA_DIR"] {
            dataRoot = URL(fileURLWithPath: override, isDirectory: true)
        } else if Bundle.main.bundleIdentifier?.hasSuffix(".testing") == true,
                  let override = Bundle.main.object(forInfoDictionaryKey: "InterviewPilotTestDataDirectory") as? String {
            // A separately packaged testing app uses isolated files, never live participant records.
            dataRoot = URL(fileURLWithPath: override, isDirectory: true)
        } else {
            dataRoot = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
                .appendingPathComponent("InterviewPilot", isDirectory: true)
        }
        do {
            try FileManager.default.createDirectory(at: dataRoot, withIntermediateDirectories: true)
            let pointer = dataRoot.appendingPathComponent("active-session.json")
            if FileManager.default.fileExists(atPath: pointer.path) {
                let id = try JSONDecoder().decode(String.self, from: Data(contentsOf: pointer))
                guard UUID(uuidString: id) != nil else { throw failure("Invalid saved session identifier.") }
                let restored = try decoder.decode(StudyDocument.self, from: Data(contentsOf: dataRoot.appendingPathComponent("sessions/\(id)/session.json")))
                try validateRestoredDocument(restored)
                document = restored
                participantCode = document?.assignment.participantCode ?? ""
                consented = true
                if let interrupted = document?.activeRecording {
                    document?.interruptedRecordings.append(interrupted)
                    document?.activeRecording = nil
                    document?.stage = stageBeforeRecording(interrupted.role)
                    notice = "The previous recording was interrupted. Existing files were kept. Run the device checks before retrying this question."
                    try save()
                    log("recording_interruption_recovered", ["file": interrupted.relativeFile])
                } else {
                    notice = "Saved progress restored. Your condition has not changed. Device checks must be repeated before recording."
                }
                if let stage = document?.stage, [.practice, .question, .reading].contains(stage) {
                    document?.resumeStageAfterChecks = stage
                    document?.stage = .checks; document?.preflightVerified = false
                    try save()
                }
            }
        } catch { errorMessage = error.localizedDescription }
    }

    var encoder: JSONEncoder {
        let value = JSONEncoder(); value.dateEncodingStrategy = .iso8601
        value.outputFormatting = [.prettyPrinted, .sortedKeys]; return value
    }
    var decoder: JSONDecoder { let value = JSONDecoder(); value.dateDecodingStrategy = .iso8601; return value }
    var sessionDirectory: URL? { document.map { dataRoot.appendingPathComponent("sessions/\($0.assignment.participantID.uuidString)", isDirectory: true) } }
    var assisted: Bool { document?.assignment.condition == .assisted }
    var lastResponse: ResponseDocument? { document?.responses.last }
    var reviewResponse: ResponseDocument? {
        guard let d = document else { return nil }
        return d.responses.first(where: { $0.id == d.reviewingResponseID }) ?? d.responses.last
    }
    var reviewResponseIndex: Int? {
        guard let d = document, let response = reviewResponse else { return nil }
        return d.responses.firstIndex { $0.id == response.id }
    }
    var currentQuestion: StudyQuestion? {
        guard let d = document, d.bank.questions.indices.contains(d.questionIndex) else { return nil }
        return d.bank.questions[d.questionIndex]
    }
    var eligibleCoverage: AnnotationCoverage? {
        guard let response = reviewResponse, let range = try? TimeRange(start: 0, end: response.duration) else { return nil }
        return AnnotationNormalizer.coverage(of: response.annotations, within: [range])
    }
    var mainCoverage: AnnotationCoverage? {
        guard let d = document else { return nil }
        do {
            let recordings = try d.responses.filter { $0.role == .interview }.map {
                try RecordingAnnotations(duration: $0.duration, annotations: $0.annotations)
            }
            return AnnotationNormalizer.coverage(ofRecordings: recordings)
        } catch { return nil }
    }

    func beginParticipant() {
        perform {
            guard consented else { throw failure("Please confirm the study information before proceeding.") }
            let code = participantCode.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !code.isEmpty else { throw failure("Enter the participant code supplied by the researcher, or create a code you can reuse to resume.") }
            let request: AssignmentRequest
            switch assignmentChoice {
            case "assisted": request = .researcherAssigned(.assisted)
            case "unassisted": request = .researcherAssigned(.unassisted)
            default: request = .randomize
            }
            let store = AssignmentStore(directoryURL: dataRoot.appendingPathComponent("assignments"))
            let assignment = try store.resolve(participantCode: code, request: request)
            let directory = dataRoot.appendingPathComponent("sessions/\(assignment.participantID.uuidString)")
            let path = directory.appendingPathComponent("session.json")
            if FileManager.default.fileExists(atPath: path.path) {
                let restored = try decoder.decode(StudyDocument.self, from: Data(contentsOf: path))
                try validateRestoredDocument(restored)
                document = restored
                if let stage = document?.stage, [.practice, .question, .reading].contains(stage) {
                    requireChecks(returningTo: stage)
                }
                notice = "Existing participant restored. The saved assignment takes precedence over this screen's selection."
            } else {
                document = StudyDocument(assignment: assignment, bank: try QuestionBank.load(from: dataRoot))
                notice = assignment.source == .randomized ? "One 50/50 assignment was saved for this participant." : "Researcher assignment saved."
            }
            try FileManager.default.createDirectory(at: directory.appendingPathComponent("recordings"), withIntermediateDirectories: true)
            try save()
            log("participant_opened", ["condition": assignment.condition.rawValue, "assignment_source": assignment.source.rawValue])
        }
    }

    func differentParticipant() async {
        guard !recording && !checkRecording && !busy else { return }
        busy = true
        await capture.shutDown()
        busy = false
        perform {
            try save()
            let pointer = dataRoot.appendingPathComponent("active-session.json")
            if FileManager.default.fileExists(atPath: pointer.path) { try FileManager.default.removeItem(at: pointer) }
            document = nil; participantCode = ""; assignmentChoice = "unassigned"; consented = false; exportedURL = nil
            checkURL = nil; cluelyReady = false; cluelyHeardPrompt = false; cluelyStartedForAnswer = false
            notice = "Previous participant files and assignment were kept."
        }
    }

    func save() throws {
        guard let document, let directory = sessionDirectory else { return }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try encoder.encode(document).write(to: directory.appendingPathComponent("session.json"), options: .atomic)
        try JSONEncoder().encode(document.assignment.participantID.uuidString).write(to: dataRoot.appendingPathComponent("active-session.json"), options: .atomic)
    }

    private func validateRestoredDocument(_ candidate: StudyDocument? = nil) throws {
        guard let d = candidate ?? document else { return }
        guard d.schemaVersion == 1, !d.bank.questions.isEmpty,
              (0...d.bank.questions.count).contains(d.questionIndex),
              Set(d.responses.map(\.id)).count == d.responses.count else {
            throw failure("The saved study state is inconsistent. Existing files were kept; contact the researcher.")
        }
        for response in d.responses {
            try AnnotationValidator.validate(response.annotations, recordingDuration: response.duration)
            guard safeRecordingPath(response.relativeFile) else { throw failure("The saved recording path is invalid.") }
        }
        if let draft = d.activeRecording, !safeRecordingPath(draft.relativeFile) { throw failure("The unfinished recording path is invalid.") }
    }

    private func safeRecordingPath(_ path: String) -> Bool {
        path.hasPrefix("recordings/") && !path.contains("..") && !path.contains("\\") && !path.contains("\n")
    }

    func requireChecks(returningTo stage: StudyStage) {
        document?.resumeStageAfterChecks = stage; document?.stage = .checks
        document?.preflightVerified = false; checkURL = nil
        cluelyReady = false; cluelyHeardPrompt = false; cluelyStoppedForReview = false; cluelyStartedForAnswer = false
        perform { try save() }
    }

    func log(_ type: String, _ details: [String: Any] = [:]) {
        guard let directory = sessionDirectory else { return }
        do {
            let event: [String: Any] = ["type": type, "wall_time": ISO8601DateFormatter().string(from: Date()),
                "host_uptime_seconds": ProcessInfo.processInfo.systemUptime,
                "app_elapsed_seconds": ProcessInfo.processInfo.systemUptime - bootUptime, "details": details]
            var data = try JSONSerialization.data(withJSONObject: event, options: [.sortedKeys]); data.append(0x0A)
            let url = directory.appendingPathComponent("events.jsonl")
            if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
            let file = try FileHandle(forWritingTo: url); defer { try? file.close() }
            try file.seekToEnd(); try file.write(contentsOf: data); try file.synchronize()
        } catch { errorMessage = "Event log could not be saved: \(error.localizedDescription)" }
    }

    func prepareDevices() async {
        guard document != nil, !busy, !recording, !checkRecording else { return }
        busy = true; defer { busy = false }
        do {
            // Refresh may select a different default input. Approval of the
            // previous device test and Cluely audio route cannot carry over.
            try invalidatePreflight(reason: "device_refresh", resetCluelyAudio: true)
            if await capture.prepare() {
                log("devices_prepared", ["camera": capture.cameraName, "microphone": capture.microphoneName, "capture_backend": "AVFoundation"])
            }
        } catch { errorMessage = error.localizedDescription }
    }

    func toggleCheckRecording() async {
        guard let directory = sessionDirectory, !busy, !recording else { return }
        busy = true; defer { busy = false }
        do {
            if checkRecording {
                let result = try await capture.stopRecording()
                checkRecording = false; checkURL = result.url; document?.preflightVerified = false
                try save()
                log("device_test_finished", ["duration": result.duration])
            } else {
                // Clear and persist trust before yielding to native capture;
                // a second queued click must not reuse the prior confirmation.
                try invalidatePreflight(reason: "new_device_test")
                let url = directory.appendingPathComponent("recordings/device-test-\(UUID().uuidString).mov")
                try await capture.startRecording(to: url)
                checkRecording = true
            }
        } catch {
            checkRecording = false; checkURL = nil; document?.preflightVerified = false
            try? save(); errorMessage = error.localizedDescription
        }
    }

    private func invalidatePreflight(reason: String, resetCluelyAudio: Bool = false) throws {
        let previousFile = checkURL?.lastPathComponent
        checkURL = nil; document?.preflightVerified = false
        if resetCluelyAudio { cluelyHeardPrompt = false }
        try save()
        log("device_preflight_invalidated", ["reason": reason, "previous_test_file": previousFile ?? "none"])
    }

    func completeChecks() {
        perform {
            guard !busy, !recording, !checkRecording, !capture.isRecording, !capture.isFinalizing, !capture.isPreparing else {
                throw failure("Finish the current device check before continuing.")
            }
            guard capture.isReady, checkURL != nil, document?.preflightVerified == true else { throw failure("Record and replay the device test, then confirm that both picture and speech are clear.") }
            guard !assisted || (cluelyReady && cluelyHeardPrompt) else { throw failure("Complete the Cluely checks for the assisted condition.") }
            document?.stage = document?.resumeStageAfterChecks ?? .practice
            document?.resumeStageAfterChecks = nil
            try save(); log("checks_completed")
        }
    }

    func confirmPreflight(_ value: Bool) {
        if value {
            guard !busy, !recording, !checkRecording, !capture.isRecording, !capture.isFinalizing,
                  !capture.isPreparing, capture.isReady, checkURL != nil else {
                errorMessage = "Finish and replay the current device test before confirming picture and speech."
                return
            }
        }
        document?.preflightVerified = value; perform { try save() }
        log("participant_confirmed_device_playback", ["confirmed": value, "file": checkURL?.lastPathComponent ?? "none"])
    }

    func confirmCluely(_ marker: String, _ value: Bool) {
        switch marker {
        case "ready": cluelyReady = value
        case "heard_prompt": cluelyHeardPrompt = value
        case "started_for_answer": cluelyStartedForAnswer = value
        case "stopped_for_review": cluelyStoppedForReview = value
        default: return
        }
        log("participant_confirmed_cluely_\(marker)", ["confirmed": value,
            "question_id": currentQuestion?.id ?? "practice_or_reading",
            "verification": "participant_report_not_automatic_state_detection"])
    }

    func speak(_ text: String) {
        speech.stopSpeaking(at: .immediate)
        let utterance = AVSpeechUtterance(string: text); utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        speech.speak(utterance)
        log("placeholder_prompt_speech_requested", ["text": text])
    }

    func handleUnexpectedCaptureStop() {
        guard !busy else { return }
        if recording, let draft = document?.activeRecording {
            speech.stopSpeaking(at: .immediate); recording = false
            document?.interruptedRecordings.append(draft); document?.activeRecording = nil
            document?.resumeStageAfterChecks = stageBeforeRecording(draft.role)
            document?.stage = .checks; document?.preflightVerified = false
            checkURL = nil; cluelyReady = false; cluelyHeardPrompt = false; cluelyStartedForAnswer = false
            perform { try save() }
            log("recording_ended_unexpectedly", ["file": draft.relativeFile, "detail": capture.errorMessage ?? "The capture engine stopped before Finish answer."])
            errorMessage = "Recording stopped unexpectedly. The file was kept, but this answer is marked interrupted. Recheck the devices before retrying."
        } else if checkRecording {
            checkRecording = false; checkURL = nil; document?.preflightVerified = false
            perform { try save() }
            errorMessage = "The device test stopped unexpectedly. Record a new test before continuing."
        }
    }

    func startAnswer(role: ResponseRole) async {
        guard let directory = sessionDirectory, !busy else { return }
        guard capture.isReady else {
            requireChecks(returningTo: stageBeforeRecording(role))
            errorMessage = "Repeat the device checks before recording. Your question position is saved."
            return
        }
        guard !assisted || role == .reading || cluelyStartedForAnswer else {
            errorMessage = "In Cluely, start a new session and confirm it before this assisted answer."
            return
        }
        busy = true; defer { busy = false }
        do {
            let id = UUID()
            let questionID = role == .interview ? (currentQuestion?.id ?? "missing") : role.rawValue
            let draft = RecordingDraft(id: id, questionID: questionID, role: role,
                relativeFile: "recordings/\(role.rawValue)-\(id.uuidString).mov", startedAt: Date(), followUpShown: false)
            document?.activeRecording = draft; try save()
            try await capture.startRecording(to: directory.appendingPathComponent(draft.relativeFile))
            recording = true; followUpShown = false; cluelyStoppedForReview = !assisted || role == .reading
            log("answer_recording_started", ["question_id": questionID, "role": role.rawValue, "file": draft.relativeFile,
                "capture_callback_uptime_seconds": capture.recordingStartedAtUptime ?? ProcessInfo.processInfo.systemUptime,
                "timestamp_note": "Capture callback time; not a claim of exact first-frame presentation time."])
        } catch {
            if let draft = document?.activeRecording { document?.interruptedRecordings.append(draft) }
            document?.activeRecording = nil; try? save(); errorMessage = error.localizedDescription
        }
    }

    func showFollowUp() {
        guard recording, let question = currentQuestion else { return }
        followUpShown = true; document?.activeRecording?.followUpShown = true
        perform { try save() }; log("follow_up_shown", ["question_id": question.id])
    }

    func finishAnswer() async {
        guard recording, let draft = document?.activeRecording else { return }
        if draft.role == .interview, currentQuestion?.followUp != nil, !draft.followUpShown {
            errorMessage = "Show and answer the follow-up before finishing this recording."
            return
        }
        speech.stopSpeaking(at: .immediate); busy = true; defer { busy = false }
        do {
            let result = try await capture.stopRecording(); recording = false
            guard result.hasVideo && result.hasAudio && result.duration > 0 else { throw failure("The saved recording does not contain usable video and audio. The file was retained; please retry the question.") }
            let response = ResponseDocument(id: draft.id, questionID: draft.questionID, role: draft.role,
                relativeFile: draft.relativeFile, duration: result.duration, startedAt: draft.startedAt,
                annotations: [], followUpShown: draft.followUpShown, mediaMetadata: result.metadata)
            cluelyStartedForAnswer = false
            document?.responses.append(response); document?.activeRecording = nil; document?.stage = .annotation
            document?.reviewingResponseID = response.id; document?.reviewReturnsToCoverage = false
            try save(); log("answer_recording_finished", ["question_id": draft.questionID, "duration": result.duration])
        } catch {
            recording = false
            document?.interruptedRecordings.append(draft); document?.activeRecording = nil; try? save()
            errorMessage = error.localizedDescription
        }
    }

    func addAnnotation(start: Double, end: Double, labelID: String, text: String, uncertain: Bool) {
        perform {
            guard let index = reviewResponseIndex, let response = reviewResponse else { return }
            guard start >= 0 && end <= response.duration + 0.001 else { throw failure("The selection must stay inside this recording.") }
            let interval = try AnnotationInterval(start: start, end: min(end, response.duration), labelID: labelID, labelText: text, isUncertain: uncertain)
            var values = response.annotations; values.append(interval)
            document?.responses[index].annotations = try AnnotationValidator.normalize(values, recordingDuration: response.duration)
            try save(); log("annotation_added", ["response_id": response.id.uuidString, "annotation_id": interval.id.uuidString,
                "created_at": ISO8601DateFormatter().string(from: interval.createdAt), "start": start, "end": end, "label_id": labelID, "label_text": text, "uncertain": uncertain])
        }
    }

    func removeAnnotation(_ id: UUID) {
        guard let index = reviewResponseIndex else { return }
        document?.responses[index].annotations.removeAll { $0.id == id }
        perform { try save() }; log("annotation_removed", ["annotation_id": id.uuidString, "response_id": reviewResponse?.id.uuidString ?? "unknown"])
    }

    func replaceAnnotations(_ values: [AnnotationInterval]) {
        perform {
            guard let index = reviewResponseIndex, let response = reviewResponse else { return }
            let normalized = try AnnotationValidator.normalize(values, recordingDuration: response.duration)
            document?.responses[index].annotations = normalized
            try save()
            let snapshot = try JSONSerialization.jsonObject(with: encoder.encode(normalized))
            log("annotation_undo_redo", ["response_id": response.id.uuidString, "annotations": snapshot])
        }
    }

    func editAnnotation(_ id: UUID, start: Double, end: Double, labelID: String, text: String, uncertain: Bool) {
        perform {
            guard let index = reviewResponseIndex, let response = reviewResponse,
                  let previous = response.annotations.first(where: { $0.id == id }) else { return }
            guard start >= 0 && end <= response.duration + 0.001 else { throw failure("The selection must stay inside this recording.") }
            let replacement = try AnnotationInterval(id: id, start: start, end: min(end, response.duration),
                labelID: labelID, labelText: text, isUncertain: uncertain, createdAt: previous.createdAt)
            var values = response.annotations.filter { $0.id != id }; values.append(replacement)
            document?.responses[index].annotations = try AnnotationValidator.normalize(values, recordingDuration: response.duration)
            try save(); log("annotation_edited", ["response_id": response.id.uuidString, "annotation_id": id.uuidString, "start": start, "end": end, "label_id": labelID, "label_text": text, "uncertain": uncertain])
        }
    }

    func finishReview() {
        perform {
            guard let response = reviewResponse, let coverage = eligibleCoverage else { return }
            guard !assisted || response.role == .reading || cluelyStoppedForReview else { throw failure("Confirm that Cluely was stopped for the review.") }
            if document?.reviewReturnsToCoverage == true {
                document?.stage = .coverageReview
                document?.reviewReturnsToCoverage = false
            } else { switch response.role {
            case .practice: document?.stage = .question
            case .interview:
                document?.questionIndex += 1
                document?.stage = (document?.questionIndex ?? 0) < (document?.bank.questions.count ?? 0) ? .question : .reading
            case .reading: document?.stage = .coverageReview
            } }
            document?.reviewingResponseID = nil
            try save(); log("review_completed", ["response_id": response.id.uuidString, "covered_fraction": coverage.fraction, "substantive_fraction": coverage.substantiveFraction])
        }
    }

    func revisit(_ responseID: UUID) {
        document?.reviewingResponseID = responseID; document?.reviewReturnsToCoverage = true
        document?.stage = .annotation; cluelyStoppedForReview = !assisted
        perform { try save() }
    }

    func completeSession() {
        perform {
            guard mainCoverage?.meetsTarget() == true else { throw failure("Cover at least 80% of the interview recordings before finishing. Uncertain intervals may be labeled Cannot remember.") }
            document?.stage = .complete; try save(); log("session_completed")
        }
    }

    func mediaURL(_ relativeFile: String) -> URL? { sessionDirectory?.appendingPathComponent(relativeFile) }

    func promptMediaURL(_ question: StudyQuestion) -> URL? {
        guard let filename = question.mediaFile, !filename.contains(".."), !filename.hasPrefix("/") else { return nil }
        let custom = dataRoot.appendingPathComponent("Media/\(filename)")
        if FileManager.default.fileExists(atPath: custom.path) { return custom }
        guard let bundled = Bundle.module.resourceURL?.appendingPathComponent("Resources/\(filename)"),
              FileManager.default.fileExists(atPath: bundled.path) else { return nil }
        return bundled
    }

    func openCluely() {
        let names = ["Cluely (New).app", "Cluely.app"]
        let folders = [URL(fileURLWithPath: "/Applications"), FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications")]
        let candidates = folders.flatMap { folder in names.map { folder.appendingPathComponent($0) } }
        let registered = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.cluely.app.april22")
        if let path = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) ?? registered {
            let configuration = NSWorkspace.OpenConfiguration()
            NSWorkspace.shared.openApplication(at: path, configuration: configuration) { _, error in
                if let error { Task { @MainActor in self.errorMessage = "Cluely could not open: \(error.localizedDescription)" } }
            }
        } else { NSWorkspace.shared.open(URL(string: "https://cluely.com/open")!) }
        log("cluely_open_requested")
    }

    func openPrivacySettings(_ permission: String) {
        guard ["Camera", "Microphone"].contains(permission),
              let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_\(permission)") else { return }
        if !NSWorkspace.shared.open(url) {
            errorMessage = "Open System Settings → Privacy & Security → \(permission), enable this app, then retry."
        }
    }

    func exportSession(revealInFinder: Bool = true) async {
        guard let directory = sessionDirectory, let document, !busy else { return }
        guard !recording, !checkRecording else { errorMessage = "Finish the recording before exporting."; return }
        busy = true; defer { busy = false }
        do {
            try validateRestoredDocument()
            try save(); log("export_requested")
            let output = dataRoot.appendingPathComponent("Exports", isDirectory: true)
            let assignmentID = document.assignment.participantID.uuidString
            let result = try await Task.detached(priority: .utility) {
                try SessionExporter.export(sessionDirectory: directory, exportsDirectory: output,
                    participantID: UUID(uuidString: assignmentID)!,
                    metadata: ["question_bank": document.bank.version, "annotation_protocol": document.annotationProtocolVersion,
                               "placeholder_questions": String(document.bank.isPlaceholder)])
            }.value
            exportedURL = result.archiveURL
            if revealInFinder { NSWorkspace.shared.activateFileViewerSelecting([result.archiveURL]) }
        } catch { errorMessage = error.localizedDescription }
    }

    func perform(_ operation: () throws -> Void) { do { try operation() } catch { errorMessage = error.localizedDescription } }
    private func failure(_ text: String) -> NSError { NSError(domain: "InterviewPilot", code: 1, userInfo: [NSLocalizedDescriptionKey: text]) }
    private func stageBeforeRecording(_ role: ResponseRole) -> StudyStage {
        switch role { case .practice: return .practice; case .interview: return .question; case .reading: return .reading }
    }
}
