import AVFoundation
import Darwin
import Foundation
import StudyCore

private struct IntegrationFailure: Error, CustomStringConvertible {
    let description: String
}

/// Only the native boundary is controlled. The production model, capture
/// coordinator, media validator, and persistence still run normally.
private final class PreflightTransport: CaptureTransport, @unchecked Sendable {
    struct Start { let url: URL; let token: UUID }
    let session = AVCaptureSession() // No inputs and never started.
    var onEvent: ((CaptureTransportEvent) -> Void)?
    private let lock = NSLock()
    private var starts: [Start] = []
    private var stops = 0
    private var preparations = 0
    private var holdPreparation = false
    private var nextPreparationError: Error?
    private var pendingPreparation: CheckedContinuation<CaptureDeviceInfo, Error>?

    private func locked<T>(_ operation: () -> T) -> T {
        lock.lock(); defer { lock.unlock() }; return operation()
    }
    var lastStart: Start? { locked { starts.last } }
    var startCount: Int { locked { starts.count } }
    var stopCount: Int { locked { stops } }
    var prepareCount: Int { locked { preparations } }
    func holdNextPreparation() { locked { holdPreparation = true } }
    func failNextPreparation(_ error: Error) { locked { nextPreparationError = error } }
    func prepare(generation: UUID) async throws -> CaptureDeviceInfo {
        try await withCheckedThrowingContinuation { continuation in
            locked {
                preparations += 1
                if holdPreparation {
                    holdPreparation = false; pendingPreparation = continuation
                } else if let error = nextPreparationError {
                    nextPreparationError = nil; continuation.resume(throwing: error)
                } else {
                    continuation.resume(returning: CaptureDeviceInfo(camera: "Synthetic camera", microphone: "Synthetic microphone"))
                }
            }
        }
    }
    func resolvePreparation() {
        let pending = locked { let value = pendingPreparation; pendingPreparation = nil; return value }
        pending?.resume(returning: CaptureDeviceInfo(camera: "Synthetic camera", microphone: "Synthetic microphone"))
    }
    func startRecording(to url: URL, token: UUID) { locked { starts.append(Start(url: url, token: token)) } }
    func stopRecording(token: UUID) { locked { stops += 1 } }
    func shutDown() async {}
    func emit(_ event: CaptureTransportEvent) { onEvent?(event) }
}

/// Integration checks use the production model and synthetic media. They never
/// prepare real capture devices, request permissions, launch Cluely, or speak prompts.
@main
@MainActor
struct StudyModelIntegration {
    static var assertions = 0

    static func expect(_ condition: @autoclosure () throws -> Bool, _ message: String) throws {
        assertions += 1
        guard try condition() else { throw IntegrationFailure(description: message) }
    }

    static func near(_ actual: Double?, _ expected: Double, _ message: String) throws {
        try expect(actual.map { abs($0 - expected) < 0.000_001 } == true, message)
    }

    static func checkModel(_ model: StudyModel, _ context: String) throws {
        try expect(model.errorMessage == nil, "\(context): \(model.errorMessage ?? "unknown model error")")
    }

    static func startParticipant(at root: URL, code: String, choice: String, capture: CaptureEngine? = nil) throws -> StudyModel {
        let model = StudyModel(dataDirectory: root, capture: capture)
        model.consented = true
        model.participantCode = code
        model.assignmentChoice = choice
        model.beginParticipant()
        try checkModel(model, "begin participant")
        try expect(model.document != nil, "A participant session must exist")
        return model
    }

    static func appendFixture(
        to model: StudyModel, fixture: URL, questionID: String,
        role: ResponseRole, duration: Double
    ) throws -> UUID {
        guard let directory = model.sessionDirectory else {
            throw IntegrationFailure(description: "Missing session directory")
        }
        let id = UUID()
        let relative = "recordings/\(role.rawValue)-\(id.uuidString).mov"
        try FileManager.default.copyItem(at: fixture, to: directory.appendingPathComponent(relative))
        let response = ResponseDocument(
            id: id, questionID: questionID, role: role, relativeFile: relative,
            duration: duration, startedAt: Date(timeIntervalSince1970: 1_700_000_000),
            annotations: [], followUpShown: true
        )
        model.document?.responses.append(response)
        model.document?.reviewingResponseID = id
        model.document?.reviewReturnsToCoverage = false
        model.document?.stage = .annotation
        model.cluelyStoppedForReview = true
        try model.save()
        return id
    }

    static func bankSnapshot(_ bank: QuestionBank) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(bank)
    }

    static func verifyLegacyQuestionBank() throws {
        // Deliberately old-format JSON: none of the six newly optional fields
        // exists, so this exercises decoding saved sessions and custom banks.
        let legacy = Data(#"""
        {
          "version": "legacy-test-bank",
          "isPlaceholder": true,
          "questions": [
            {"id": "legacy-1", "kind": "Logic", "difficulty": "Medium", "prompt": "An old configured prompt.", "followUp": "An old follow-up."}
          ],
          "readingText": "An old reading passage.",
          "readingPrompt": "Read and explain."
        }
        """#.utf8)
        let decoded = try JSONDecoder().decode(QuestionBank.self, from: legacy)
        try expect(decoded.openingText == nil && decoded.assistedInstructions == nil && decoded.unassistedInstructions == nil, "Legacy bank JSON must decode absent opening and condition instructions as nil")
        let question = decoded.questions[0]
        try expect(question.sectionID == nil && question.sectionTitle == nil && question.sectionInstructions == nil, "Legacy question JSON must decode absent section metadata as nil")
        try expect(question.prompt == "An old configured prompt." && question.followUp == "An old follow-up.", "Legacy prompt and follow-up content must survive decoding")
        try expect(decoded.sectionIntroduction(at: 0) == nil, "Legacy questions must not invent a section introduction")
        let encoded = try bankSnapshot(decoded)
        let oldObject = try JSONSerialization.jsonObject(with: legacy)
        let newObject = try JSONSerialization.jsonObject(with: encoded)
        let canonicalOld = try JSONSerialization.data(withJSONObject: oldObject, options: [.sortedKeys])
        let canonicalNew = try JSONSerialization.data(withJSONObject: newObject, options: [.sortedKeys])
        try expect(canonicalOld == canonicalNew, "Round-tripping a legacy bank must preserve its JSON content without inventing optional metadata")
        let restored = try JSONDecoder().decode(QuestionBank.self, from: encoded)
        try expect(try bankSnapshot(restored) == encoded, "Legacy bank re-encoding must remain stable")
    }

    static func verifyInterleavedSectionIntroductions() throws {
        func question(_ id: String, kind: String, section: String? = nil, instructions: String?) -> StudyQuestion {
            StudyQuestion(id: id, kind: kind, difficulty: "Test", prompt: "Synthetic test prompt", followUp: nil,
                          mediaFile: nil, sectionID: section, sectionTitle: nil, sectionInstructions: instructions)
        }
        var bank = QuestionBank(version: "interleaved-test", isPlaceholder: true, questions: [
            question("a1", kind: "Shared kind", section: "alpha", instructions: "  Alpha instructions.\n"),
            question("f1", kind: "Fermi", instructions: "Fermi instructions."),
            question("b1", kind: "Shared kind", section: "beta", instructions: "Beta instructions."),
            question("a2", kind: "Different kind", section: "alpha", instructions: "Repeated Alpha instructions."),
            question("l1", kind: "Logic", instructions: " \n\t "),
            question("f2", kind: "Fermi", instructions: "Repeated Fermi instructions."),
            question("shared", kind: "Shared kind", instructions: "Fallback kind instructions."),
            question("l2", kind: "Logic", instructions: "Late Logic instructions."),
            question("missing", kind: "Other", instructions: nil)
        ], readingText: "Test passage", readingPrompt: "Test reading prompt")
        let expected: [String?] = ["  Alpha instructions.\n", "Fermi instructions.", "Beta instructions.", nil, nil, nil, "Fallback kind instructions.", nil, nil]
        for index in bank.questions.indices {
            try expect(bank.sectionIntroduction(at: index) == expected[index], "Interleaved section introduction at index \(index) must respect first effective section ID, fallback kind, and blank instructions")
        }
        try expect(bank.sectionIntroduction(at: -1) == nil && bank.sectionIntroduction(at: bank.questions.count) == nil && bank.sectionIntroduction(at: Int.max) == nil, "Out-of-bounds section queries must safely return nil")
        bank.questions = []
        try expect(bank.sectionIntroduction(at: 0) == nil, "An empty bank must not produce or index a section introduction")
    }

    static func verifyBundledBankSnapshot(root: URL) throws {
        let directory = root.appendingPathComponent("real-bank-snapshot")
        let original = try startParticipant(at: directory, code: "REAL-BANK-SNAPSHOT", choice: "assisted")
        let bank = original.document!.bank
        try expect(!bank.isPlaceholder && bank.questions.count == 12, "A new participant must receive the supplied real twelve-question bank")
        try expect([bank.openingText, bank.assistedInstructions, bank.unassistedInstructions].allSatisfy { $0?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false }, "The real bank must carry opening text and both condition instruction sets")
        try expect(bank.questions.allSatisfy { $0.sectionID != nil && $0.sectionTitle != nil }, "The real bank must retain each question's section identity and title")
        try expect(bank.questions.indices.contains { bank.sectionIntroduction(at: $0) != nil }, "The real bank must contain a usable first section introduction")
        let canonical = try bankSnapshot(QuestionBank.load(from: directory))
        let snapshot = try bankSnapshot(bank)
        try expect(snapshot == canonical, "A new participant's snapshot must preserve every bundled bank field")
        let sessionData = try Data(contentsOf: original.sessionDirectory!.appendingPathComponent("session.json"))
        let saved = try JSONSerialization.jsonObject(with: sessionData) as! [String: Any]
        let savedBankData = try JSONSerialization.data(withJSONObject: saved["bank"]!)
        let savedBank = try JSONDecoder().decode(QuestionBank.self, from: savedBankData)
        try expect(try bankSnapshot(savedBank) == snapshot, "The persisted session bank must retain all optional opening, condition, and section metadata")

        // A researcher may change the next participant's bank. An existing
        // participant must continue with its original saved snapshot.
        var replacement = bank
        replacement.version += "-different-next-participant"
        replacement.openingText = "Replacement opening"
        replacement.assistedInstructions = "Replacement assisted instructions"
        replacement.unassistedInstructions = "Replacement unassisted instructions"
        replacement.questions[0].sectionID = "replacement-section"
        replacement.questions[0].sectionTitle = "Replacement section"
        replacement.questions[0].sectionInstructions = "Replacement section instructions"
        try bankSnapshot(replacement).write(to: directory.appendingPathComponent("questions.json"), options: .atomic)
        let restored = StudyModel(dataDirectory: directory)
        try checkModel(restored, "restore real-bank participant snapshot")
        try expect(restored.document?.assignment.participantID == original.document?.assignment.participantID, "Bank changes must not alter restored participant identity")
        try expect(try bankSnapshot(restored.document!.bank) == snapshot, "Restoration must preserve the saved bank metadata despite a different current configuration")
        restored.beginParticipant()
        try checkModel(restored, "reopen existing participant after bank configuration change")
        try expect(try bankSnapshot(restored.document!.bank) == snapshot, "Reopening the same participant must not replace its saved bank snapshot")
        let next = try startParticipant(at: directory, code: "REAL-BANK-NEXT", choice: "unassisted")
        try expect(try bankSnapshot(next.document!.bank) == bankSnapshot(replacement), "A different new participant must receive the updated bank, including its optional metadata")
        let previousSession = try JSONSerialization.jsonObject(with: Data(contentsOf: original.sessionDirectory!.appendingPathComponent("session.json"))) as! [String: Any]
        let previousBank = try JSONDecoder().decode(QuestionBank.self, from: JSONSerialization.data(withJSONObject: previousSession["bank"]!))
        try expect(try bankSnapshot(previousBank) == snapshot, "Creating the next participant must preserve the previous participant's bank on disk")
    }

    static func verifyAssignments(root: URL) throws {
        let assigned = try startParticipant(at: root.appendingPathComponent("assigned"), code: "ASSIGNED-TEST", choice: "unassisted")
        let originalID = assigned.document!.assignment.participantID
        try expect(!assigned.assisted, "Researcher unaided assignment must be respected")
        try expect(assigned.document?.assignment.source == .researcherAssigned, "Researcher assignment source must be recorded")
        try expect(assigned.document?.stage == .checks, "Assignment must precede device checks")
        let restored = StudyModel(dataDirectory: assigned.dataRoot)
        try expect(restored.document?.assignment.participantID == originalID, "Restart must preserve participant identity")
        restored.assignmentChoice = "assisted"
        restored.consented = true
        restored.beginParticipant()
        try checkModel(restored, "reopen assigned participant")
        try expect(!restored.assisted, "Changing the picker must not overwrite an existing assignment")

        let randomized = try startParticipant(at: root.appendingPathComponent("randomized"), code: "RANDOM-TEST", choice: "unassigned")
        let savedCondition = randomized.document!.assignment.condition
        let savedID = randomized.document!.assignment.participantID
        try expect(randomized.document?.assignment.source == .randomized, "No-assignment selection must record randomization")
        let reopened = StudyModel(dataDirectory: randomized.dataRoot)
        reopened.assignmentChoice = savedCondition == .assisted ? "unassisted" : "assisted"
        reopened.consented = true
        reopened.beginParticipant()
        try checkModel(reopened, "reopen randomized participant")
        try expect(reopened.document?.assignment.condition == savedCondition, "Saved 50/50 draw must not reroll")
        try expect(reopened.document?.assignment.participantID == savedID, "Saved random identity must remain stable")
    }

    static func verifyEntryGuards(root: URL) async throws {
        let model = StudyModel(dataDirectory: root.appendingPathComponent("entry-guards"))
        model.participantCode = "FORM-TEST"
        model.assignmentChoice = "unassisted"
        model.beginParticipant()
        try expect(model.errorMessage != nil && model.document == nil, "Consent confirmation must precede assignment")
        model.errorMessage = nil
        model.consented = true
        model.participantCode = "../invalid"
        model.beginParticipant()
        try expect(model.errorMessage != nil && model.document == nil, "Invalid participant codes must be rejected")
        model.errorMessage = nil
        model.participantCode = "FORM-TEST"
        model.beginParticipant()
        try checkModel(model, "valid entry after form errors")
        model.completeChecks()
        try expect(model.errorMessage != nil && model.document?.stage == .checks, "Unchecked devices must not advance to practice")
        model.errorMessage = nil
        await model.startAnswer(role: .interview)
        try expect(model.errorMessage != nil && !model.recording && model.document?.activeRecording == nil, "Recording must reject an unprepared capture engine without accessing hardware")
    }

    static func waitForCapture(_ description: String, until condition: () -> Bool) async throws {
        let deadline = ProcessInfo.processInfo.systemUptime + 3
        while !condition() {
            guard ProcessInfo.processInfo.systemUptime < deadline else {
                throw IntegrationFailure(description: "Timed out waiting for \(description)")
            }
            try await Task.sleep(nanoseconds: 1_000_000)
        }
    }

    static func persistedPreflight(_ model: StudyModel) throws -> Bool {
        let data = try Data(contentsOf: model.sessionDirectory!.appendingPathComponent("session.json"))
        let saved = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        return saved["preflightVerified"] as? Bool == true
    }

    static func approveTest(_ model: StudyModel, fixture: URL) throws -> URL {
        let url = model.sessionDirectory!.appendingPathComponent("recordings/device-test-\(UUID().uuidString).mov")
        try FileManager.default.copyItem(at: fixture, to: url)
        model.checkURL = url
        model.confirmPreflight(true)
        try checkModel(model, "approve synthetic completed device test")
        try expect(model.document?.preflightVerified == true && (try persistedPreflight(model)), "Completed test approval must be persisted")
        return url
    }

    private static func controlledPreflight(root: URL, code: String, choice: String = "unassisted") async throws -> (StudyModel, PreflightTransport) {
        let transport = PreflightTransport()
        let capture = CaptureEngine(transport: transport, permissionRequester: { _ in true }, validator: CaptureMediaInspector.inspect)
        let model = try startParticipant(at: root, code: code, choice: choice, capture: capture)
        await model.prepareDevices()
        try checkModel(model, "prepare controlled capture boundary")
        try expect(capture.isReady && transport.prepareCount == 1, "Controlled preparation must ready the production capture coordinator")
        return (model, transport)
    }

    static func verifyPreflightReplacement(root: URL, fixture: URL) async throws {
        let (model, transport) = try await controlledPreflight(root: root.appendingPathComponent("preflight-replacement"), code: "PREFLIGHT-REPLACE")
        let previous = try approveTest(model, fixture: fixture)
        let previousBytes = try Data(contentsOf: previous)
        let start = Task { await model.toggleCheckRecording() }
        try await waitForCapture("new device-test native start", until: { transport.startCount == 1 })
        try expect(model.busy && model.checkURL == nil && model.document?.preflightVerified == false, "Starting another test must remove old replay and approval before native did-start")
        try expect(try !persistedPreflight(model), "Starting another test must persist invalidation before native did-start")
        await model.toggleCheckRecording()
        await model.prepareDevices()
        try expect(transport.startCount == 1 && transport.prepareCount == 1 && model.busy, "Queued duplicate test/refresh actions must not issue another native operation or clear its busy flag")
        model.confirmPreflight(true)
        try expect(model.errorMessage != nil && model.document?.preflightVerified == false, "A pending start must reject playback confirmation")
        model.errorMessage = nil
        model.completeChecks()
        try expect(model.errorMessage?.contains("Finish the current device check") == true && model.document?.stage == .checks, "Pending start must block check completion")
        model.errorMessage = nil
        let request = transport.lastStart!
        try FileManager.default.copyItem(at: fixture, to: request.url)
        transport.emit(.started(token: request.token, uptime: 42))
        await start.value
        try checkModel(model, "controlled device-test did-start")
        try expect(model.checkRecording && model.capture.isRecording && !model.busy, "Device-test recording state must await the native did-start callback")
        model.confirmPreflight(true)
        try expect(model.errorMessage != nil && model.document?.preflightVerified == false, "An active recording must reject playback confirmation")
        model.errorMessage = nil
        let stop = Task { await model.toggleCheckRecording() }
        try await waitForCapture("device-test finalization", until: { transport.stopCount == 1 })
        try expect(model.busy && model.capture.isFinalizing && model.checkURL == nil, "Finalization must not expose an unfinished replay")
        transport.emit(.finished(token: request.token, url: request.url, error: nil, successfullyFinished: true))
        await stop.value
        try checkModel(model, "validated controlled device-test finish")
        try expect(!model.busy && !model.checkRecording && model.checkURL == request.url, "Only validated completion may publish the replacement replay")
        try expect(model.document?.preflightVerified == false && (try !persistedPreflight(model)), "A completed replacement still requires its own playback approval")
        try expect(try Data(contentsOf: previous) == previousBytes, "Replacing a test must preserve all bytes of the earlier media file")
        model.confirmPreflight(true)
        model.completeChecks()
        try checkModel(model, "fresh replacement approval")
        try expect(model.document?.stage == .practice && (try persistedPreflight(model)), "Fresh explicit approval of completed replacement must permit practice")
        await model.capture.shutDown()
    }

    static func verifyPreflightRefreshAndFailure(root: URL, fixture: URL) async throws {
        let (model, transport) = try await controlledPreflight(root: root.appendingPathComponent("preflight-refresh"), code: "PREFLIGHT-REFRESH", choice: "assisted")
        let previous = try approveTest(model, fixture: fixture)
        let previousBytes = try Data(contentsOf: previous)
        model.confirmCluely("ready", true)
        model.confirmCluely("heard_prompt", true)
        transport.holdNextPreparation()
        let refresh = Task { await model.prepareDevices() }
        try await waitForCapture("held device refresh", until: { transport.prepareCount == 2 })
        try expect(model.busy && model.capture.isPreparing && model.checkURL == nil && model.document?.preflightVerified == false, "Refresh must remove old replay and approval while preparing devices")
        try expect(try !persistedPreflight(model), "Refresh must persist invalidation before native preparation finishes")
        try expect(!model.cluelyHeardPrompt, "Refreshing the audio route must require a fresh participant Cluely-heard check")
        await model.prepareDevices()
        await model.toggleCheckRecording()
        try expect(transport.prepareCount == 2 && transport.startCount == 0 && model.busy, "Refresh must exclude duplicate refresh and device-test actions")
        model.confirmPreflight(true)
        try expect(model.errorMessage != nil && model.document?.preflightVerified == false, "Refreshing inputs must reject replay confirmation")
        model.errorMessage = nil
        transport.resolvePreparation()
        await refresh.value
        try checkModel(model, "finish controlled device refresh")
        try expect(model.capture.isReady && !model.busy && model.checkURL == nil && model.document?.preflightVerified == false, "Successful refresh must never restore the old approval or replay")
        model.completeChecks()
        try expect(model.errorMessage != nil && model.document?.stage == .checks, "Successful refresh still requires a newly completed and reviewed test")
        model.errorMessage = nil
        model.checkURL = previous; model.confirmPreflight(true)
        let failedStart = Task { await model.toggleCheckRecording() }
        try await waitForCapture("failing device-test start", until: { transport.startCount == 1 })
        let request = transport.lastStart!
        transport.emit(.finished(token: request.token, url: request.url, error: IntegrationFailure(description: "Controlled native start failure"), successfullyFinished: false))
        await failedStart.value
        try expect(model.errorMessage != nil && !model.busy && !model.checkRecording && model.checkURL == nil, "Failed native start must leave no stale replay or stuck operation")
        try expect(model.document?.preflightVerified == false && (try !persistedPreflight(model)), "Failed native start must retain persisted invalidation")
        model.errorMessage = nil
        await model.prepareDevices()
        model.checkURL = previous; model.confirmPreflight(true)
        try checkModel(model, "restore controlled readiness before failing refresh")
        transport.failNextPreparation(IntegrationFailure(description: "Controlled native refresh failure"))
        await model.prepareDevices()
        try expect(!model.capture.isReady && model.capture.errorMessage != nil && !model.busy, "Failed refresh must leave capture unready and release busy state")
        try expect(model.checkURL == nil && model.document?.preflightVerified == false && (try !persistedPreflight(model)), "Failed refresh must retain persisted invalidation")
        try expect(try Data(contentsOf: previous) == previousBytes, "Refresh and failed test attempts must preserve the prior recorded file")
        await model.capture.shutDown()
    }

    static func verifyPreflightBusyGuards(root: URL, fixture: URL) async throws {
        let (model, transport) = try await controlledPreflight(root: root.appendingPathComponent("preflight-guards"), code: "PREFLIGHT-GUARDS")
        _ = try approveTest(model, fixture: fixture)
        // Deliberately retain a usable old replay and approval so these checks
        // exercise the operation guards independently of URL invalidation.
        for flag in [\StudyModel.busy, \StudyModel.recording, \StudyModel.checkRecording] {
            model[keyPath: flag] = true
            model.document?.preflightVerified = false
            model.confirmPreflight(true)
            try expect(model.errorMessage != nil && model.document?.preflightVerified == false, "Busy/recording model state must independently reject confirmation even with a valid old replay")
            model.errorMessage = nil; model.document?.preflightVerified = true
            model.completeChecks()
            try expect(model.errorMessage?.contains("Finish the current device check") == true && model.document?.stage == .checks, "Busy/recording model state must independently block advancement even with valid old approval")
            model.errorMessage = nil; model[keyPath: flag] = false
        }
        let url = model.sessionDirectory!.appendingPathComponent("recordings/coordinator-only-test.mov")
        let start = Task { try await model.capture.startRecording(to: url) }
        try await waitForCapture("coordinator-only recording", until: { transport.startCount == 1 })
        let request = transport.lastStart!
        try FileManager.default.copyItem(at: fixture, to: request.url)
        transport.emit(.started(token: request.token, uptime: 43))
        try await start.value
        model.document?.preflightVerified = false; model.confirmPreflight(true)
        try expect(model.errorMessage != nil && model.document?.preflightVerified == false, "Native recording must block confirmation even if model recording flags are false")
        model.errorMessage = nil; model.document?.preflightVerified = true; model.completeChecks()
        try expect(model.errorMessage?.contains("Finish the current device check") == true && model.document?.stage == .checks, "Native recording must independently block advancement")
        model.errorMessage = nil
        let stop = Task { try await model.capture.stopRecording() }
        try await waitForCapture("coordinator-only finalization", until: { transport.stopCount == 1 })
        model.document?.preflightVerified = false; model.confirmPreflight(true)
        try expect(model.errorMessage != nil && model.document?.preflightVerified == false, "Native finalization must independently block confirmation")
        model.errorMessage = nil; model.document?.preflightVerified = true; model.completeChecks()
        try expect(model.errorMessage?.contains("Finish the current device check") == true && model.document?.stage == .checks, "Native finalization must independently block advancement")
        transport.emit(.finished(token: request.token, url: request.url, error: nil, successfullyFinished: true))
        _ = try await stop.value
        await model.capture.shutDown()
    }

    static func verifyAssistedReviewGuard(root: URL, fixture: URL, duration: Double) throws {
        let model = try startParticipant(at: root.appendingPathComponent("assisted-review"), code: "ASSISTED-REVIEW", choice: "assisted")
        _ = try appendFixture(to: model, fixture: fixture, questionID: model.currentQuestion!.id, role: .interview, duration: duration)
        model.cluelyStoppedForReview = false
        model.finishReview()
        try expect(model.errorMessage != nil && model.document?.stage == .annotation, "Assisted review must require the participant's Cluely-stopped confirmation")
        try expect(model.document?.questionIndex == 0, "Failed assisted review must not advance the question")
        model.errorMessage = nil
        model.cluelyStoppedForReview = true
        model.finishReview()
        try checkModel(model, "assisted review confirmation")
        try expect(model.document?.stage == .question && model.document?.questionIndex == 1, "Confirmed assisted review must advance normally")
    }

    static func verifyCluelyConfirmationAudit(root: URL) async throws {
        let model = try startParticipant(at: root.appendingPathComponent("cluely-confirmations"), code: "CLUELY-CONFIRM", choice: "assisted")
        model.confirmCluely("ready", true)
        model.confirmCluely("heard_prompt", true)
        model.confirmCluely("started_for_answer", true)
        model.confirmCluely("stopped_for_review", true)
        try expect(model.cluelyReady && model.cluelyHeardPrompt && model.cluelyStartedForAnswer && model.cluelyStoppedForReview, "Known confirmation markers must update their participant-report flags")
        let logURL = model.sessionDirectory!.appendingPathComponent("events.jsonl")
        let events = try String(contentsOf: logURL, encoding: .utf8).split(separator: "\n").map {
            try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any]
        }
        let confirmations = events.filter { ($0["type"] as? String)?.hasPrefix("participant_confirmed_cluely_") == true }
        try expect(confirmations.count == 4, "Each Cluely confirmation must have an audit event")
        try expect(confirmations.allSatisfy { ($0["details"] as? [String: Any])?["verification"] as? String == "participant_report_not_automatic_state_detection" }, "Audit events must identify Cluely state as participant report")
        await model.startAnswer(role: .interview)
        try expect(model.errorMessage?.contains("device checks") == true, "Unprepared hardware must trigger checks before the assisted start gate")
        try expect(model.document?.stage == .checks && model.document?.resumeStageAfterChecks == .question, "Assisted answer with unprepared hardware must retain its next-question stage")
        try expect(!model.recording && model.document?.activeRecording == nil, "A Cluely confirmation alone must never start unprepared capture")
        try expect(!model.cluelyReady && !model.cluelyHeardPrompt && !model.cluelyStartedForAnswer && !model.cluelyStoppedForReview, "Fresh device checks must clear stale Cluely confirmations")
    }

    static func verifyCustomLabelRoundTrip(root: URL, fixture: URL, duration: Double) throws {
        let directory = root.appendingPathComponent("custom-label")
        let model = try startParticipant(at: directory, code: "CUSTOM-LABEL", choice: "unassisted")
        _ = try appendFixture(to: model, fixture: fixture, questionID: model.currentQuestion!.id, role: .interview, duration: duration)
        let wording = "I compared \"two options\" — then revised my estimate."
        model.addAnnotation(start: 1, end: 5, labelID: "custom-participant-wording", text: wording, uncertain: false)
        model.addAnnotation(start: 1, end: 5, labelID: "another-custom-label", text: "Another concurrent description", uncertain: false)
        try checkModel(model, "custom label creation")
        let quoteID = model.reviewResponse!.annotations.first(where: { $0.labelID == "custom-participant-wording" })!.id
        let restored = StudyModel(dataDirectory: directory)
        try checkModel(restored, "custom label restore")
        try expect(restored.reviewResponse?.annotations.first(where: { $0.id == quoteID })?.labelText == wording, "Custom wording and identity must survive persistence unchanged")
        try expect(restored.reviewResponse?.annotations.count == 2, "Different custom category IDs must remain distinct even at the same times")
        try near(restored.eligibleCoverage?.coveredSeconds, 4, "Concurrent custom descriptions must not inflate coverage")
        try expect(restored.reviewResponse?.mediaMetadata == nil, "Older responses without optional capture metadata must remain readable")
    }

    static func verifyResume(root: URL, fixture: URL, duration: Double) throws {
        let root = root.appendingPathComponent("resume")
        let model = try startParticipant(at: root, code: "RESUME-TEST", choice: "assisted")
        let id = model.document!.assignment.participantID
        model.document?.stage = .question
        model.document?.questionIndex = 1
        try model.save()
        let resumed = StudyModel(dataDirectory: root)
        try checkModel(resumed, "resume between questions")
        try expect(resumed.document?.stage == .checks, "Restart between answers must require fresh device checks")
        try expect(resumed.document?.resumeStageAfterChecks == .question, "Restart must remember its intended stage")
        try expect(resumed.document?.questionIndex == 1, "Restart must preserve question position")
        try expect(resumed.document?.assignment.participantID == id && resumed.assisted, "Resume must preserve assisted assignment")

        let draftID = UUID()
        let relative = "recordings/interrupted-\(draftID.uuidString).mov"
        try FileManager.default.copyItem(at: fixture, to: resumed.sessionDirectory!.appendingPathComponent(relative))
        resumed.document?.stage = .question
        resumed.document?.activeRecording = RecordingDraft(
            id: draftID, questionID: "interrupted-question", role: .interview,
            relativeFile: relative, startedAt: Date(), followUpShown: false
        )
        try resumed.save()
        let recovered = StudyModel(dataDirectory: root)
        try checkModel(recovered, "recover interrupted recording")
        try expect(recovered.document?.activeRecording == nil, "Interrupted recording must leave the active slot")
        try expect(recovered.document?.interruptedRecordings.contains(where: { $0.id == draftID }) == true, "Interrupted recording must remain documented")
        try expect(recovered.document?.responses.isEmpty == true, "Interrupted media must not silently become a completed answer")
        try expect(FileManager.default.fileExists(atPath: recovered.sessionDirectory!.appendingPathComponent(relative).path), "Interrupted media must be retained")
        try expect(recovered.document?.stage == .checks, "Recovery must return to device checks")
        try expect(recovered.document?.resumeStageAfterChecks == .question, "Recovery must retain the retry stage")
    }

    static func verifyRestoredAnnotationNeedsChecks(root: URL, fixture: URL, duration: Double) async throws {
        let directory = root.appendingPathComponent("restored-review")
        let original = try startParticipant(at: directory, code: "RESTORED-REVIEW", choice: "unassisted")
        let responseID = try appendFixture(to: original, fixture: fixture, questionID: original.currentQuestion!.id, role: .interview, duration: duration)
        original.addAnnotation(start: 0, end: 6, labelID: "thinking", text: "Thinking", uncertain: false)
        let restored = StudyModel(dataDirectory: directory)
        try checkModel(restored, "restore while annotating")
        try expect(restored.document?.stage == .annotation && restored.reviewResponse?.id == responseID, "Restart during review must preserve the selected answer")
        restored.finishReview()
        try checkModel(restored, "finish restored annotation")
        try expect(restored.document?.stage == .question && restored.document?.questionIndex == 1, "Restored review must retain correct next-question position")
        await restored.startAnswer(role: .interview)
        try expect(restored.errorMessage != nil, "Restarted process must require hardware checks before a new answer")
        try expect(restored.document?.stage == .checks && restored.document?.resumeStageAfterChecks == .question, "Unprepared next question must return to checks with a saved return stage")
        try expect(restored.document?.questionIndex == 1 && restored.document?.responses.count == 1, "Rechecks must not reset progress or create a completed answer")
        try expect(!restored.recording && restored.document?.activeRecording == nil, "Recheck guard must not start a recording")
    }

    static func verifyBoundaryValidation(root: URL, fixture: URL, duration: Double) async throws {
        let directory = root.appendingPathComponent("boundary-validation")
        let model = try startParticipant(at: directory, code: "BOUNDARY-TEST", choice: "unassisted")
        _ = try appendFixture(to: model, fixture: fixture, questionID: model.currentQuestion!.id, role: .interview, duration: duration)
        model.addAnnotation(start: 0, end: 4, labelID: "valid", text: "Valid quote", uncertain: false)
        let valid = model.reviewResponse!.annotations
        let outside = try AnnotationInterval(start: duration - 2, end: duration + 2, labelID: "outside", labelText: "Invalid outside recording")
        model.replaceAnnotations([outside])
        try expect(model.errorMessage != nil, "Undo/redo snapshots must reject out-of-recording intervals")
        try expect(model.reviewResponse?.annotations == valid, "Rejected undo must preserve existing valid annotations")
        model.errorMessage = nil
        model.replaceAnnotations([valid[0], valid[0]])
        try expect(model.errorMessage != nil, "Undo/redo snapshots must reject duplicate annotation identifiers")
        try expect(model.reviewResponse?.annotations == valid, "Rejected duplicate snapshot must preserve valid annotations")
        model.errorMessage = nil
        model.replaceAnnotations(valid)
        try checkModel(model, "restore valid undo snapshot")

        // Corrupt only this isolated fixture to exercise the production loader.
        model.document?.responses[0].annotations = [outside]
        try model.save()
        let stateURL = model.sessionDirectory!.appendingPathComponent("session.json")
        let invalidState = try Data(contentsOf: stateURL)
        let restored = StudyModel(dataDirectory: directory)
        try expect(restored.errorMessage != nil, "Saved intervals extending outside their clip must be reported on restore")
        try expect(restored.document == nil, "Corrupt restored state must not be installed into the live model")
        try expect(restored.mainCoverage == nil, "Invalid restored intervals must not earn global coverage")
        try expect(try Data(contentsOf: stateURL) == invalidState, "Invalid saved state must remain intact for diagnosis")
        await restored.exportSession(revealInFinder: false)
        try expect(restored.exportedURL == nil && restored.errorMessage != nil, "Invalid restored annotations must not be silently exported")
        try expect(try Data(contentsOf: stateURL) == invalidState, "Rejected export must preserve the invalid source state")
    }

    static func verifyClipWeightedCoverage(root: URL) throws {
        let model = try startParticipant(at: root.appendingPathComponent("clip-coverage"), code: "CLIP-COVERAGE", choice: "unassisted")
        // These are declared-timeline boundary inputs, not playback/capture tests.
        let first = try AnnotationInterval(start: 0, end: 4, labelID: "known", labelText: "Known")
        let concurrent = try AnnotationInterval(start: 0, end: 4, labelID: "other", labelText: "Concurrent")
        model.document?.responses = [
            ResponseDocument(id: UUID(), questionID: "short", role: .interview, relativeFile: "recordings/declared-short.mov", duration: 4, startedAt: Date(), annotations: [first, concurrent], followUpShown: true),
            ResponseDocument(id: UUID(), questionID: "long", role: .interview, relativeFile: "recordings/declared-long.mov", duration: 20, startedAt: Date(), annotations: [], followUpShown: true),
            ResponseDocument(id: UUID(), questionID: "practice", role: .practice, relativeFile: "recordings/declared-practice.mov", duration: 100, startedAt: Date(), annotations: [], followUpShown: false),
            ResponseDocument(id: UUID(), questionID: "reading", role: .reading, relativeFile: "recordings/declared-reading.mov", duration: 100, startedAt: Date(), annotations: [], followUpShown: false)
        ]
        try near(model.mainCoverage?.eligibleSeconds, 24, "Global denominator must sum interview clip durations only")
        try near(model.mainCoverage?.coveredSeconds, 4, "Concurrent labels must not inflate clip coverage")
        try near(model.mainCoverage?.fraction, 4.0 / 24.0, "Global coverage must weight by seconds, not average per-clip percentages")
        model.document?.responses[1].annotations = [try AnnotationInterval(start: 0, end: 4, labelID: "known", labelText: "Known")]
        try near(model.mainCoverage?.coveredSeconds, 8, "Same local timestamps in different clips must count independently")
        let invalidShortQuote = try AnnotationInterval(start: 3, end: 8, labelID: "outside", labelText: "Cannot spill into next clip")
        model.document?.responses[0].annotations = [invalidShortQuote]
        try expect(model.mainCoverage == nil, "Out-of-bounds short-clip annotations must not shift into the next clip")
        model.document?.stage = .coverageReview
        model.completeSession()
        try expect(model.errorMessage != nil && model.document?.stage == .coverageReview, "Invalid clip coverage must not complete the study")
    }

    static func verifyExportCaptureGuards(root: URL) async throws {
        let model = try startParticipant(at: root.appendingPathComponent("capture-export-guards"), code: "CAPTURE-EXPORT", choice: "unassisted")
        model.recording = true // State simulation only: the capture engine is never prepared.
        await model.exportSession(revealInFinder: false)
        try expect(model.errorMessage != nil && model.exportedURL == nil, "Active answer recording must block export")
        model.recording = false; model.errorMessage = nil
        model.checkRecording = true
        await model.exportSession(revealInFinder: false)
        try expect(model.errorMessage != nil && model.exportedURL == nil, "Active device-test recording must block export")
        try expect(!FileManager.default.fileExists(atPath: model.dataRoot.appendingPathComponent("Exports").path), "Blocked export must not create output archives")
        model.checkRecording = false
    }

    static func verifyStudyFlow(root: URL, fixture: URL, duration: Double) async throws -> URL {
        let model = try startParticipant(at: root.appendingPathComponent("flow"), code: "FLOW-TEST", choice: "unassisted")
        model.document?.bank.questions = Array(model.document!.bank.questions.prefix(2))
        try expect(model.document?.bank.questions.count == 2, "The test requires two real configured question objects")

        _ = try appendFixture(to: model, fixture: fixture, questionID: "practice", role: .practice, duration: duration)
        model.finishReview()
        try checkModel(model, "finish practice review")
        try expect(model.document?.stage == .question && model.document?.questionIndex == 0, "Practice review must lead to the first question")

        let firstID = try appendFixture(to: model, fixture: fixture, questionID: model.currentQuestion!.id, role: .interview, duration: duration)
        model.addAnnotation(start: 0, end: 5, labelID: "thinking", text: "Thinking", uncertain: false)
        model.addAnnotation(start: 3, end: 10, labelID: "thinking", text: "Thinking", uncertain: false)
        try checkModel(model, "same-label overlap")
        let quotes = model.reviewResponse!.annotations
        try expect(quotes.count == 2, "Overlapping same-label quotes must retain nonduplicate pieces")
        try near(quotes[1].start, 5, "Later quote must be trimmed to the earlier quote's end")
        try near(model.eligibleCoverage?.coveredSeconds, 10, "Same-label overlap must not inflate coverage")
        model.addAnnotation(start: 4, end: 9, labelID: "wording", text: "Choosing wording", uncertain: false)
        model.addAnnotation(start: 10, end: duration, labelID: "uncertain", text: "Cannot remember", uncertain: true)
        try checkModel(model, "concurrent and uncertain annotations")
        try near(model.eligibleCoverage?.coveredSeconds, duration, "Concurrent labels must count time once")
        try near(model.eligibleCoverage?.substantiveSeconds, 10, "Uncertain-only time must remain separate")
        try near(model.eligibleCoverage?.uncertainOnlySeconds, duration - 10, "Uncertain-only seconds must be preserved")

        let beforeInvalid = model.reviewResponse!.annotations
        model.addAnnotation(start: 0, end: 11, labelID: "too-long", text: "Invalid", uncertain: false)
        try expect(model.errorMessage != nil, "Selections over ten seconds must fail")
        try expect(model.reviewResponse!.annotations == beforeInvalid, "Rejected selection must not alter saved annotations")
        model.errorMessage = nil
        model.addAnnotation(start: -1, end: 2, labelID: "outside", text: "Invalid", uncertain: false)
        try expect(model.errorMessage != nil, "Selection outside the recording must fail")
        model.errorMessage = nil

        let editedID = model.reviewResponse!.annotations[0].id
        model.editAnnotation(editedID, start: 0, end: 4, labelID: "custom-reflection", text: "I was reconsidering my assumption", uncertain: false)
        try checkModel(model, "edit annotation")
        try expect(model.reviewResponse?.annotations.first(where: { $0.id == editedID })?.labelText == "I was reconsidering my assumption", "Custom wording must survive an edit")
        let edited = model.reviewResponse!.annotations
        model.removeAnnotation(editedID)
        try expect(model.reviewResponse?.annotations.contains(where: { $0.id == editedID }) == false, "Delete must remove the chosen quote")
        model.replaceAnnotations(edited)
        try checkModel(model, "undo deletion")
        try expect(model.reviewResponse?.annotations == edited, "Undo snapshot must restore quote values")
        model.replaceAnnotations(beforeInvalid)
        try expect(model.reviewResponse?.annotations == beforeInvalid, "Redo/undo uses the production snapshot method")

        let half = try AnnotationInterval(start: 0, end: 6, labelID: "thinking", labelText: "Thinking")
        model.replaceAnnotations([half])
        model.finishReview()
        try checkModel(model, "finish partially annotated first answer")
        try expect(model.document?.stage == .question && model.document?.questionIndex == 1, "Under-80% per-answer review may advance because the target is global")
        let secondID = try appendFixture(to: model, fixture: fixture, questionID: model.currentQuestion!.id, role: .interview, duration: duration)
        model.addAnnotation(start: 0, end: 10, labelID: "wording", text: "Choosing wording", uncertain: false)
        model.finishReview()
        try checkModel(model, "finish second question")
        try expect(model.document?.stage == .reading, "Last question review must lead to the final reading comparison")
        try near(model.mainCoverage?.eligibleSeconds, duration * 2, "Practice must be excluded from global interview coverage")
        try near(model.mainCoverage?.coveredSeconds, 16, "Global coverage must combine the two interview answers")

        _ = try appendFixture(to: model, fixture: fixture, questionID: "reading", role: .reading, duration: duration)
        model.finishReview()
        try expect(model.document?.stage == .coverageReview, "Reading review must lead to the coverage check")
        try near(model.mainCoverage?.eligibleSeconds, duration * 2, "Reading must be excluded from interview coverage")
        model.completeSession()
        try expect(model.errorMessage != nil, "Completion must reject global coverage under80%")
        try expect(model.document?.stage == .coverageReview, "Rejected completion must retain coverage review")
        model.errorMessage = nil
        model.revisit(firstID)
        try expect(model.reviewResponse?.id == firstID && model.document?.stage == .annotation, "Coverage review must reopen the chosen earlier answer")
        model.addAnnotation(start: 6, end: 10, labelID: "thinking", text: "Thinking", uncertain: false)
        model.finishReview()
        try checkModel(model, "finish revisited answer")
        try expect(model.document?.stage == .coverageReview, "Revisited answer must return to coverage review")
        try expect(model.document?.questionIndex == 2, "Revisiting must not advance the question index")
        try expect(model.mainCoverage?.meetsTarget() == true, "Twenty labeled seconds out of24 must meet80%")
        model.completeSession()
        try checkModel(model, "complete globally annotated session")
        try expect(model.document?.stage == .complete, "Completion must reach the final stage")

        let restored = StudyModel(dataDirectory: model.dataRoot)
        try checkModel(restored, "load completed session")
        try expect(restored.document?.stage == .complete, "Completed stage must survive restart")
        try expect(restored.document?.responses.count == 4, "Practice, both answers and reading must survive restart")
        try expect(restored.document?.responses.contains(where: { $0.id == secondID }) == true, "Response identities must survive restart")
        try near(restored.mainCoverage?.coveredSeconds, 20, "Coverage must survive persistence")
        await restored.exportSession(revealInFinder: false)
        try checkModel(restored, "export completed session")
        guard let archive = restored.exportedURL else { throw IntegrationFailure(description: "Export did not produce an archive") }
        try expect(FileManager.default.fileExists(atPath: archive.path), "Exported ZIP must exist")
        return archive
    }

    static func seedUI(root: URL, fixture: URL, duration: Double) throws -> String {
        let active = root.appendingPathComponent("active-session.json")
        guard !FileManager.default.fileExists(atPath: active.path) else {
            return "Existing UI test session preserved; synthetic seed skipped"
        }
        let model = try startParticipant(at: root, code: "SYNTHETIC-UI-\(UUID().uuidString.prefix(8))", choice: "unassisted")
        _ = try appendFixture(to: model, fixture: fixture, questionID: model.currentQuestion!.id, role: .interview, duration: duration)
        model.addAnnotation(start: 0, end: 5, labelID: "thinking", text: "Thinking", uncertain: false)
        model.notice = "Synthetic test fixture. No camera or microphone was used to create this recording."
        try model.save()
        return "Seeded synthetic annotation session at \(root.path)"
    }

    static func main() async {
        do {
            let arguments = CommandLine.arguments
            guard arguments.count >= 3 else {
                throw IntegrationFailure(description: "Usage: model-integration <run-directory> <synthetic-fixture.mov> [ui-data-directory]")
            }
            let root = URL(fileURLWithPath: arguments[1], isDirectory: true)
            let fixture = URL(fileURLWithPath: arguments[2])
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            let asset = AVURLAsset(url: fixture)
            let duration = try await asset.load(.duration).seconds
            let video = try await asset.loadTracks(withMediaType: .video)
            let audio = try await asset.loadTracks(withMediaType: .audio)
            try expect(!video.isEmpty && !audio.isEmpty, "Synthetic fixture must contain both video and audio")
            try expect(abs(duration - 12) < 0.01, "Synthetic fixture must be twelve seconds")
            try verifyLegacyQuestionBank()
            try verifyInterleavedSectionIntroductions()
            try verifyBundledBankSnapshot(root: root)
            try await verifyEntryGuards(root: root)
            try await verifyPreflightReplacement(root: root, fixture: fixture)
            try await verifyPreflightRefreshAndFailure(root: root, fixture: fixture)
            try await verifyPreflightBusyGuards(root: root, fixture: fixture)
            try verifyAssignments(root: root)
            try verifyAssistedReviewGuard(root: root, fixture: fixture, duration: duration)
            try await verifyCluelyConfirmationAudit(root: root)
            try verifyCustomLabelRoundTrip(root: root, fixture: fixture, duration: duration)
            try verifyResume(root: root, fixture: fixture, duration: duration)
            try await verifyRestoredAnnotationNeedsChecks(root: root, fixture: fixture, duration: duration)
            try await verifyBoundaryValidation(root: root, fixture: fixture, duration: duration)
            try verifyClipWeightedCoverage(root: root)
            try await verifyExportCaptureGuards(root: root)
            let archive = try await verifyStudyFlow(root: root, fixture: fixture, duration: duration)
            var receipt: [String: Any] = [
                "status": "passed", "assertions": assertions, "fixture_path": fixture.path,
                "fixture_duration_seconds": duration, "export_path": archive.path,
                "source": "Production StudyModel and StudyCore with synthetic response fixtures",
                "hardware_access": false, "cluely_access": false
            ]
            if arguments.count > 3 {
                receipt["ui_seed"] = try seedUI(root: URL(fileURLWithPath: arguments[3], isDirectory: true), fixture: fixture, duration: duration)
            }
            let data = try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: root.appendingPathComponent("integration-receipt.json"), options: .atomic)
            print("PASS: \(assertions) production-model integration assertions")
            print("Receipt: \(root.appendingPathComponent("integration-receipt.json").path)")
        } catch {
            fputs("FAIL: \(error)\n", stderr)
            exit(1)
        }
    }
}
