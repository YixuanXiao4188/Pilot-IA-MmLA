import AppKit
import AVKit
import Combine
import SwiftUI
import StudyCore

#if !INTEGRATION_TEST
@main
struct InterviewPilotApp: App {
    @NSApplicationDelegateAdaptor(PilotAppDelegate.self) var delegate
    @StateObject private var model = StudyModel()
    var body: some Scene {
        WindowGroup("Interview Pilot") {
            RootView(model: model)
                .frame(minWidth: 1000, minHeight: 760)
                .onAppear {
                    delegate.model = model
                    NSApplication.shared.setActivationPolicy(.regular)
                    NSApplication.shared.activate(ignoringOtherApps: true)
                }
        }.commands { CommandGroup(replacing: .newItem) {} }
    }
}
#endif

@MainActor
final class PilotAppDelegate: NSObject, NSApplicationDelegate {
    weak var model: StudyModel?
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let model else { return .terminateNow }
        if model.recording || model.checkRecording || model.busy {
            let alert = NSAlert()
            alert.messageText = "Finish the current operation before closing"
            alert.informativeText = "Use Finish answer or Stop test so the recording can be saved safely. Your completed answers and annotations are already saved."
            alert.runModal()
            return .terminateCancel
        }
        try? model.save()
        return .terminateNow
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

struct RootView: View {
    @ObservedObject var model: StudyModel
    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Image(systemName: "waveform.and.mic").font(.title2).foregroundStyle(.teal)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Interview Pilot").font(.title3.bold())
                    Text("Record · reflect · annotate").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if let d = model.document {
                    VStack(alignment: .trailing, spacing: 3) {
                        Text(d.assignment.condition.title).font(.callout.bold())
                        Text("\(d.assignment.participantCode) · \(d.assignment.source == .randomized ? "Saved 50/50 draw" : "Researcher assigned")")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Button("Different participant") { Task { await model.differentParticipant() } }
                        .disabled(model.recording || model.checkRecording || model.busy)
                }
            }.padding(22).background(Color(NSColor.controlBackgroundColor))
            if model.document?.bank.isPlaceholder == true {
                Label("Development build · Placeholder questions · Use researcher-approved study materials before collection", systemImage: "wrench.and.screwdriver")
                    .font(.caption).frame(maxWidth: .infinity).padding(8).background(.yellow.opacity(0.13))
            }
            if let notice = model.notice {
                HStack {
                    Text(notice).font(.callout)
                    Spacer()
                    Button { model.notice = nil } label: { Image(systemName: "xmark") }.buttonStyle(.plain)
                }.padding(12).background(.teal.opacity(0.09))
            }
            Group {
                if let d = model.document {
                    switch d.stage {
                    case .checks: ChecksView(model: model, capture: model.capture)
                    case .practice: AnswerView(model: model, capture: model.capture, role: .practice)
                    case .question: AnswerView(model: model, capture: model.capture, role: .interview)
                    case .annotation: AnnotationEditor(model: model)
                    case .reading: AnswerView(model: model, capture: model.capture, role: .reading)
                    case .coverageReview: CoverageReviewView(model: model)
                    case .complete: CompletionView(model: model)
                    }
                } else { AssignmentView(model: model) }
            }.frame(maxWidth: .infinity, maxHeight: .infinity)
            HStack {
                Image(systemName: "internaldrive")
                Text("Saved on this Mac · No automatic upload")
                Spacer()
                if model.recording || model.checkRecording { Label("Recording", systemImage: "record.circle.fill").foregroundStyle(.red) }
                if model.busy { ProgressView().controlSize(.small) }
            }.font(.caption).foregroundStyle(.secondary).padding(12)
        }
        .alert("Please check", isPresented: Binding(get: { model.errorMessage != nil }, set: { if !$0 { model.errorMessage = nil } })) {
            Button("OK") { model.errorMessage = nil }
        } message: { Text(model.errorMessage ?? "") }
        .onReceive(model.capture.$isRecording.removeDuplicates()) { active in
            if !active { model.handleUnexpectedCaptureStop() }
        }
    }
}

struct AssignmentView: View {
    @ObservedObject var model: StudyModel
    @State private var introductionBank: QuestionBank?
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                Text("Let’s set up your session").font(.largeTitle.bold())
                if let opening = introductionBank?.openingText {
                    Text(opening).frame(maxWidth: .infinity, alignment: .leading)
                }
                Text("Use the condition your researcher assigned. If you have no assignment, the app makes one 50/50 draw and saves it for this participant code.")
                    .font(.title3).foregroundStyle(.secondary)
                GroupBox("Participant code") {
                    VStack(alignment: .leading, spacing: 8) {
                        TextField("For example: P01", text: $model.participantCode).textFieldStyle(.roundedBorder)
                            .accessibilityIdentifier("participantCode")
                        Text("Use the same code to resume. Do not enter your name or email.").font(.caption).foregroundStyle(.secondary)
                    }.padding(10)
                }
                GroupBox("What did the researcher assign?") {
                    Picker("Assignment", selection: $model.assignmentChoice) {
                        Text("Assigned to use Cluely").tag("assisted")
                        Text("Assigned to answer without external assistance").tag("unassisted")
                        Text("No assignment — choose for me with a 50/50 draw").tag("unassigned")
                    }.pickerStyle(.radioGroup).labelsHidden().padding(12)
                }
                Text("A 50/50 draw does not guarantee exactly equal group sizes. A saved assignment is reused on this Mac; selecting another option later does not reroll it.")
                    .font(.callout).foregroundStyle(.secondary)
                Toggle("I have received the study information and agree to the explained camera and microphone recording.", isOn: $model.consented)
                Text("This prototype stores identifiable video and audio locally. In the assisted condition, Cluely processes audio under its own account and permissions. This screen does not replace researcher-approved consent.")
                    .font(.caption).foregroundStyle(.secondary)
                Button("Save assignment and continue") { model.beginParticipant() }
                    .buttonStyle(.borderedProminent).controlSize(.large)
                    .disabled(model.participantCode.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !model.consented)
                    .accessibilityIdentifier("saveAssignment")
            }.padding(32).frame(maxWidth: 760)
        }
        .task { introductionBank = try? QuestionBank.load(from: model.dataRoot) }
    }
}

struct ChecksView: View {
    @ObservedObject var model: StudyModel
    @ObservedObject var capture: CaptureEngine
    private var conditionInstructions: String? {
        model.assisted ? model.document?.bank.assistedInstructions : model.document?.bank.unassistedInstructions
    }
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text("Check your setup").font(.largeTitle.bold())
                if let instructions = conditionInstructions {
                    GroupBox(model.assisted ? "Your condition: use Cluely" : "Your condition: no external assistance") {
                        Text(instructions).frame(maxWidth: .infinity, alignment: .leading).padding(8)
                    }
                }
                Text("Use headphones. Keep your face and shoulders visible, and use the same setup throughout.").foregroundStyle(.secondary)
                HStack(alignment: .top, spacing: 24) {
                    VStack(alignment: .leading, spacing: 12) {
                        CameraPreview(engine: capture).frame(width: 360, height: 235).background(.black).clipShape(RoundedRectangle(cornerRadius: 12))
                        Button(capture.isReady ? "Refresh camera and microphone" : "Allow camera and microphone") { Task { await model.prepareDevices() } }
                            .disabled(model.busy || model.checkRecording)
                        if capture.isReady { Label("Camera and microphone connected", systemImage: "checkmark.circle.fill").foregroundStyle(.teal) }
                        if let error = capture.errorMessage {
                            Text(error).foregroundStyle(.red).font(.callout)
                            if capture.permissionState == .denied {
                                HStack {
                                    Button("Camera settings") { model.openPrivacySettings("Camera") }
                                    Button("Microphone settings") { model.openPrivacySettings("Microphone") }
                                }
                            }
                        }
                    }
                    VStack(alignment: .leading, spacing: 14) {
                        Text("1. Record a short test").font(.headline)
                        Text("Say a sentence, then stop and replay the test to check both picture and speech.")
                        Button(model.checkRecording ? "Stop test" : "Record test") { Task { await model.toggleCheckRecording() } }
                            .disabled(!capture.isReady || model.busy)
                        if let url = model.checkURL { ClipPlayer(url: url).frame(height: 180) }
                        Toggle("I replayed the test: picture and speech are clear", isOn: Binding(get: { model.document?.preflightVerified ?? false }, set: model.confirmPreflight))
                            .disabled(model.checkURL == nil || model.busy || model.checkRecording || !capture.isReady)
                    }
                }
                if model.assisted {
                    GroupBox("2. Check Cluely") {
                        VStack(alignment: .leading, spacing: 12) {
                            Text("Use the free Cluely account and settings specified by your researcher. Cluely runs in its own window alongside this app.")
                            HStack {
                                Button("Open Cluely / download") { model.openCluely() }
                                Button("Play a test prompt") { model.speak("This is a study audio check. What are two ways to organize a busy day?") }
                            }
                            Toggle("Cluely is signed in, started, and has microphone and system-audio permissions", isOn: Binding(get: { model.cluelyReady }, set: { model.confirmCluely("ready", $0) }))
                            Toggle("Cluely heard the test prompt and my voice, and returned a suggestion", isOn: Binding(get: { model.cluelyHeardPrompt }, set: { model.confirmCluely("heard_prompt", $0) }))
                            Text("These are participant-confirmed checks. This prototype does not automatically verify Cluely account status or import its records.").font(.caption).foregroundStyle(.secondary)
                        }.padding(10)
                    }
                } else {
                    Label("Your interview condition uses no external assistance. Keep Cluely and other assistance tools stopped.", systemImage: "person.crop.circle")
                        .padding(12).background(.teal.opacity(0.08)).clipShape(RoundedRectangle(cornerRadius: 8))
                }
                Button("Continue to practice") { model.completeChecks() }.buttonStyle(.borderedProminent).controlSize(.large)
                    .disabled(model.busy || model.checkRecording || !capture.isReady || model.checkURL == nil || model.document?.preflightVerified != true || (model.assisted && (!model.cluelyReady || !model.cluelyHeardPrompt)))
            }.padding(30)
        }
    }
}

struct AnswerView: View {
    @ObservedObject var model: StudyModel
    @ObservedObject var capture: CaptureEngine
    var role: ResponseRole
    @State private var readingConfirmed = false
    private var prompt: String {
        if role == .practice { return "Practice: Describe how you would plan a free afternoon. Explain your choice. This recording is excluded from the main interview analysis." }
        if role == .reading { return model.document?.bank.readingPrompt ?? "" }
        return model.currentQuestion?.prompt ?? ""
    }
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                Text(role == .practice ? "Practice the workflow" : role == .reading ? "Final reading comparison" : "Question \((model.document?.questionIndex ?? 0) + 1) of \(model.document?.bank.questions.count ?? 0)")
                    .font(.largeTitle.bold())
                if role == .interview, let q = model.currentQuestion {
                    Text(q.sectionTitle ?? q.kind).font(.callout).foregroundStyle(.secondary)
                    if let introduction = model.document?.bank.sectionIntroduction(at: model.document?.questionIndex ?? 0) {
                        GroupBox("\(q.sectionTitle ?? q.kind): instructions") {
                            Text(introduction).frame(maxWidth: .infinity, alignment: .leading).padding(8)
                        }
                    }
                }
                if !capture.isReady {
                    Label("Reconnect the recording devices to resume.", systemImage: "video.badge.exclamationmark")
                    Button("Repeat equipment checks") {
                        model.requireChecks(returningTo: role == .practice ? .practice : role == .reading ? .reading : .question)
                    }.disabled(model.busy)
                }
                if let error = capture.errorMessage { Text(error).foregroundStyle(.red).font(.callout) }
                HStack(alignment: .top, spacing: 24) {
                    VStack(alignment: .leading, spacing: 16) {
                        if model.recording {
                            Text(prompt).font(.title2).textSelection(.enabled)
                        } else {
                            Text("The question appears after recording starts.").font(.title2).foregroundStyle(.secondary)
                        }
                        if model.recording && role == .interview, let q = model.currentQuestion, q.mediaFile != nil, let url = model.promptMediaURL(q) {
                            ClipPlayer(url: url, autoPlay: true).frame(minHeight: 220)
                        }
                        if model.recording && role == .reading {
                            Text(model.document?.bank.readingText ?? "").font(.title3).padding(20)
                                .frame(maxWidth: .infinity, alignment: .leading).background(.teal.opacity(0.07)).clipShape(RoundedRectangle(cornerRadius: 12))
                        }
                        if model.recording {
                            Button("Read prompt aloud") { model.speak(prompt) }
                            if role == .interview, let follow = model.currentQuestion?.followUp {
                                if model.followUpShown {
                                    Divider(); Text("Follow-up").font(.headline); Text(follow).font(.title2)
                                    Button("Read follow-up aloud") { model.speak(follow) }
                                } else { Button("Show follow-up") { model.showFollowUp() } }
                            }
                        }
                    }.frame(maxWidth: .infinity, alignment: .leading)
                    CameraPreview(engine: capture).frame(width: 260, height: 180).background(.black).clipShape(RoundedRectangle(cornerRadius: 12))
                }
                if !model.recording {
                    Text("When you are ready, start recording. The prompt stays visible. Finish your answer and any follow-up before moving to replay.").foregroundStyle(.secondary)
                    if role == .reading {
                        Toggle("Cluely is stopped. I will use only the provided reference text.", isOn: $readingConfirmed)
                    } else if model.assisted {
                        Text("In Cluely, start a new session for this answer. Keep its window in the location agreed with your researcher.").foregroundStyle(.secondary)
                        Button("Open Cluely") { model.openCluely() }
                        Toggle("Cluely is started for this answer", isOn: Binding(get: { model.cluelyStartedForAnswer }, set: { model.confirmCluely("started_for_answer", $0) }))
                    }
                    Button("Start recording") { Task { await model.startAnswer(role: role) } }
                        .buttonStyle(.borderedProminent).controlSize(.large)
                        .disabled(model.busy || !capture.isReady || (role == .reading && !readingConfirmed) || (model.assisted && role != .reading && !model.cluelyStartedForAnswer))
                } else {
                    Label("Camera and microphone are recording this answer", systemImage: "record.circle.fill").foregroundStyle(.red)
                    Button("Finish answer and review") { Task { await model.finishAnswer() } }
                        .buttonStyle(.borderedProminent).controlSize(.large).disabled(model.busy)
                }
            }.padding(30)
        }.id("\(role.rawValue)-\(model.document?.questionIndex ?? 0)")
        .onChange(of: model.recording) { active in
            if active { model.log("prompt_displayed", ["role": role.rawValue, "question_id": model.document?.activeRecording?.questionID ?? "unknown"]) }
        }
    }
}

struct ClipPlayer: View {
    let url: URL
    var autoPlay = false
    @State private var player: AVPlayer?
    var body: some View {
        NativeMoviePlayer(player: player)
            .onAppear { player = AVPlayer(url: url); if autoPlay { player?.play() } }
            .onDisappear { player?.pause(); player = nil }
            .onChange(of: url) { value in player?.pause(); player = AVPlayer(url: value) }
    }
}

struct CoverageReviewView: View {
    @ObservedObject var model: StudyModel
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                Text("Check your interview coverage").font(.largeTitle.bold())
                Text("Cover at least 80% of the interview recordings overall. Practice and the reading comparison are separate. Revisit any answer to fill gaps or edit quotes.")
                    .font(.title3).foregroundStyle(.secondary)
                if let coverage = model.mainCoverage {
                    ProgressView(value: coverage.fraction)
                    Text(String(format: "%.0f%% covered overall · %.0f%% substantive labels · %.1f seconds uncertainty-only", coverage.fraction * 100, coverage.substantiveFraction * 100, coverage.uncertainOnlySeconds))
                        .font(.headline)
                }
                ForEach(model.document?.responses.filter { $0.role == .interview } ?? []) { response in
                    let range = try? TimeRange(start: 0, end: response.duration)
                    let coverage = AnnotationNormalizer.coverage(of: response.annotations, within: range.map { [$0] } ?? [])
                    HStack {
                        VStack(alignment: .leading) {
                            Text(response.questionID).font(.headline)
                            Text(String(format: "%.0f%% covered · %.1f seconds", coverage.fraction * 100, response.duration)).font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button("Review answer") { model.revisit(response.id) }
                    }.padding(14).background(Color(NSColor.controlBackgroundColor)).clipShape(RoundedRectangle(cornerRadius: 8))
                }
                Text("Keep uncertainty honest. A Cannot remember quote counts as reviewed coverage and is reported separately from substantive labels.").font(.callout).foregroundStyle(.secondary)
                Button("Finish session") { model.completeSession() }.buttonStyle(.borderedProminent).controlSize(.large)
                    .disabled(model.mainCoverage?.meetsTarget() != true)
            }.padding(30)
        }
    }
}

struct CompletionView: View {
    @ObservedObject var model: StudyModel
    var body: some View {
        VStack(alignment: .leading, spacing: 22) {
            Image(systemName: "checkmark.circle.fill").font(.system(size: 48)).foregroundStyle(.teal)
            Text("Your session is saved").font(.largeTitle.bold())
            Text("The reading comparison and interview review are complete. Export the study file and return it using the method your researcher provided.").font(.title3).foregroundStyle(.secondary)
            if let d = model.document {
                Text("\(d.responses.filter { $0.role == .interview }.count) interview answers · \(d.responses.reduce(0) { $0 + $1.annotations.count }) annotation intervals")
            }
            if let coverage = model.mainCoverage { Text(String(format: "Interview coverage: %.0f%% · substantive labels: %.0f%%", coverage.fraction * 100, coverage.substantiveFraction * 100)) }
            Text("The export contains identifiable camera and microphone recordings. It stays on this Mac until you choose to send it.").font(.callout)
            Button("Export study ZIP") { Task { await model.exportSession() } }.buttonStyle(.borderedProminent).controlSize(.large).disabled(model.busy)
            if let url = model.exportedURL {
                Text(url.lastPathComponent).font(.caption).textSelection(.enabled)
                Button("Show exported file") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
            }
        }.padding(40).frame(maxWidth: 780, alignment: .leading)
    }
}
