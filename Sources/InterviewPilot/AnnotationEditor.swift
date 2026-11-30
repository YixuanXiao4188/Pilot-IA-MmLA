import AVKit
import SwiftUI
import StudyCore

struct ParticipantLabel: Identifiable {
    var id: String
    var title: String
    var uncertain = false
    static let defaults = [
        Self(id: "taking-in", title: "Taking in information"),
        Self(id: "remembering", title: "Remembering information"),
        Self(id: "working-out", title: "Working out an answer"),
        Self(id: "wording", title: "Choosing wording"),
        Self(id: "following", title: "Following existing wording"),
        Self(id: "mixed", title: "Mixed / concurrent activity"),
        Self(id: "uncertain", title: "Cannot remember", uncertain: true),
        Self(id: "custom", title: "My own label…")
    ]
}

struct AnnotationEditor: View {
    @ObservedObject var model: StudyModel
    @State private var player: AVPlayer?
    @State private var observer: Any?
    @State private var playhead = 0.0
    @State private var selectionStart = 0.0
    @State private var selectionEnd = 0.0
    @State private var selectedLabel = "working-out"
    @State private var customText = ""
    @State private var editingID: UUID?
    @State private var undoStack: [[AnnotationInterval]] = []
    @State private var redoStack: [[AnnotationInterval]] = []

    private var response: ResponseDocument? { model.reviewResponse }
    private var duration: Double { response?.duration ?? 0 }
    private var annotations: [AnnotationInterval] { response?.annotations ?? [] }
    private var selectionValid: Bool {
        selectionStart.isFinite && selectionEnd.isFinite && selectionStart >= 0 && selectionEnd > selectionStart && selectionEnd - selectionStart <= 10.000000001 && selectionEnd <= duration && (selectedLabel != "custom" || !customText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("What were you doing?").font(.largeTitle.bold())
                        Text("Replay your answer. Quote intervals of up to 10 seconds and label your activity. Labels may overlap; use Cannot remember when uncertain.")
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    VStack(alignment: .trailing) {
                        Text(String(format: "%.0f%% covered", (model.eligibleCoverage?.fraction ?? 0) * 100)).font(.title2.bold()).foregroundStyle(.teal)
                        Text("Target: 80% of interview time overall").font(.caption).foregroundStyle(.secondary)
                    }
                }
                if model.assisted && response?.role != .reading {
                    GroupBox {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("In Cluely, choose End Session / Stop before replay. Hiding its window does not stop it listening.")
                            Button("Open Cluely") { model.openCluely() }
                            Toggle("I ended the Cluely session for this review", isOn: Binding(get: { model.cluelyStoppedForReview }, set: { model.confirmCluely("stopped_for_review", $0) }))
                        }.padding(8)
                    }
                }
                HStack(alignment: .top, spacing: 22) {
                    VStack(alignment: .leading, spacing: 10) {
                        NativeMoviePlayer(player: player, controlsEnabled: canReview).frame(minHeight: 260).background(.black)
                            .disabled(!canReview)
                        HStack {
                            Button { togglePlayback() } label: { Label("Play / pause", systemImage: "playpause.fill") }
                            Text("\(clock(playhead)) / \(clock(duration))").font(.system(.caption, design: .monospaced))
                            Spacer()
                            Button("Next uncovered interval") { nextGap() }
                        }.disabled(!canReview)
                        Slider(value: Binding(get: { min(max(playhead, 0), max(duration, 0.01)) }, set: seek), in: 0...max(duration, 0.01))
                            .disabled(!canReview)
                        QuoteTimeline(duration: duration, annotations: annotations, start: selectionStart, end: selectionEnd, seek: seek).frame(height: 48)
                        Text("Colored time is covered. The outlined interval is your current selection. Overlaps count once.")
                            .font(.caption).foregroundStyle(.secondary)
                    }.frame(maxWidth: .infinity)
                    VStack(alignment: .leading, spacing: 13) {
                        Text("Quote a moment").font(.headline)
                        HStack {
                            Button("Set start here") { selectionStart = min(playhead, max(0, duration - 0.01)); selectionEnd = min(duration, selectionStart + 10) }
                            Button("Set end here") { selectionEnd = min(duration, min(playhead, selectionStart + 10)) }
                        }
                        HStack {
                            VStack(alignment: .leading) { Text("Start (seconds)").font(.caption); TextField("Start", value: $selectionStart, format: .number.precision(.fractionLength(2))).textFieldStyle(.roundedBorder) }
                            VStack(alignment: .leading) { Text("End (seconds)").font(.caption); TextField("End", value: $selectionEnd, format: .number.precision(.fractionLength(2))).textFieldStyle(.roundedBorder) }
                        }
                        Text(String(format: "Selection: %.2f seconds · maximum 10", max(0, selectionEnd - selectionStart))).font(.caption).foregroundStyle(selectionValid ? Color.secondary : Color.orange)
                        Picker("Activity", selection: $selectedLabel) {
                            ForEach(ParticipantLabel.defaults) { label in Text(label.title).tag(label.id) }
                        }.pickerStyle(.menu)
                        if selectedLabel == "custom" { TextField("Describe your activity", text: $customText).textFieldStyle(.roundedBorder) }
                        Button(editingID == nil ? "Save quote" : "Update quote") { saveQuote() }.buttonStyle(.borderedProminent).keyboardShortcut("s", modifiers: [.command, .shift])
                            .disabled(!selectionValid || !canReview)
                        if editingID != nil { Button("Cancel edit") { editingID = nil } }
                        Button("Continue with the same label") { continueQuote() }.disabled(selectionEnd >= duration || !canReview)
                        Text("Adjacent quotes stay separate. For the same label, an earlier interval keeps its overlap; the later quote keeps only new time.")
                            .font(.caption).foregroundStyle(.secondary)
                        HStack {
                            Button("Undo") { undo() }.disabled(undoStack.isEmpty)
                            Button("Redo") { redo() }.disabled(redoStack.isEmpty)
                        }
                    }.frame(width: 310).disabled(!canReview)
                }
                if let coverage = model.eligibleCoverage {
                    ProgressView(value: coverage.fraction)
                    Text(String(format: "Unique covered time: %.1f / %.1f seconds · substantive labels: %.0f%% · uncertainty-only: %.1f seconds", coverage.coveredSeconds, coverage.eligibleSeconds, coverage.substantiveFraction * 100, coverage.uncertainOnlySeconds))
                        .font(.caption).foregroundStyle(.secondary)
                }
                if annotations.isEmpty { Text("No quotes saved yet. Start with the first moment you can describe.").foregroundStyle(.secondary) }
                else {
                    VStack(spacing: 0) {
                        ForEach(annotations) { quote in
                            HStack {
                                Button("\(clock(quote.start)) – \(clock(quote.end))") { seek(quote.start) }.buttonStyle(.link)
                                    .frame(width: 160, alignment: .leading)
                                Text(quote.labelText).frame(maxWidth: .infinity, alignment: .leading)
                                if quote.isUncertain { Text("Uncertain").font(.caption).foregroundStyle(.secondary) }
                                Button("Edit") { edit(quote) }
                                Button { checkpoint(); model.removeAnnotation(quote.id) } label: { Image(systemName: "trash") }
                                    .help("Remove this quote")
                            }.padding(9)
                            Divider()
                        }
                    }.background(Color(NSColor.controlBackgroundColor)).clipShape(RoundedRectangle(cornerRadius: 8))
                }
                HStack {
                    Text("Changes save automatically. Review quality matters; uncertain memories can be labeled honestly.").font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button(model.document?.reviewReturnsToCoverage == true || response?.role == .reading ? "Save and check overall coverage" : "Save review and continue") {
                        player?.pause(); model.finishReview()
                    }.buttonStyle(.borderedProminent).controlSize(.large)
                        .disabled(!canReview)
                }
            }.padding(26)
        }
        .onAppear { configurePlayer() }
        .onDisappear { releasePlayer() }
        .onChange(of: response?.id) { _ in releasePlayer(); configurePlayer() }
        .onChange(of: canReview) { allowed in if !allowed { player?.pause() } }
    }

    private var canReview: Bool { !model.assisted || response?.role == .reading || model.cluelyStoppedForReview }
    private func configurePlayer() {
        guard let response, let url = model.mediaURL(response.relativeFile) else { return }
        player = AVPlayer(url: url); selectionStart = 0; selectionEnd = min(10, response.duration)
        playhead = 0; undoStack = []; redoStack = []; editingID = nil
        observer = player?.addPeriodicTimeObserver(forInterval: CMTime(seconds: 0.1, preferredTimescale: 600), queue: .main) { time in
            if time.seconds.isFinite { playhead = time.seconds }
        }
    }
    private func releasePlayer() {
        player?.pause()
        if let observer { player?.removeTimeObserver(observer) }
        observer = nil; player = nil
    }
    private func seek(_ value: Double) {
        guard value.isFinite else { return }
        playhead = min(max(0, value), duration)
        player?.seek(to: CMTime(seconds: playhead, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
    }
    private func checkpoint() { undoStack.append(annotations); redoStack = [] }
    private func togglePlayback() {
        guard canReview else { return }
        if player?.rate == 0 {
            if playhead >= duration - 0.05 { seek(0) }
            player?.play()
        } else { player?.pause() }
    }
    private func saveQuote() {
        guard selectionValid else { return }
        checkpoint()
        guard let label = ParticipantLabel.defaults.first(where: { $0.id == selectedLabel }) else { return }
        let text = label.id == "custom" ? customText.trimmingCharacters(in: .whitespacesAndNewlines) : label.title
        // Distinct custom wordings are distinct labels; no inferred semantic merging.
        let labelID = label.id == "custom" ? "custom:\(text)" : label.id
        if let id = editingID {
            model.editAnnotation(id, start: selectionStart, end: selectionEnd, labelID: labelID, text: text, uncertain: label.uncertain)
            editingID = nil
        } else { model.addAnnotation(start: selectionStart, end: selectionEnd, labelID: labelID, text: text, uncertain: label.uncertain) }
    }
    private func edit(_ quote: AnnotationInterval) {
        editingID = quote.id; selectionStart = quote.start; selectionEnd = quote.end
        selectedLabel = ParticipantLabel.defaults.contains(where: { $0.id == quote.labelID }) ? quote.labelID : "custom"
        customText = quote.labelText; seek(quote.start)
    }
    private func continueQuote() {
        editingID = nil
        selectionStart = selectionEnd; selectionEnd = min(duration, selectionStart + 10); seek(selectionStart)
    }
    private func undo() {
        guard let previous = undoStack.popLast() else { return }
        redoStack.append(annotations); model.replaceAnnotations(previous)
    }
    private func redo() {
        guard let next = redoStack.popLast() else { return }
        undoStack.append(annotations); model.replaceAnnotations(next)
    }
    private func nextGap() {
        let values = annotations.sorted { $0.start < $1.start }; var cursor = 0.0
        for value in values {
            if value.start > cursor + 0.001 { break }
            cursor = max(cursor, value.end)
        }
        selectionStart = min(cursor, max(0, duration - 0.01)); selectionEnd = min(duration, selectionStart + 10); seek(selectionStart)
    }
    private func clock(_ time: Double) -> String {
        let safe = time.isFinite ? max(0, time) : 0
        return String(format: "%02d:%05.2f", Int(safe) / 60, safe.truncatingRemainder(dividingBy: 60))
    }
}

struct QuoteTimeline: View {
    var duration: Double
    var annotations: [AnnotationInterval]
    var start: Double
    var end: Double
    var seek: (Double) -> Void
    var body: some View {
        GeometryReader { geometry in
            let scale = geometry.size.width / max(duration, 0.01)
            let safeStart = start.isFinite ? min(duration, max(0, start)) : 0
            let safeEnd = end.isFinite ? min(duration, max(safeStart, end)) : safeStart
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 5).fill(Color.secondary.opacity(0.12))
                ForEach(annotations) { quote in
                    Rectangle().fill(quote.isUncertain ? Color.orange.opacity(0.45) : Color.teal.opacity(0.45))
                        .frame(width: max(1, (quote.end - quote.start) * scale), height: 26).offset(x: quote.start * scale)
                }
                Rectangle().stroke(Color.accentColor, lineWidth: 2).frame(width: max(1, (safeEnd - safeStart) * scale), height: 38).offset(x: safeStart * scale)
            }.contentShape(Rectangle()).gesture(DragGesture(minimumDistance: 0).onChanged { value in seek(max(0, min(duration, value.location.x / scale))) })
        }
    }
}
