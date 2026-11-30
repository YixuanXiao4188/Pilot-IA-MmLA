import AppKit
import AVFoundation
import CoreMedia
import CoreVideo
import Foundation

private enum TestFailure: Error, CustomStringConvertible {
    case failed(String)
    var description: String { switch self { case .failed(let value): return value } }
}
private func expect(_ value: Bool, _ description: String) throws {
    if !value { throw TestFailure.failed(description) }
}

private final class ControlledTransport: CaptureTransport, @unchecked Sendable {
    struct Start { let url: URL; let token: UUID }
    let session = AVCaptureSession() // No devices/inputs; never started.
    var onEvent: ((CaptureTransportEvent) -> Void)?
    private let lock = NSLock()
    private var starts: [Start] = []
    private var stops: [UUID] = []
    private var generations: [UUID] = []
    private var shutdowns = 0
    var preparationError: Error?
    var holdPreparation = false
    private var pendingPreparation: CheckedContinuation<CaptureDeviceInfo, Error>?
    var lastStart: Start? { locked { starts.last } }
    var startCount: Int { locked { starts.count } }
    var stopTokens: [UUID] { locked { stops } }
    var lastGeneration: UUID? { locked { generations.last } }
    var prepareCount: Int { locked { generations.count } }
    var shutdownCount: Int { locked { shutdowns } }
    private func locked<T>(_ body: () throws -> T) rethrows -> T { lock.lock(); defer { lock.unlock() }; return try body() }
    func prepare(generation: UUID) async throws -> CaptureDeviceInfo {
        try await withCheckedThrowingContinuation { continuation in
            locked {
                generations.append(generation)
                if holdPreparation { pendingPreparation = continuation }
                else if let preparationError { continuation.resume(throwing: preparationError) }
                else { continuation.resume(returning: CaptureDeviceInfo(camera: "Synthetic camera", microphone: "Synthetic microphone")) }
            }
        }
    }
    func finishPreparation() {
        let pending = locked { let value = pendingPreparation; pendingPreparation = nil; return value }
        pending?.resume(returning: CaptureDeviceInfo(camera: "Synthetic camera", microphone: "Synthetic microphone"))
    }
    func startRecording(to url: URL, token: UUID) { locked { starts.append(Start(url: url, token: token)) } }
    func stopRecording(token: UUID) { locked { stops.append(token) } }
    func shutDown() async { locked { shutdowns += 1 } }
    func emit(_ event: CaptureTransportEvent) { onEvent?(event) }
}

@MainActor
private final class DeferredValidation {
    var requests: [(URL, Double?, String?, CheckedContinuation<RecordingResult, Error>)] = []
    func validate(_ url: URL, _ started: Double?, _ warning: String?) async throws -> RecordingResult {
        try await withCheckedThrowingContinuation { requests.append((url, started, warning, $0)) }
    }
    func resolveFirst(duration: Double = 1) {
        let value = requests.removeFirst()
        value.3.resume(returning: RecordingResult(url: value.0, duration: duration,
            startedAtUptime: value.1, hasVideo: true, hasAudio: true, warning: value.2))
    }
}

/// A capture graph with independently controlled device and complete-graph
/// capabilities. Like a real empty AVCaptureSession, the empty graph advertises
/// presets that the eventual camera may not support. Adding that camera under
/// an incompatible preset fails, reproducing the 720p-camera setup regression
/// without opening a camera or replacing the production preset policy.
private final class ControlledPresetGraph {
    enum Failure: Error { case incompatibleInput, injectedAddFailure }
    let cameraPresets: [AVCaptureSession.Preset]
    let populatedPresets: [AVCaptureSession.Preset]
    var emptyPresets: [AVCaptureSession.Preset] = [.high, .hd1280x720, .hd1920x1080]
    var preset: AVCaptureSession.Preset
    var populated = false
    var addCount = 0
    var presetAtAddition: AVCaptureSession.Preset?
    var changes: [AVCaptureSession.Preset] = []
    var invalidPopulatedSelections: [AVCaptureSession.Preset] = []
    var rejectAddition = false

    init(cameraPresets: [AVCaptureSession.Preset], populatedPresets: [AVCaptureSession.Preset],
         initialPreset: AVCaptureSession.Preset = .high) {
        self.cameraPresets = cameraPresets; self.populatedPresets = populatedPresets
        self.preset = initialPreset
    }

    func configure() throws {
        try CaptureSessionPresetPolicy.configure(
            cameraSupports: { self.cameraPresets.contains($0) },
            sessionSupports: { (self.populated ? self.populatedPresets : self.emptyPresets).contains($0) },
            setPreset: { value in
                if self.populated && (!self.cameraPresets.contains(value) || !self.populatedPresets.contains(value)) {
                    self.invalidPopulatedSelections.append(value)
                }
                self.preset = value; self.changes.append(value)
            },
            addInputsAndOutput: {
                self.addCount += 1; self.presetAtAddition = self.preset
                guard self.cameraPresets.contains(self.preset), self.emptyPresets.contains(self.preset) else {
                    throw Failure.incompatibleInput
                }
                if self.rejectAddition { throw Failure.injectedAddFailure }
                self.populated = true
            })
    }
}

@main
private struct CaptureIntegrationTests {
    @MainActor static var passed = 0
    @MainActor static var failed: [String] = []
    @MainActor static var directory: URL!

    @MainActor static func main() async {
        directory = CommandLine.arguments.count > 1 ? URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
            : FileManager.default.temporaryDirectory.appendingPathComponent("InterviewPilotCaptureTests-\(UUID().uuidString)")
        do { try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true) }
        catch { print("FAIL fixture directory: \(error)"); exit(1) }

        await test("720p-only camera is added before empty-graph 1080p can be selected") {
            let graph = ControlledPresetGraph(cameraPresets: [.high, .hd1280x720], populatedPresets: [.high, .hd1280x720])
            try expect(graph.emptyPresets.contains(.hd1920x1080), "Fixture must expose the original empty-graph false positive")
            try graph.configure()
            try expect(graph.populated && graph.addCount == 1 && graph.presetAtAddition == .high,
                       "Camera was not added under a compatible baseline")
            try expect(graph.preset == .hd1280x720 && !graph.changes.contains(.hd1920x1080)
                       && graph.invalidPopulatedSelections.isEmpty, "720p camera received an unsupported 1080p preset")
        }
        await test("retry resets a stale 1080p preset before adding a 720p-only camera") {
            let graph = ControlledPresetGraph(cameraPresets: [.high, .hd1280x720], populatedPresets: [.high, .hd1280x720],
                                             initialPreset: .hd1920x1080)
            try graph.configure()
            try expect(graph.changes.first == .high && graph.presetAtAddition == .high && graph.preset == .hd1280x720,
                       "Stale incompatible preset survived into camera addition")
            try expect(graph.addCount == 1 && graph.invalidPopulatedSelections.isEmpty, "Retry did not produce a usable graph")
        }
        await test("1080p is selected when both actual camera and complete graph support it") {
            let graph = ControlledPresetGraph(cameraPresets: [.high, .hd1280x720, .hd1920x1080],
                                             populatedPresets: [.high, .hd1280x720, .hd1920x1080])
            try graph.configure()
            try expect(graph.presetAtAddition == .high && graph.preset == .hd1920x1080
                       && graph.invalidPopulatedSelections.isEmpty, "Supported 1080p capture was unnecessarily downgraded or selected too early")
        }
        await test("complete graph can veto 1080p even when camera supports it") {
            let graph = ControlledPresetGraph(cameraPresets: [.high, .hd1280x720, .hd1920x1080], populatedPresets: [.high, .hd1280x720])
            try graph.configure()
            try expect(graph.preset == .hd1280x720 && !graph.changes.contains(.hd1920x1080)
                       && graph.invalidPopulatedSelections.isEmpty, "Camera capability overrode an incompatible complete graph")
        }
        await test("high preset remains a supported fallback when neither HD preset is available") {
            let graph = ControlledPresetGraph(cameraPresets: [.high], populatedPresets: [.high])
            try graph.configure()
            try expect(graph.populated && graph.presetAtAddition == .high && graph.preset == .high
                       && graph.invalidPopulatedSelections.isEmpty, "Non-HD camera did not retain its compatible high preset")
        }
        await test("unavailable baseline fails before configuring inputs") {
            let graph = ControlledPresetGraph(cameraPresets: [.high, .hd1280x720], populatedPresets: [.high, .hd1280x720])
            graph.emptyPresets = []
            try await mustThrow { try graph.configure() }
            try expect(graph.addCount == 0 && graph.changes.isEmpty && !graph.populated,
                       "Unavailable baseline was assigned or inputs were configured despite its rejection")
        }
        await test("input configuration failure propagates without selecting a higher preset") {
            let graph = ControlledPresetGraph(cameraPresets: [.high, .hd1280x720, .hd1920x1080],
                                             populatedPresets: [.high, .hd1280x720, .hd1920x1080])
            graph.rejectAddition = true
            do {
                try graph.configure()
                throw TestFailure.failed("Injected device-input failure was swallowed")
            } catch ControlledPresetGraph.Failure.injectedAddFailure {}
            try expect(graph.addCount == 1 && !graph.populated && graph.changes == [.high],
                       "Preset negotiation continued after failed input configuration")
        }
        await test("no supported complete-graph preset fails instead of accepting an unusable recording graph") {
            let graph = ControlledPresetGraph(cameraPresets: [.high, .hd1280x720, .hd1920x1080], populatedPresets: [])
            try await mustThrow { try graph.configure() }
            try expect(graph.addCount == 1 && graph.populated && graph.invalidPopulatedSelections.isEmpty,
                       "Unsupported complete graph was accepted or assigned an invalid preset")
        }

        await test("initialization never prepares hardware or requests permission") {
            let transport = ControlledTransport(); var requests = 0
            let engine = CaptureEngine(transport: transport, permissionRequester: { _ in requests += 1; return true }, validator: validResult)
            try expect(!engine.isReady && !engine.isRecording && requests == 0 && transport.prepareCount == 0, "Initialization performed capture work")
        }
        await test("denied permissions never prepare the native transport") {
            let transport = ControlledTransport()
            let engine = CaptureEngine(transport: transport, permissionRequester: { _ in false }, validator: validResult)
            let prepared = await engine.prepare()
            try expect(!prepared && engine.permissionState == .denied && !engine.isReady && transport.prepareCount == 0, "Denied access reached transport")
        }
        await test("failed repeated preflight cannot retain readiness from an earlier check") {
            let (engine, transport) = await ready()
            transport.preparationError = CaptureEngineError.missingMicrophone
            let prepared = await engine.prepare()
            try expect(!prepared && !engine.isReady && !engine.isPreparing && engine.errorMessage != nil, "Failed preflight retained prior readiness")
        }
        await test("start waits for did-start and stop waits for verified finalization") {
            let (engine, transport) = await ready()
            let start = Task { try await engine.startRecording(to: freshURL()) }
            try await wait { transport.lastStart != nil }
            try expect(!engine.isRecording, "Recording advertised before did-start")
            let request = transport.lastStart!
            transport.emit(.started(token: request.token, uptime: 123.25)); try await start.value
            try expect(engine.isRecording && engine.recordingStartedAtUptime == 123.25, "Did-start was not reflected")
            transport.emit(.started(token: request.token, uptime: 999)); await settle()
            try expect(engine.recordingStartedAtUptime == 123.25, "Duplicate did-start changed the recording clock")
            let stop = Task { try await engine.stopRecording() }
            try await wait { !transport.stopTokens.isEmpty }
            try expect(engine.isFinalizing, "Stop did not enter finalization")
            transport.emit(.finished(token: request.token, url: request.url, error: nil, successfullyFinished: true))
            let result = try await stop.value
            try expect(result.duration == 1 && result.startedAtUptime == 123.25 && engine.isReady && !engine.isRecording && !engine.isFinalizing, "Final recording result/state incorrect")
        }
        await test("finish before did-start fails without exposing a recording") {
            let (engine, transport) = await ready()
            let start = Task { try await engine.startRecording(to: freshURL()) }
            try await wait { transport.lastStart != nil }; let request = transport.lastStart!
            transport.emit(.finished(token: request.token, url: request.url, error: nil, successfullyFinished: true))
            try await mustThrow { try await start.value }
            transport.emit(.started(token: request.token, uptime: 42)); await settle()
            try expect(!engine.isRecording && !engine.isReady && engine.errorMessage != nil, "Late did-start resurrected failed recording")
        }
        await test("start timeout ignores stale callbacks during a later recording") {
            let transport = ControlledTransport()
            let engine = CaptureEngine(transport: transport, permissionRequester: { _ in true }, validator: validResult, startTimeout: 0.025)
            _ = await engine.prepare()
            let first = Task { try await engine.startRecording(to: freshURL()) }
            try await wait { transport.lastStart != nil }; let stale = transport.lastStart!
            try await mustThrow { try await first.value }
            try expect(transport.stopTokens.contains(stale.token) && !engine.isReady, "Timed-out start was not stopped")
            _ = await engine.prepare()
            let second = Task { try await engine.startRecording(to: freshURL()) }
            try await wait { transport.startCount == 2 }; let active = transport.lastStart!
            transport.emit(.started(token: stale.token, uptime: 1))
            transport.emit(.finished(token: stale.token, url: stale.url, error: nil, successfullyFinished: true))
            transport.emit(.started(token: active.token, uptime: 2)); try await second.value
            try expect(engine.isRecording && engine.recordingStartedAtUptime == 2 && engine.lastRecordingURL == nil, "Stale callback changed newer operation")
            await engine.shutDown()
        }
        await test("stop timeout releases waiters and requires new preflight") {
            let transport = ControlledTransport()
            let engine = CaptureEngine(transport: transport, permissionRequester: { _ in true }, validator: validResult, finishTimeout: 0.025)
            _ = await engine.prepare(); let active = try await start(engine, transport)
            let stop = Task { try await engine.stopRecording() }
            try await mustThrow { _ = try await stop.value }
            try expect(!engine.isRecording && !engine.isReady && !engine.isFinalizing && engine.lastRecordingURL == active.url, "Stop timeout left a stuck operation")
        }
        await test("late media validation cannot overwrite a newer recording") {
            let gate = DeferredValidation(); let transport = ControlledTransport()
            let engine = CaptureEngine(transport: transport, permissionRequester: { _ in true }, validator: gate.validate, finishTimeout: 0.03)
            _ = await engine.prepare(); let stale = try await start(engine, transport)
            let stop = Task { try await engine.stopRecording() }
            try await wait { !transport.stopTokens.isEmpty }
            transport.emit(.finished(token: stale.token, url: stale.url, error: nil, successfullyFinished: true))
            try await wait { gate.requests.count == 1 }
            try await mustThrow { _ = try await stop.value }
            _ = await engine.prepare()
            let currentStart = Task { try await engine.startRecording(to: freshURL()) }
            try await wait { transport.startCount == 2 }; let active = transport.lastStart!
            transport.emit(.started(token: active.token, uptime: 88)); try await currentStart.value
            gate.resolveFirst(duration: 999); await settle()
            try expect(engine.isRecording && engine.recordingStartedAtUptime == 88 && engine.lastRecordingDuration == 0 && engine.lastRecordingResult == nil, "Late validation overwrote active recording")
            await engine.shutDown()
        }
        await test("runtime interruption clears recording and stale generations are ignored") {
            let (engine, transport) = await ready(); _ = try await start(engine, transport)
            let staleGeneration = transport.lastGeneration!
            transport.emit(.runtimeFailure(generation: staleGeneration, message: "Microphone unplugged")); await settle()
            try expect(!engine.isRecording && !engine.isReady && engine.errorMessage?.contains("Microphone unplugged") == true, "Runtime failure did not clear recording")
            _ = await engine.prepare()
            transport.emit(.runtimeFailure(generation: staleGeneration, message: "Old failure")); await settle()
            try expect(engine.isReady && engine.errorMessage == nil, "Old capture generation disabled new preflight")
        }
        await test("shutdown during pending native preparation never restores readiness") {
            let transport = ControlledTransport(); transport.holdPreparation = true
            let engine = CaptureEngine(transport: transport, permissionRequester: { _ in true }, validator: validResult)
            let preparation = Task { await engine.prepare() }
            try await wait { transport.prepareCount == 1 }
            await engine.shutDown(); transport.finishPreparation()
            let prepared = await preparation.value
            try expect(!prepared && !engine.isReady && !engine.isPreparing && transport.shutdownCount >= 1, "Stale preparation restored device readiness")
        }
        await test("runtime failure during preparation cannot be overwritten by a late success") {
            let transport = ControlledTransport(); transport.holdPreparation = true
            let engine = CaptureEngine(transport: transport, permissionRequester: { _ in true }, validator: validResult)
            let preparation = Task { await engine.prepare() }
            try await wait { transport.prepareCount == 1 }
            transport.emit(.runtimeFailure(generation: transport.lastGeneration!, message: "Camera unavailable")); await settle()
            transport.finishPreparation(); let prepared = await preparation.value
            try expect(!prepared && !engine.isReady && !engine.isPreparing, "Late preparation success overwrote runtime failure")
        }
        await test("late preparation cannot shut down a newer prepared session") {
            let transport = ControlledTransport(); transport.holdPreparation = true
            let engine = CaptureEngine(transport: transport, permissionRequester: { _ in true }, validator: validResult)
            let old = Task { await engine.prepare() }; try await wait { transport.prepareCount == 1 }
            await engine.shutDown(); transport.holdPreparation = false
            let currentPrepared = await engine.prepare()
            transport.finishPreparation(); let stalePrepared = await old.value
            try expect(currentPrepared && !stalePrepared && engine.isReady && transport.shutdownCount == 1, "Stale preparation disconnected the newer session")
        }
        await test("task cancellation releases pending start and stops its token") {
            let (engine, transport) = await ready()
            let pending = Task { try await engine.startRecording(to: freshURL()) }
            try await wait { transport.lastStart != nil }; let active = transport.lastStart!
            pending.cancel(); try await mustThrow { try await pending.value }
            try expect(transport.stopTokens.contains(active.token) && !engine.isRecording && !engine.isReady, "Cancellation left start pending")
        }
        await test("concurrent stop waiters share one native stop and one result") {
            let (engine, transport) = await ready(); let active = try await start(engine, transport)
            let first = Task { try await engine.stopRecording() }; let second = Task { try await engine.stopRecording() }
            try await wait { !transport.stopTokens.isEmpty }; await settle()
            try expect(transport.stopTokens.count == 1, "Repeated stop issued duplicate native commands")
            transport.emit(.finished(token: active.token, url: active.url, error: nil, successfullyFinished: true))
            let a = try await first.value; let b = try await second.value
            try expect(a.url == b.url && a.duration == b.duration, "Stop waiters received different results")
        }
        await test("stop cancellation ignores later validation and native callbacks") {
            let gate = DeferredValidation(); let transport = ControlledTransport()
            let engine = CaptureEngine(transport: transport, permissionRequester: { _ in true }, validator: gate.validate)
            _ = await engine.prepare(); let active = try await start(engine, transport)
            let stop = Task { try await engine.stopRecording() }; try await wait { !transport.stopTokens.isEmpty }
            transport.emit(.finished(token: active.token, url: active.url, error: nil, successfullyFinished: true))
            try await wait { gate.requests.count == 1 }
            stop.cancel(); try await mustThrow { _ = try await stop.value }
            gate.resolveFirst(duration: 999); await settle()
            try expect(!engine.isReady && !engine.isRecording && !engine.isFinalizing && engine.lastRecordingResult == nil, "Cancelled stop was resurrected by validation")
        }
        await test("a mismatched native destination cannot replace the requested recording") {
            let (engine, transport) = await ready(); let active = try await start(engine, transport)
            let stop = Task { try await engine.stopRecording() }; try await wait { !transport.stopTokens.isEmpty }
            transport.emit(.finished(token: active.token, url: freshURL(), error: nil, successfullyFinished: true))
            try await mustThrow { _ = try await stop.value }
            try expect(engine.lastRecordingURL == active.url && engine.lastRecordingResult == nil && !engine.isReady, "Mismatched recording was accepted")
        }
        await test("disk-limit partial file is retained but never accepted as a completed answer") {
            let (engine, transport) = await ready(); let active = try await start(engine, transport)
            let stop = Task { try await engine.stopRecording() }; try await wait { !transport.stopTokens.isEmpty }
            let error = NSError(domain: AVFoundationErrorDomain, code: -11807, userInfo: [NSLocalizedDescriptionKey: "Disk full", AVErrorRecordingSuccessfullyFinishedKey: true])
            transport.emit(.finished(token: active.token, url: active.url, error: error, successfullyFinished: true))
            try await mustThrow { _ = try await stop.value }
            try expect(engine.lastRecordingResult?.url == active.url && !engine.isReady && engine.errorMessage?.contains("Disk full") == true, "Disk-limited clip silently accepted or lost")
        }
        await test("unexpected automatic finish is reported before validation completes") {
            let gate = DeferredValidation(); let transport = ControlledTransport()
            let engine = CaptureEngine(transport: transport, permissionRequester: { _ in true }, validator: gate.validate)
            _ = await engine.prepare(); let active = try await start(engine, transport)
            transport.emit(.finished(token: active.token, url: active.url, error: nil, successfullyFinished: true))
            try await wait { gate.requests.count == 1 }
            try expect(!engine.isRecording && !engine.isReady && engine.errorMessage != nil && engine.isFinalizing, "Automatic finish left false recording indicator")
            gate.resolveFirst(); await settle()
            try expect(engine.lastRecordingResult != nil && !engine.isFinalizing, "Automatic finish did not retain inspected clip")
        }
        await test("existing destination is never overwritten or passed to transport") {
            let (engine, transport) = await ready(); let url = freshURL()
            let original = Data("existing study recording".utf8); try original.write(to: url)
            try await mustThrow { try await engine.startRecording(to: url) }
            try expect(try Data(contentsOf: url) == original && transport.startCount == 0, "Existing recording was touched")
        }

        let valid = directory.appendingPathComponent("synthetic-camera-and-microphone.mov")
        await test("synthetic H264/PCM media decodes and reports actual track metadata") {
            try await SyntheticMedia.make(url: valid, video: true, audio: true)
            let result = try await CaptureMediaInspector.inspect(valid, 123, nil)
            try expect(result.hasVideo && result.hasAudio && result.duration >= 0.9 && result.duration <= 1.1, "Valid synthetic media rejected")
            try expect(result.metadata?.videoWidth == 320 && result.metadata?.videoHeight == 240 && result.metadata?.audioChannels == 1 && result.metadata?.audioSampleRate == 48000, "Media metadata did not reflect encoded tracks")
        }
        await test("missing, empty and corrupt media are rejected") {
            try await mustThrow { _ = try await CaptureMediaInspector.inspect(freshURL(), nil, nil) }
            let empty = freshURL(); try Data().write(to: empty)
            try await mustThrow { _ = try await CaptureMediaInspector.inspect(empty, nil, nil) }
            let corrupt = freshURL(); try Data("not a movie".utf8).write(to: corrupt)
            try await mustThrow { _ = try await CaptureMediaInspector.inspect(corrupt, nil, nil) }
            let truncated = freshURL(); try Data(contentsOf: valid).prefix(128).write(to: truncated)
            try await mustThrow { _ = try await CaptureMediaInspector.inspect(truncated, nil, nil) }
        }
        await test("video-only and audio-only files cannot pass microphone/camera validation") {
            let video = freshURL(); let audio = freshURL()
            try await SyntheticMedia.make(url: video, video: true, audio: false)
            try await SyntheticMedia.make(url: audio, video: false, audio: true)
            try await mustThrow { _ = try await CaptureMediaInspector.inspect(video, nil, nil) }
            try await mustThrow { _ = try await CaptureMediaInspector.inspect(audio, nil, nil) }
        }
        await test("separate nonoverlapping audio and video tracks are rejected") {
            let url = freshURL(); try await SyntheticMedia.make(url: url, video: true, audio: true, audioOffset: 2)
            try await mustThrow { _ = try await CaptureMediaInspector.inspect(url, nil, nil) }
        }
        print("Capture integration: \(passed) passed, \(failed.count) failed. No camera or microphone was accessed.")
        print("Synthetic fixtures: \(directory.path)")
        if !failed.isEmpty { failed.forEach { print("FAIL \($0)") }; exit(1) }
    }

    @MainActor private static func test(_ name: String, _ body: () async throws -> Void) async {
        do { try await body(); passed += 1; print("PASS \(name)") }
        catch { failed.append("\(name): \(error)"); print("FAIL \(name): \(error)") }
    }
    @MainActor private static func ready() async -> (CaptureEngine, ControlledTransport) {
        let transport = ControlledTransport()
        let engine = CaptureEngine(transport: transport, permissionRequester: { _ in true }, validator: validResult)
        _ = await engine.prepare(); return (engine, transport)
    }
    @MainActor private static func start(_ engine: CaptureEngine, _ transport: ControlledTransport) async throws -> ControlledTransport.Start {
        let count = transport.startCount
        let pending = Task { try await engine.startRecording(to: freshURL()) }
        try await wait { transport.startCount == count + 1 }; let value = transport.lastStart!
        transport.emit(.started(token: value.token, uptime: 123)); try await pending.value; return value
    }
    @MainActor private static func freshURL() -> URL { directory.appendingPathComponent("\(UUID().uuidString).mov") }
    @MainActor private static func validResult(_ url: URL, _ started: Double?, _ warning: String?) async throws -> RecordingResult {
        RecordingResult(url: url, duration: 1, startedAtUptime: started, hasVideo: true, hasAudio: true, warning: warning)
    }
    @MainActor private static func wait(_ predicate: () -> Bool) async throws {
        let deadline = ProcessInfo.processInfo.systemUptime + 2
        while !predicate() {
            if ProcessInfo.processInfo.systemUptime > deadline { throw TestFailure.failed("Timed out waiting for controlled event") }
            try await Task.sleep(nanoseconds: 1_000_000)
        }
    }
    private static func settle() async { try? await Task.sleep(nanoseconds: 10_000_000) }
    private static func mustThrow(_ body: () async throws -> Void) async throws {
        do { try await body() } catch { return }
        throw TestFailure.failed("Expected operation to fail")
    }
}

private enum SyntheticMedia {
    static func make(url: URL, video: Bool, audio: Bool, audioOffset: Double = 0) async throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let videoInput = video ? AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 320, AVVideoHeightKey: 240]) : nil
        let adaptor = videoInput.map { AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: $0, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
            kCVPixelBufferWidthKey as String: 320, kCVPixelBufferHeightKey as String: 240]) }
        let audioInput = audio ? AVAssetWriterInput(mediaType: .audio, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false]) : nil
        if let videoInput { writer.add(videoInput) }; if let audioInput { writer.add(audioInput) }
        guard writer.startWriting() else { throw writer.error ?? TestFailure.failed("Synthetic writer did not start") }
        writer.startSession(atSourceTime: .zero)
        if let videoInput, let adaptor {
            for frame in 0..<30 {
                try await waitReady(videoInput)
                var pixel: CVPixelBuffer?
                guard CVPixelBufferCreate(kCFAllocatorDefault, 320, 240, kCVPixelFormatType_32ARGB, nil, &pixel) == kCVReturnSuccess,
                      let pixel else { throw TestFailure.failed("Could not create synthetic video frame") }
                CVPixelBufferLockBaseAddress(pixel, [])
                if let bytes = CVPixelBufferGetBaseAddress(pixel) { memset(bytes, Int32(frame * 7), CVPixelBufferGetBytesPerRow(pixel) * 240) }
                CVPixelBufferUnlockBaseAddress(pixel, [])
                guard adaptor.append(pixel, withPresentationTime: CMTime(value: Int64(frame), timescale: 30)) else {
                    throw writer.error ?? TestFailure.failed("Synthetic video append failed")
                }
            }
            videoInput.markAsFinished()
        }
        if let audioInput {
            try await waitReady(audioInput)
            var basic = AudioStreamBasicDescription(mSampleRate: 48000, mFormatID: kAudioFormatLinearPCM,
                mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
                mBytesPerPacket: 2, mFramesPerPacket: 1, mBytesPerFrame: 2, mChannelsPerFrame: 1, mBitsPerChannel: 16, mReserved: 0)
            var format: CMAudioFormatDescription?
            guard CMAudioFormatDescriptionCreate(allocator: kCFAllocatorDefault, asbd: &basic,
                layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil, extensions: nil,
                formatDescriptionOut: &format) == noErr, let format else { throw TestFailure.failed("Synthetic audio format failed") }
            var samples = (0..<48000).map { Int16(sin(Double($0) * 2 * .pi * 440 / 48000) * 1000) }
            var block: CMBlockBuffer?
            guard CMBlockBufferCreateWithMemoryBlock(allocator: kCFAllocatorDefault, memoryBlock: nil,
                blockLength: samples.count * 2, blockAllocator: kCFAllocatorDefault, customBlockSource: nil,
                offsetToData: 0, dataLength: samples.count * 2, flags: 0, blockBufferOut: &block) == noErr,
                let block else { throw TestFailure.failed("Synthetic audio allocation failed") }
            try samples.withUnsafeMutableBytes { bytes in
                guard CMBlockBufferReplaceDataBytes(with: bytes.baseAddress!, blockBuffer: block, offsetIntoDestination: 0,
                    dataLength: bytes.count) == noErr else { throw TestFailure.failed("Synthetic audio copy failed") }
            }
            var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 48000), presentationTimeStamp: CMTime(seconds: audioOffset, preferredTimescale: 48000), decodeTimeStamp: .invalid)
            var size = 2; var sample: CMSampleBuffer?
            guard CMSampleBufferCreate(allocator: kCFAllocatorDefault, dataBuffer: block, dataReady: true,
                makeDataReadyCallback: nil, refcon: nil, formatDescription: format, sampleCount: 48000,
                sampleTimingEntryCount: 1, sampleTimingArray: &timing, sampleSizeEntryCount: 1,
                sampleSizeArray: &size, sampleBufferOut: &sample) == noErr, let sample,
                audioInput.append(sample) else { throw writer.error ?? TestFailure.failed("Synthetic audio append failed") }
            audioInput.markAsFinished()
        }
        await withCheckedContinuation { continuation in writer.finishWriting { continuation.resume() } }
        guard writer.status == .completed else { throw writer.error ?? TestFailure.failed("Synthetic writer did not complete") }
    }
    private static func waitReady(_ input: AVAssetWriterInput) async throws {
        let deadline = ProcessInfo.processInfo.systemUptime + 5
        while !input.isReadyForMoreMediaData {
            if ProcessInfo.processInfo.systemUptime > deadline { throw TestFailure.failed("Synthetic writer input stalled") }
            try await Task.sleep(nanoseconds: 1_000_000)
        }
    }
}
