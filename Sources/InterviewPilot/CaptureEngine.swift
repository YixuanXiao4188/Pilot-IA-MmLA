import AppKit
import AVFoundation
import Combine
import CoreMedia
import CoreVideo
import SwiftUI

enum CapturePermissionState: String { case unchecked, requesting, granted, denied }

struct CaptureMediaMetadata: Codable {
    let fileSizeBytes: Int64
    let videoWidth: Int
    let videoHeight: Int
    /// The track's nominal rate, not a measurement of delivered frame rate.
    let nominalVideoFrameRate: Double
    let audioSampleRate: Double
    let audioChannels: Int
    let videoStartSeconds: Double
    let videoDurationSeconds: Double
    let audioStartSeconds: Double
    let audioDurationSeconds: Double
    let firstVideoSampleSeconds: Double
    let firstAudioSampleSeconds: Double
}

struct RecordingResult {
    let url: URL
    let duration: TimeInterval
    /// Uptime at the did-start callback, not an exact first-frame timestamp.
    let startedAtUptime: TimeInterval?
    let hasVideo: Bool
    let hasAudio: Bool
    let warning: String?
    let metadata: CaptureMediaMetadata?
    init(url: URL, duration: TimeInterval, startedAtUptime: TimeInterval?, hasVideo: Bool,
         hasAudio: Bool, warning: String?, metadata: CaptureMediaMetadata? = nil) {
        self.url = url; self.duration = duration; self.startedAtUptime = startedAtUptime
        self.hasVideo = hasVideo; self.hasAudio = hasAudio; self.warning = warning; self.metadata = metadata
    }
}

enum CaptureEngineError: LocalizedError {
    case permissionDenied, missingCamera, missingMicrophone, notReady, alreadyRecording, noRecording
    case existingFile, invalidMedia, invalidDestination, timedOut, shutDown, unexpectedStop
    case configuration(String), recording(String)
    var errorDescription: String? {
        switch self {
        case .permissionDenied: return "Camera and microphone access are required. Enable this app in System Settings → Privacy & Security, then retry."
        case .missingCamera: return "No available camera was found."
        case .missingMicrophone: return "No available microphone was found."
        case .configuration(let detail): return "The recording devices could not be prepared: \(detail)"
        case .notReady: return "Complete the camera and microphone check before recording."
        case .alreadyRecording: return "A recording is already starting, recording or finalizing."
        case .noRecording: return "There is no active recording to finish."
        case .existingFile: return "A recording already exists at this location. It has been preserved; choose a new filename."
        case .invalidDestination: return "The recording destination must be a local .mov file."
        case .recording(let detail): return "Recording stopped: \(detail). Any file already written has been preserved."
        case .invalidMedia: return "The saved file does not contain readable camera video and microphone audio. The file has been preserved."
        case .timedOut: return "The camera did not finish the recording operation in time. Any saved file has been preserved. Repeat the device checks before retrying."
        case .shutDown: return "The recording operation was stopped while the devices were disconnected. Any saved file has been preserved."
        case .unexpectedStop: return "Recording ended before Finish answer was selected. The file has been preserved; repeat the device checks before retrying."
        }
    }
}

struct CaptureDeviceInfo { let camera: String; let microphone: String }
enum CaptureTransportEvent {
    case started(token: UUID, uptime: TimeInterval)
    case finished(token: UUID, url: URL, error: Error?, successfullyFinished: Bool)
    case runtimeFailure(generation: UUID, message: String)
}

/// This boundary permits controlled lifecycle tests without requesting access
/// or opening hardware. The native transport is used by the normal initializer.
protocol CaptureTransport: AnyObject {
    var session: AVCaptureSession { get }
    var onEvent: ((CaptureTransportEvent) -> Void)? { get set }
    func prepare(generation: UUID) async throws -> CaptureDeviceInfo
    func startRecording(to url: URL, token: UUID)
    func stopRecording(token: UUID)
    func shutDown() async
}

/// Per-recording tokens isolate late callbacks and validation from a later
/// recording after cancellation, timeout, runtime failure or shutdown.
@MainActor
final class CaptureEngine: NSObject, ObservableObject {
    @Published private(set) var permissionState: CapturePermissionState = .unchecked
    @Published private(set) var isReady = false
    @Published private(set) var isRecording = false
    @Published private(set) var isPreparing = false
    @Published private(set) var isFinalizing = false
    @Published private(set) var errorMessage: String?
    @Published private(set) var lastRecordingURL: URL?
    @Published private(set) var lastRecordingDuration: TimeInterval = 0
    @Published private(set) var lastRecordingResult: RecordingResult?
    @Published private(set) var recordingStartedAtUptime: TimeInterval?
    @Published private(set) var cameraName = "Not checked"
    @Published private(set) var microphoneName = "Not checked"
    var session: AVCaptureSession { transport.session }

    typealias PermissionRequester = (AVMediaType) async -> Bool
    typealias Validator = (URL, TimeInterval?, String?) async throws -> RecordingResult
    private enum Phase { case starting, recording, finalizing }
    private final class Operation {
        let token: UUID
        let url: URL
        var phase: Phase = .starting
        var startedAtUptime: TimeInterval?
        var stopRequested = false
        var startContinuation: CheckedContinuation<Void, Error>?
        var stopContinuations: [CheckedContinuation<RecordingResult, Error>] = []
        var startTimer: Task<Void, Never>?
        var finishTimer: Task<Void, Never>?
        var validation: Task<Void, Never>?
        init(token: UUID, url: URL) { self.token = token; self.url = url }
        func cancelTasks() { startTimer?.cancel(); finishTimer?.cancel(); validation?.cancel() }
    }
    private let transport: CaptureTransport
    private let permissionRequester: PermissionRequester
    private let validator: Validator
    private let startTimeout: TimeInterval
    private let finishTimeout: TimeInterval
    private var operation: Operation?
    private var generation: UUID?
    private var shuttingDown = false

    override convenience init() {
        self.init(transport: NativeCaptureTransport(), permissionRequester: Self.requestPermission,
                  validator: CaptureMediaInspector.inspect)
    }
    init(transport: CaptureTransport, permissionRequester: @escaping PermissionRequester,
         validator: @escaping Validator, startTimeout: TimeInterval = 20, finishTimeout: TimeInterval = 45) {
        self.transport = transport; self.permissionRequester = permissionRequester; self.validator = validator
        self.startTimeout = startTimeout; self.finishTimeout = finishTimeout
        super.init()
        transport.onEvent = { [weak self] event in
            Task { @MainActor [weak self] in self?.receive(event) }
        }
    }

    @discardableResult
    func prepare() async -> Bool {
        guard operation == nil, !isPreparing, !shuttingDown else { return false }
        let preparingGeneration = UUID()
        generation = preparingGeneration; isPreparing = true; isReady = false
        errorMessage = nil; permissionState = .requesting
        defer { if generation == preparingGeneration { isPreparing = false } }
        let cameraAllowed = await permissionRequester(.video)
        guard generation == preparingGeneration, !shuttingDown else { return false }
        let microphoneAllowed = await permissionRequester(.audio)
        guard generation == preparingGeneration, !shuttingDown else { return false }
        guard cameraAllowed && microphoneAllowed else {
            permissionState = .denied; errorMessage = CaptureEngineError.permissionDenied.localizedDescription
            return false
        }
        permissionState = .granted
        do {
            let devices = try await transport.prepare(generation: preparingGeneration)
            guard generation == preparingGeneration, !shuttingDown else {
                // A newer preparation owns the transport now. A late result
                // from the old generation must not disconnect its devices.
                if generation == nil || shuttingDown { await transport.shutDown() }
                return false
            }
            cameraName = devices.camera; microphoneName = devices.microphone; isReady = true
            return true
        } catch {
            guard generation == preparingGeneration else { return false }
            isReady = false; errorMessage = error.localizedDescription
            return false
        }
    }

    func startRecording(to proposedURL: URL) async throws {
        guard isReady, !isPreparing, !shuttingDown else { throw CaptureEngineError.notReady }
        guard operation == nil else { throw CaptureEngineError.alreadyRecording }
        guard proposedURL.isFileURL, proposedURL.pathExtension.lowercased() == "mov" else { throw CaptureEngineError.invalidDestination }
        let url = proposedURL.standardizedFileURL
        guard !FileManager.default.fileExists(atPath: url.path) else { throw CaptureEngineError.existingFile }
        try Task.checkCancellation()
        let current = Operation(token: UUID(), url: url)
        operation = current; errorMessage = nil; recordingStartedAtUptime = nil
        lastRecordingResult = nil; lastRecordingDuration = 0; lastRecordingURL = nil
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                current.startContinuation = continuation
                current.startTimer = timer(after: startTimeout, token: current.token)
                transport.startRecording(to: url, token: current.token)
            }
        } onCancel: {
            Task { @MainActor [weak self] in self?.abort(token: current.token, error: CancellationError()) }
        }
    }

    func stopRecording() async throws -> RecordingResult {
        guard let current = operation, current.phase != .starting else { throw CaptureEngineError.noRecording }
        try Task.checkCancellation()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                current.stopContinuations.append(continuation)
                if current.phase == .recording && !current.stopRequested {
                    current.stopRequested = true; isFinalizing = true
                    current.finishTimer = timer(after: finishTimeout, token: current.token)
                    transport.stopRecording(token: current.token)
                }
            }
        } onCancel: {
            Task { @MainActor [weak self] in self?.abort(token: current.token, error: CancellationError()) }
        }
    }

    func shutDown() async {
        guard !shuttingDown else { return }
        shuttingDown = true; generation = nil; isReady = false; isPreparing = false
        if let current = operation { abort(token: current.token, error: CaptureEngineError.shutDown) }
        await transport.shutDown()
        shuttingDown = false
    }
    func clearError() { errorMessage = nil }

    private static func requestPermission(for mediaType: AVMediaType) async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: mediaType) {
        case .authorized: return true
        case .notDetermined:
            return await withCheckedContinuation { continuation in
                AVCaptureDevice.requestAccess(for: mediaType) { continuation.resume(returning: $0) }
            }
        case .denied, .restricted: return false
        @unknown default: return false
        }
    }
    private func timer(after seconds: TimeInterval, token: UUID) -> Task<Void, Never> {
        Task { [weak self] in
            let nanoseconds = UInt64(max(0.001, min(seconds.isFinite ? seconds : 45, 3600)) * 1_000_000_000)
            do { try await Task.sleep(nanoseconds: nanoseconds) } catch { return }
            self?.abort(token: token, error: CaptureEngineError.timedOut)
        }
    }
    private func abort(token: UUID, error: Error) {
        guard let current = operation, current.token == token else { return }
        transport.stopRecording(token: token)
        complete(current, result: .failure(error), readyAfterward: false)
    }
    private func receive(_ event: CaptureTransportEvent) {
        switch event {
        case .runtimeFailure(let failedGeneration, let message):
            guard generation == failedGeneration else { return }
            generation = nil; isPreparing = false; isReady = false
            errorMessage = CaptureEngineError.recording(message).localizedDescription
            if let current = operation { abort(token: current.token, error: CaptureEngineError.recording(message)) }
        case .started(let token, let uptime):
            guard let current = operation, current.token == token, current.phase == .starting else { return }
            guard uptime.isFinite else { abort(token: token, error: CaptureEngineError.recording("The recording clock was invalid")); return }
            current.phase = .recording; current.startedAtUptime = uptime
            current.startTimer?.cancel(); recordingStartedAtUptime = uptime; isRecording = true
            let pending = current.startContinuation; current.startContinuation = nil; pending?.resume()
        case .finished(let token, let url, let error, let successfullyFinished):
            guard let current = operation, current.token == token, current.phase != .finalizing else { return }
            guard url.standardizedFileURL == current.url else {
                abort(token: token, error: CaptureEngineError.recording("The camera returned an unexpected recording file")); return
            }
            guard current.phase != .starting else {
                abort(token: token, error: CaptureEngineError.recording(error?.localizedDescription ?? "The camera stopped before recording began")); return
            }
            if let error, !successfullyFinished {
                complete(current, result: .failure(CaptureEngineError.recording(error.localizedDescription)), readyAfterward: false)
                return
            }
            current.phase = .finalizing; current.startTimer?.cancel()
            if current.finishTimer == nil { current.finishTimer = timer(after: finishTimeout, token: token) }
            let interruption: Error? = error.map { CaptureEngineError.recording($0.localizedDescription) }
                ?? (current.stopRequested ? nil : CaptureEngineError.unexpectedStop)
            if let interruption { errorMessage = interruption.localizedDescription; isReady = false }
            isFinalizing = true; isRecording = false; lastRecordingURL = current.url
            let startedAt = current.startedAtUptime
            current.validation = Task { [weak self] in
                guard let self else { return }
                do {
                    let validated = try await self.validator(url, startedAt, interruption?.localizedDescription)
                    guard let stillCurrent = self.operation, stillCurrent.token == token else { return }
                    self.lastRecordingResult = validated
                    self.lastRecordingDuration = validated.duration
                    if let interruption { self.complete(stillCurrent, result: .failure(interruption), readyAfterward: false) }
                    else { self.complete(stillCurrent, result: .success(validated), readyAfterward: true) }
                } catch {
                    guard let stillCurrent = self.operation, stillCurrent.token == token else { return }
                    self.complete(stillCurrent, result: .failure(error), readyAfterward: false)
                }
            }
        }
    }
    private func complete(_ current: Operation, result: Result<RecordingResult, Error>, readyAfterward: Bool) {
        guard operation?.token == current.token else { return }
        current.cancelTasks(); operation = nil
        lastRecordingURL = current.url
        isReady = readyAfterward && generation != nil && !shuttingDown
        switch result {
        case .success(let value): errorMessage = value.warning
        case .failure(let error): errorMessage = error.localizedDescription
        }
        isFinalizing = false; isRecording = false
        let starting = current.startContinuation; current.startContinuation = nil
        let stopping = current.stopContinuations; current.stopContinuations = []
        if let starting {
            switch result {
            case .success: starting.resume(throwing: CaptureEngineError.unexpectedStop)
            case .failure(let error): starting.resume(throwing: error)
            }
        }
        for continuation in stopping { continuation.resume(with: result) }
    }
}

/// Validate the actual replay/export file, including decoding an initial video
/// frame and audio sample. Existence of two track headers alone is insufficient.
enum CaptureMediaInspector {
    static func inspect(_ url: URL, _ startedAtUptime: TimeInterval?, _ warning: String?) async throws -> RecordingResult {
        guard url.isFileURL else { throw CaptureEngineError.invalidMedia }
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        guard attributes[.type] as? FileAttributeType == .typeRegular,
              let bytes = attributes[.size] as? NSNumber, bytes.int64Value > 0 else { throw CaptureEngineError.invalidMedia }
        try Task.checkCancellation()
        let asset = AVURLAsset(url: url)
        let duration = try await asset.load(.duration).seconds
        guard duration.isFinite, duration > 0, try await asset.load(.isReadable) else { throw CaptureEngineError.invalidMedia }
        let videoTracks = try await asset.loadTracks(withMediaType: .video)
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        guard let video = videoTracks.first, let audio = audioTracks.first else { throw CaptureEngineError.invalidMedia }
        let videoRange = try await contentBounds(of: video)
        let audioRange = try await contentBounds(of: audio)
        guard validRange(videoRange), validRange(audioRange),
              validRange(CMTimeRangeGetIntersection(videoRange, otherRange: audioRange)) else { throw CaptureEngineError.invalidMedia }
        let dimensions = try await video.load(.naturalSize)
        let frameRate = Double(try await video.load(.nominalFrameRate))
        guard dimensions.width.isFinite, dimensions.height.isFinite, dimensions.width > 0, dimensions.height > 0,
              dimensions.width <= 16_384, dimensions.height <= 16_384,
              frameRate.isFinite, frameRate >= 0 else { throw CaptureEngineError.invalidMedia }
        let descriptions = try await audio.load(.formatDescriptions)
        guard let description = descriptions.first,
              let basic = CMAudioFormatDescriptionGetStreamBasicDescription(description)?.pointee,
              basic.mSampleRate.isFinite, basic.mSampleRate > 0, basic.mChannelsPerFrame > 0 else { throw CaptureEngineError.invalidMedia }
        try Task.checkCancellation()
        let firstVideo = try requireSample(asset: asset, track: video, settings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        let firstAudio = try requireSample(asset: asset, track: audio, settings: [AVFormatIDKey: kAudioFormatLinearPCM])
        // A track's timeRange may include an empty leading edit. Compare real
        // decoded sample timestamps as well as the nominal track ranges.
        let overlapStart = max(0, max(firstVideo, firstAudio))
        let overlapEnd = min(CMTimeRangeGetEnd(videoRange).seconds, CMTimeRangeGetEnd(audioRange).seconds)
        guard overlapEnd > overlapStart else { throw CaptureEngineError.invalidMedia }
        let metadata = CaptureMediaMetadata(fileSizeBytes: bytes.int64Value,
            videoWidth: Int(dimensions.width.rounded()), videoHeight: Int(dimensions.height.rounded()),
            nominalVideoFrameRate: frameRate, audioSampleRate: basic.mSampleRate,
            audioChannels: Int(basic.mChannelsPerFrame), videoStartSeconds: videoRange.start.seconds,
            videoDurationSeconds: videoRange.duration.seconds, audioStartSeconds: audioRange.start.seconds,
            audioDurationSeconds: audioRange.duration.seconds,
            firstVideoSampleSeconds: firstVideo, firstAudioSampleSeconds: firstAudio)
        return RecordingResult(url: url, duration: duration, startedAtUptime: startedAtUptime,
                               hasVideo: true, hasAudio: true, warning: warning, metadata: metadata)
    }
    private static func validRange(_ range: CMTimeRange) -> Bool {
        range.isValid && range.start.seconds.isFinite && range.start.seconds >= 0
            && range.duration.seconds.isFinite && range.duration.seconds > 0
    }
    private static func contentBounds(of track: AVAssetTrack) async throws -> CMTimeRange {
        // AVAssetReader may synthesize silence for an empty leading audio edit.
        // Empty edits are not captured microphone/video content.
        let ranges = try await track.load(.segments).filter { !$0.isEmpty }.map { $0.timeMapping.target }
        guard !ranges.isEmpty, ranges.allSatisfy(validRange),
              let start = ranges.map(\.start).min(by: { CMTimeCompare($0, $1) < 0 }),
              let end = ranges.map({ CMTimeRangeGetEnd($0) }).max(by: { CMTimeCompare($0, $1) < 0 }) else {
            throw CaptureEngineError.invalidMedia
        }
        return CMTimeRange(start: start, end: end)
    }
    private static func requireSample(asset: AVAsset, track: AVAssetTrack, settings: [String: Any]) throws -> Double {
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw CaptureEngineError.invalidMedia }
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? CaptureEngineError.invalidMedia }
        defer { reader.cancelReading() }
        guard let sample = output.copyNextSampleBuffer(), CMSampleBufferIsValid(sample),
              CMSampleBufferGetNumSamples(sample) > 0,
              CMSampleBufferGetPresentationTimeStamp(sample).seconds.isFinite else { throw reader.error ?? CaptureEngineError.invalidMedia }
        return CMSampleBufferGetPresentationTimeStamp(sample).seconds
    }
}

/// Select quality only after adding the real devices. An empty session can
/// advertise 1080p even when the camera that will be added supports only 720p.
/// The closures also let regression tests exercise this order without hardware.
enum CaptureSessionPresetPolicy {
    static func configure(cameraSupports: (AVCaptureSession.Preset) -> Bool,
                          sessionSupports: (AVCaptureSession.Preset) -> Bool,
                          setPreset: (AVCaptureSession.Preset) -> Void,
                          addInputsAndOutput: () throws -> Void) throws {
        // Reset on every attempt: a previous failed preparation may have left
        // the empty session at a preset that is incompatible with this camera.
        guard cameraSupports(.high), sessionSupports(.high) else {
            throw CaptureEngineError.configuration("The camera does not support the initial recording format.")
        }
        setPreset(.high)
        try addInputsAndOutput()
        guard let preset = [AVCaptureSession.Preset.hd1920x1080, .hd1280x720, .high]
            .first(where: { cameraSupports($0) && sessionSupports($0) }) else {
            throw CaptureEngineError.configuration("No compatible recording format was found for the camera and microphone.")
        }
        setPreset(preset)
    }
}

/// Native mutable state is confined to `queue`. The event closure is installed
/// before any operations and is not mutated after preparation starts.
private final class NativeCaptureTransport: NSObject, CaptureTransport, AVCaptureFileOutputRecordingDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    var onEvent: ((CaptureTransportEvent) -> Void)?
    private let queue = DispatchQueue(label: "InterviewPilot.capture", qos: .userInitiated)
    private let movieOutput = AVCaptureMovieFileOutput()
    private struct NativeRecording { let token: UUID; let url: URL; var stopRequested = false }
    private var recording: NativeRecording?
    private var observers: [NSObjectProtocol] = []
    private var currentGeneration: UUID?
    deinit { observers.forEach { NotificationCenter.default.removeObserver($0) } }

    func prepare(generation: UUID) async throws -> CaptureDeviceInfo {
        try await withCheckedThrowingContinuation { continuation in
            queue.async { [self] in
                do {
                    guard recording == nil, !movieOutput.isRecording else {
                        throw CaptureEngineError.configuration("The previous recording is still closing. Wait briefly and retry the device checks.")
                    }
                    if session.isRunning { session.stopRunning() }
                    let devices = try configure()
                    installObservers(generation: generation)
                    session.startRunning()
                    guard session.isRunning else { throw CaptureEngineError.configuration("The capture session did not start.") }
                    continuation.resume(returning: devices)
                } catch { continuation.resume(throwing: error) }
            }
        }
    }
    private func configure() throws -> CaptureDeviceInfo {
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .unspecified)
                ?? AVCaptureDevice.default(for: .video) else { throw CaptureEngineError.missingCamera }
        guard let microphone = AVCaptureDevice.default(for: .audio) else { throw CaptureEngineError.missingMicrophone }
        let cameraInput = try AVCaptureDeviceInput(device: camera)
        let audioInput = try AVCaptureDeviceInput(device: microphone)
        session.beginConfiguration(); defer { session.commitConfiguration() }
        for input in session.inputs { session.removeInput(input) }
        for output in session.outputs { session.removeOutput(output) }
        try CaptureSessionPresetPolicy.configure(
            cameraSupports: { camera.supportsSessionPreset($0) },
            sessionSupports: { session.canSetSessionPreset($0) },
            setPreset: { session.sessionPreset = $0 },
            addInputsAndOutput: {
                guard session.canAddInput(cameraInput) else {
                    throw CaptureEngineError.configuration("The camera ‘\(camera.localizedName)’ could not be connected. Quit other camera apps, then refresh camera and microphone. If this continues, send the researcher your Mac model and macOS version.")
                }
                session.addInput(cameraInput)
                guard session.canAddInput(audioInput) else { throw CaptureEngineError.configuration("The microphone ‘\(microphone.localizedName)’ cannot be combined with this camera.") }
                session.addInput(audioInput)
                guard session.canAddOutput(movieOutput) else { throw CaptureEngineError.configuration("Movie recording is unavailable for these devices.") }
                session.addOutput(movieOutput)
            })
        if let connection = movieOutput.connection(with: .video) {
            movieOutput.setOutputSettings([AVVideoCodecKey: AVVideoCodecType.h264], for: connection)
        }
        movieOutput.movieFragmentInterval = CMTime(seconds: 10, preferredTimescale: 600)
        movieOutput.minFreeDiskSpaceLimit = 100 * 1024 * 1024
        return CaptureDeviceInfo(camera: camera.localizedName, microphone: microphone.localizedName)
    }
    private func installObservers(generation: UUID) {
        observers.forEach { NotificationCenter.default.removeObserver($0) }; observers = []
        currentGeneration = generation
        let runtime = NotificationCenter.default.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { [weak self] note in
            let detail = (note.userInfo?[AVCaptureSessionErrorKey] as? Error)?.localizedDescription ?? "The recording devices became unavailable."
            self?.onEvent?(.runtimeFailure(generation: generation, message: detail))
        }
        let interruption = NotificationCenter.default.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: nil) { [weak self] _ in
            self?.onEvent?(.runtimeFailure(generation: generation, message: "Camera or microphone capture was interrupted."))
        }
        let disconnected = NotificationCenter.default.addObserver(forName: AVCaptureDevice.wasDisconnectedNotification, object: nil, queue: nil) { [weak self] note in
            guard let self, let device = note.object as? AVCaptureDevice else { return }
            self.queue.async {
                guard self.currentGeneration == generation,
                      self.session.inputs.compactMap({ $0 as? AVCaptureDeviceInput }).contains(where: { $0.device.uniqueID == device.uniqueID }) else { return }
                self.onEvent?(.runtimeFailure(generation: generation, message: "The selected \(device.localizedName) disconnected."))
            }
        }
        observers = [runtime, interruption, disconnected]
    }
    func startRecording(to url: URL, token: UUID) {
        queue.async { [self] in
            do {
                guard session.isRunning, currentGeneration != nil else { throw CaptureEngineError.notReady }
                guard recording == nil, !movieOutput.isRecording else { throw CaptureEngineError.alreadyRecording }
                guard !FileManager.default.fileExists(atPath: url.path) else { throw CaptureEngineError.existingFile }
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                recording = NativeRecording(token: token, url: url.standardizedFileURL)
                movieOutput.startRecording(to: url, recordingDelegate: self)
            } catch { onEvent?(.finished(token: token, url: url, error: error, successfullyFinished: false)) }
        }
    }
    func stopRecording(token: UUID) {
        queue.async { [self] in
            guard recording?.token == token else { return }
            recording?.stopRequested = true
            if movieOutput.isRecording { movieOutput.stopRecording() }
        }
    }
    func shutDown() async {
        await withCheckedContinuation { continuation in
            queue.async { [self] in
                recording?.stopRequested = true
                if movieOutput.isRecording { movieOutput.stopRecording() }
                if session.isRunning { session.stopRunning() }
                currentGeneration = nil
                observers.forEach { NotificationCenter.default.removeObserver($0) }; observers = []
                continuation.resume()
            }
        }
    }
    func fileOutput(_ output: AVCaptureFileOutput, didStartRecordingTo fileURL: URL, from connections: [AVCaptureConnection]) {
        let uptime = ProcessInfo.processInfo.systemUptime
        queue.async { [self] in
            guard let current = recording, current.url == fileURL.standardizedFileURL else { return }
            onEvent?(.started(token: current.token, uptime: uptime))
            if current.stopRequested, movieOutput.isRecording { movieOutput.stopRecording() }
        }
    }
    func fileOutput(_ output: AVCaptureFileOutput, didFinishRecordingTo outputFileURL: URL,
                    from connections: [AVCaptureConnection], error: Error?) {
        queue.async { [self] in
            guard let current = recording, current.url == outputFileURL.standardizedFileURL else { return }
            recording = nil
            let finished = (error as NSError?)?.userInfo[AVErrorRecordingSuccessfullyFinishedKey] as? Bool ?? (error == nil)
            onEvent?(.finished(token: current.token, url: outputFileURL, error: error, successfullyFinished: finished))
        }
    }
}

struct CameraPreview: NSViewRepresentable {
    let engine: CaptureEngine
    func makeNSView(context: Context) -> CapturePreviewView {
        let view = CapturePreviewView(); view.previewLayer.session = engine.session; return view
    }
    func updateNSView(_ view: CapturePreviewView, context: Context) {
        if view.previewLayer.session !== engine.session { view.previewLayer.session = engine.session }
    }
}
final class CapturePreviewView: NSView {
    let previewLayer = AVCaptureVideoPreviewLayer()
    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect); wantsLayer = true; layer = CALayer()
        layer?.backgroundColor = NSColor.black.cgColor; previewLayer.videoGravity = .resizeAspect
        layer?.addSublayer(previewLayer)
    }
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }
    override func layout() {
        super.layout(); CATransaction.begin(); CATransaction.setDisableActions(true)
        previewLayer.frame = bounds; CATransaction.commit()
    }
}
