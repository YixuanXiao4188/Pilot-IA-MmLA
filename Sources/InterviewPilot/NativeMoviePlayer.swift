import AVKit
import SwiftUI

/// Use the native AppKit player rather than the generic SwiftUI VideoPlayer
/// overlay, which crashes during metadata initialization with this SDK/runtime
/// combination. Both prompt playback and participant replay share this view.
struct NativeMoviePlayer: NSViewRepresentable {
    var player: AVPlayer?
    var controlsEnabled = true

    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = controlsEnabled ? .inline : .none
        view.showsFullScreenToggleButton = false
        view.allowsPictureInPicturePlayback = false
        view.allowsVideoFrameAnalysis = false
        view.videoGravity = .resizeAspect
        view.player = player
        return view
    }

    func updateNSView(_ view: AVPlayerView, context: Context) {
        if view.player !== player { view.player = player }
        view.controlsStyle = controlsEnabled ? .inline : .none
    }

    static func dismantleNSView(_ view: AVPlayerView, coordinator: ()) {
        view.player?.pause()
        view.player = nil
    }
}
