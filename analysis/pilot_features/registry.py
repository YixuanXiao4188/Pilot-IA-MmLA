"""Versioned extraction inventory; families are not independent ML predictors."""
from __future__ import annotations

CATALOG_VERSION = "interview-video-suite-v2"

# A new explicit inventory, not an invented reconstruction of the unavailable
# legacy registry. Each family maps to a runnable engine or derived-artifact step.
_SPECS = {
    "visual": {
        "face_landmarks": "478-point face mesh and validity",
        "facial_transform": "Raw facial transformation matrix",
        "head_orientation": "Pitch, yaw and roll in documented matrix axes",
        "shoulder_geometry": "Shoulder width, midpoint and image tilt",
        "body_pose": "Image/world pose landmarks with model visibility",
        "hand_landmarks": "Hand keypoints, handedness and availability",
        "face_blendshapes": "52 model blendshape scores, distinct from FACS AUs",
    },
    "visual_events": {
        "blink_events": "Bookended eye-closure candidates with duration and rate",
        "eye_closure_events": "Prolonged closure candidates and valid-eye exposure",
        "wink_events": "Unilateral eye-closure candidates",
        "head_motion": "Shoulder-relative head movement and stillness",
        "head_gesture_candidates": "Rule-defined nod/shake candidates",
        "gaze_excursions": "Camera-angle excursions and return candidates",
        "posture_dynamics": "Shoulder tilt and upper-body changes",
        "arm_geometry": "Observable shoulder/elbow/wrist geometry",
        "hand_motion": "Track-consistent hand speed and acceleration",
        "hand_face_proximity": "Projected near-face/mouth/chin candidates, not confirmed contact",
    },
    "gestures": {"hand_gesture_scores": "Pretrained hand-gesture category scores"},
    "openface": {
        "gaze_angles": "OpenFace camera-relative yaw and pitch",
        "facial_action_units": "Eight raw AU scores, not calibrated muscle intensity",
        "facial_expression_scores": "Pretrained expression-head scores, not a person's verified emotion",
    },
    "audio": {
        "speech_activity": "Silero probabilities and unpadded speech intervals",
        "pitch_trajectory": "Praat voiced F0 with missing unvoiced samples",
        "amplitude_trajectory": "Uncalibrated RMS amplitude",
        "draft_transcript": "Local English ASR draft and segments",
        "word_timestamps": "Timed words, probabilities and separately unresolved words",
    },
    "acoustics": {
        "pause_structure": "Within-response pause lengths and exposure",
        "first_vocalization": "Observed detected-speech onset",
        "pitch_dynamics": "Pitch range, variation and slopes",
        "amplitude_dynamics": "RMS range and variation",
        "voice_quality": "Eligible HNR, jitter and shimmer estimates",
        "formants": "Praat formant estimates with eligibility masks",
        "spectral_descriptors": "Frame/window spectral measurements",
        "terminal_intonation": "Utterance-ending pitch-contour descriptors",
        "prolongation_candidates": "Rule-defined sustained-voicing candidates",
    },
    "language": {
        "filled_pauses": "Recognized filler identity, timing and neighboring gaps",
        "repeat_repair_candidates": "Lexical repetitions and repair-marker candidates",
        "metatalk": "Explicit versioned lexical cues",
        "hedges": "Lexical hedge candidates, not confidence measurements",
        "recall_nonanswer_cues": "Explicit recall/nonanswer wording",
        "source_admission_cues": "Explicit source/tool words; kept out of primary automatic predictors",
        "lexical_diversity": "Draft-derived token/type summaries",
        "answer_onset_candidate": "Heuristic first substantive-token timing",
    },
    "ez": {
        "remote_pulse_estimate": "POS/CHROM skin-color pulse estimate with signal-quality abstention",
        "object_detection": "Pretrained COCO object boxes and scores",
        "color_tracking": "Versioned image-color tracks",
        "fiducial_tracking": "ArUco marker detections and geometry",
        "speech_expression_scores": "EZ-MMLA referenced speech-model class scores, not verified emotion",
    },
    "primary": {"compact_predictors": "The plan's fixed 12+2 window dictionary"},
    "admission": {"response_regions": "Recorded/provisional response-region provenance"},
    "review": {"transcript_reference": "Reference import, edit provenance, WER/CER when supported"},
    "study": {"participant_reports": "Original retrospective interval labels, uncertainty and window overlap; not private-thought ground truth",
              "assignment_provenance": "Recorded assistance availability and assignment source outside all automatic predictors"},
    "learning": {"grouped_research_benchmarks": "Fixed L2 learner with training-only transforms, participant holdouts and explicit target provenance"},
    "quality": {"data_integrity_and_missingness": "Hashes, clocks, missing exposure, failures and source-preserving QA"},
}

FAMILIES = [
    {"id": identifier, "component": component, "description": description,
     "implementation": "implemented", "measurement_accuracy": "requires_source_specific_evaluation"}
    for component, families in _SPECS.items() for identifier, description in families.items()
]

UNOBSERVABLE = [
    {"id": "calibrated_screen_application_gaze", "reason": "No recorded calibration/screen geometry establishes application-level point of gaze."},
    {"id": "actual_cluely_consultation", "reason": "Ordinary camera/microphone recordings and confirmations are not tool-use telemetry."},
    {"id": "private_cognitive_state", "reason": "Visible/audible measurements and model scores do not establish private thought."},
]

EZ_MAPPING = [
    {"capability": "body_pose", "implementation": "MediaPipe Pose Tasks", "relationship": "same measurement family; modern local alternative to PoseNet/RTMPose", "source": "https://mmla.gse.harvard.edu/tools/rtmpose/"},
    {"capability": "hand_keypoints_and_gestures", "implementation": "MediaPipe Hands and GestureRecognizer", "relationship": "same measurement family; local multi-hand path", "source": "https://mmla.gse.harvard.edu/tools/handpose/"},
    {"capability": "gaze", "implementation": "OpenFace 3.0", "relationship": "camera-angle gaze; no retrospective WebGazer calibration", "source": "https://mmla.gse.harvard.edu/tools/gaze-estimation-js/"},
    {"capability": "facial_expression", "implementation": "OpenFace pretrained expression head", "relationship": "model scores kept separate from psychological interpretation", "source": "https://mmla.gse.harvard.edu/tools/"},
    {"capability": "speech_expression", "implementation": "EZ-referenced Wav2Vec2 ONNX model", "relationship": "same referenced model run locally", "source": "https://mmla.gse.harvard.edu/tools/speech-emotion-recognition/"},
    {"capability": "speech_transcription", "implementation": "faster-whisper small.en", "relationship": "local Whisper implementation with word times", "source": "https://mmla.gse.harvard.edu/tools/speech-to-text/"},
    {"capability": "remote_pulse", "implementation": "POS and CHROM", "relationship": "classical signal-processing alternatives; not the EZ TS-CAN neural model", "source": "https://mmla.gse.harvard.edu/tools/rppg-toolbox/"},
    {"capability": "objects_colors_markers", "implementation": "torchvision SSDLite COCO and OpenCV color/ArUco", "relationship": "local prerecorded-video implementations", "source": "https://mmla.gse.harvard.edu/tools/"},
]


def catalog(component_results=None):
    results = component_results or {}
    families = [dict(row, runtime_status=results.get(row["component"], {}).get("status", "not_run")) for row in FAMILIES]
    return {"version": CATALOG_VERSION, "family_count": len(families), "families": families,
            "ez_mmla_mapping": EZ_MAPPING, "not_observable_from_current_capture": UNOBSERVABLE,
            "legacy_parity": "The original 35-family registry was not supplied. This is an explicit replacement inventory, not certified one-to-one parity.",
            "predictor_policy": "Expanded measurements are research outputs. The primary model whitelist remains the predeclared 12+2 dictionary."}
