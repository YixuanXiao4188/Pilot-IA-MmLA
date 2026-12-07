"""Offline MediaPipe Tasks trajectories, with explicit quality and missingness.

No person identifier is tracked across frames. Primary-face derived measures are
only emitted when exactly one unclipped face is detected. Blendshapes are model
coefficients, not FACS action units. No screen gaze or calibrated gaze is inferred.
Heavy dependencies and the decoder are imported only by ``extract_visual``.
"""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import tempfile
from typing import Any
import urllib.request


DOCUMENTATION = {
    "face": "https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python",
    "pose": "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python",
    "hands": "https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python",
}
MODEL_URLS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
}
# SHA256 of the official HTTPS version-1 artifacts downloaded and checked while
# building this extractor. These are reproducibility pins, not signed model cards.
MODEL_SHA256 = {
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "pose_landmarker_full.task": "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
}
FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
CLIP_MARGIN = 0.01
POSE_CONFIDENCE = 0.5


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _cross(a: list[float], b: list[float]) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _unit(vector: list[float]) -> list[float]:
    length = math.sqrt(_dot(vector, vector))
    if length < 1e-9:
        raise ValueError("degenerate facial rotation matrix")
    return [x / length for x in vector]


def rotation_to_euler(matrix: Any) -> tuple[float, float, float]:
    """Return pitch, yaw, roll in degrees for R = Rz(roll) Ry(yaw) Rx(pitch).

    Uses the 3x3 block of the canonical-face to runtime-face transform. Positive
    rotations follow the right-hand rule around the matrix's X, Y and Z axes;
    this is an explicit mathematical convention, not a calibrated anatomical
    nod/turn direction. Translation and positive column scale are removed.
    At gimbal lock (|yaw|=90) pitch is fixed at zero; the roll is non-unique.
    Reject reflections, non-finite values and substantial shear.
    """
    try:
        values = [[float(matrix[i][j]) for j in range(3)] for i in range(3)]
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError("facial transform must contain a 3x3 rotation") from exc
    if not all(math.isfinite(x) for row in values for x in row):
        raise ValueError("non-finite facial transform")
    columns = [_unit([values[i][j] for i in range(3)]) for j in range(3)]
    if max(abs(_dot(columns[i], columns[j])) for i, j in ((0, 1), (0, 2), (1, 2))) > 0.02:
        raise ValueError("facial transform has substantial shear")
    if _dot(_cross(columns[0], columns[1]), columns[2]) < 0.98:
        raise ValueError("facial transform is reflected or non-rotational")
    # Remove small numerical drift while retaining the right-handed basis.
    c0 = columns[0]
    c1 = _unit([columns[1][i] - _dot(c0, columns[1]) * c0[i] for i in range(3)])
    c2 = _cross(c0, c1)
    r = [[c0[i], c1[i], c2[i]] for i in range(3)]
    yaw = math.asin(max(-1.0, min(1.0, -r[2][0])))
    if abs(math.cos(yaw)) > 1e-7:
        pitch = math.atan2(r[2][1], r[2][2])
        roll = math.atan2(r[1][0], r[0][0])
    else:
        pitch = 0.0
        roll = math.atan2(-r[0][1], r[1][1])
    return tuple(math.degrees(x) for x in (pitch, yaw, roll))


def _landmarks(sets: Any) -> list[list[dict[str, float | None]]]:
    return [[{key: _number(getattr(point, key, None))
              for key in ("x", "y", "z", "visibility", "presence")}
             for point in points] for points in (sets or [])]


def _categories(sets: Any) -> list[list[dict[str, Any]]]:
    return [[{"category_name": getattr(category, "category_name", None),
              "display_name": getattr(category, "display_name", None),
              "score": _number(getattr(category, "score", None)),
              "index": getattr(category, "index", None)}
             for category in categories] for categories in (sets or [])]


def _point_valid(point: dict[str, Any], *, confidence: bool = False) -> bool:
    if not all(_finite(point.get(k)) for k in ("x", "y", "z")):
        return False
    if confidence and not all(_finite(point.get(k)) and point[k] >= POSE_CONFIDENCE
                              for k in ("presence", "visibility")):
        return False
    return True


def _inside(point: dict[str, Any], margin: float = CLIP_MARGIN) -> bool:
    return (point.get("x") is not None and point.get("y") is not None
            and margin < point["x"] < 1 - margin
            and margin < point["y"] < 1 - margin)


def face_is_clipped(points: list[dict[str, Any]], margin: float = CLIP_MARGIN) -> bool:
    """Conservative face-oval edge flag, including invalid or truncated meshes."""
    return (len(points) < 478 or any(not _point_valid(points[i])
            or not _inside(points[i], margin) for i in FACE_OVAL))


def shoulder_geometry(points: list[dict[str, Any]], width: int, height: int) -> dict[str, Any]:
    """Aspect-corrected image geometry; no claim of 3D posture measurement."""
    empty = {"shoulders_valid": False, "shoulder_width_pixels": None,
             "shoulder_midpoint_pixels": None, "shoulder_tilt_deg": None}
    if len(points) < 13 or width <= 0 or height <= 0:
        return empty
    left, right = points[11], points[12]
    if not all(_point_valid(p, confidence=True) and _inside(p) for p in (left, right)):
        return empty
    a, b = ([left["x"] * width, left["y"] * height],
            [right["x"] * width, right["y"] * height])
    shoulder_width = math.dist(a, b)
    if shoulder_width < 2:
        return empty
    # Sorting by image x keeps the angle near zero for horizontal shoulders,
    # regardless of anatomical naming and unverified image mirroring.
    first, second = sorted((a, b), key=lambda p: p[0])
    return {"shoulders_valid": True, "shoulder_width_pixels": shoulder_width,
            "shoulder_midpoint_pixels": [(a[i] + b[i]) / 2 for i in range(2)],
            "shoulder_tilt_deg": math.degrees(math.atan2(second[1] - first[1], second[0] - first[0]))}


class MotionTracker:
    """First-difference speed, reset at invalid samples and temporal gaps."""

    def __init__(self) -> None:
        self.previous: tuple[float, float, tuple[float, float]] | None = None

    def update(self, t: float, end: float, position: tuple[float, float] | None) -> float | None:
        speed = None
        if position is not None and self.previous is not None:
            previous_t, previous_end, previous_position = self.previous
            dt = t - previous_t
            # PTS intervals must touch; never bridge missing/undecoded time.
            if dt > 0 and abs(t - previous_end) <= max(1e-6, dt * 0.05):
                speed = math.dist(position, previous_position) / dt
        self.previous = (t, end, position) if position is not None else None
        return speed


def build_sample(t: float, end: float, width: int, height: int, face_result: Any,
                 pose_result: Any, hand_result: Any, tracker: MotionTracker) -> dict[str, Any]:
    """Convert actual Tasks results; pure enough for synthetic geometry controls."""
    faces = _landmarks(getattr(face_result, "face_landmarks", []))
    poses = _landmarks(getattr(pose_result, "pose_landmarks", []))
    hands = _landmarks(getattr(hand_result, "hand_landmarks", []))
    matrix_values = getattr(face_result, "facial_transformation_matrixes", [])
    matrices = [[[ _number(value) for value in row] for row in matrix]
                for matrix in (matrix_values if matrix_values is not None else [])]
    flags: list[str] = []
    count = len(faces)
    clipped = any(face_is_clipped(face) for face in faces) if faces else False
    face_valid = (count == 1 and not clipped and all(_point_valid(p) for p in faces[0]))
    if count == 0:
        flags.append("no_face")
    if count > 1:
        flags.append("multiple_faces_primary_identity_ambiguous")
    if clipped:
        flags.append("face_clipped_or_mesh_invalid")
    row: dict[str, Any] = {
        "t": float(t), "end": float(end), "image_width": width, "image_height": height,
        "face_count": count, "face_count_at_limit": count >= 2,
        "face_valid": face_valid, "face_clipped": clipped,
        "head_pitch_deg": None, "head_yaw_deg": None, "head_roll_deg": None,
        "head_pose_valid": False, "head_relative_shoulder_x": None,
        "head_relative_shoulder_y": None, "head_relative_shoulder_speed": None,
        "face_landmarks": faces, "face_transformation_matrices": matrices,
        "face_blendshapes": _categories(getattr(face_result, "face_blendshapes", [])),
        "pose_count": len(poses), "pose_landmarks": poses,
        "pose_world_landmarks": _landmarks(getattr(pose_result, "pose_world_landmarks", [])),
        "hand_count": len(hands), "hand_landmarks": hands,
        "hand_world_landmarks": _landmarks(getattr(hand_result, "hand_world_landmarks", [])),
        "handedness": _categories(getattr(hand_result, "handedness", [])),
        "hand_proximity": [], "quality_flags": flags,
    }
    geometry = shoulder_geometry(poses[0], width, height) if len(poses) == 1 else shoulder_geometry([], width, height)
    row.update(geometry)
    if not geometry["shoulders_valid"]:
        flags.append("shoulders_missing_low_confidence_clipped_or_ambiguous")
    if face_valid:
        try:
            pitch, yaw, roll = rotation_to_euler(matrices[0])
            row.update(head_pitch_deg=pitch, head_yaw_deg=yaw, head_roll_deg=roll, head_pose_valid=True)
            if abs(yaw) >= 89:
                flags.append("euler_near_gimbal_lock")
        except (ValueError, IndexError):
            flags.append("facial_transform_missing_or_invalid")
    position = None
    if face_valid and geometry["shoulders_valid"]:
        # Nose tip (face index 1), not an inferred center of mass.
        nose = faces[0][1]
        midpoint, scale = geometry["shoulder_midpoint_pixels"], geometry["shoulder_width_pixels"]
        position = ((nose["x"] * width - midpoint[0]) / scale,
                    (nose["y"] * height - midpoint[1]) / scale)
        row["head_relative_shoulder_x"], row["head_relative_shoulder_y"] = position
    row["head_relative_shoulder_speed"] = tracker.update(t, end, position)
    if not hands:
        flags.append("hands_not_detected_not_evidence_of_absence")
    face_pixels = [(p["x"] * width, p["y"] * height) for p in faces[0]] if face_valid else []
    for index, hand in enumerate(hands):
        valid_hand = len(hand) == 21 and all(_point_valid(p) and _inside(p, 0) for p in hand)
        if not valid_hand:
            flags.append(f"hand_{index}_clipped_or_landmarks_invalid")
        distance = min((math.dist((p["x"] * width, p["y"] * height), f)
                        for p in hand for f in face_pixels), default=None) if valid_hand and face_valid else None
        row["hand_proximity"].append({
            "hand_index": index, "hand_valid": valid_hand,
            "min_face_distance_pixels": distance,
            "min_face_distance_shoulder_widths": (distance / geometry["shoulder_width_pixels"]
                if distance is not None and geometry["shoulders_valid"] else None),
            "interpretation": "projected_2d_landmark_distance_not_contact",
        })
    return row


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_models(model_dir: Path) -> dict[str, dict[str, Any]]:
    """Cache official versioned model assets; record and recheck content hashes.

    Pinned SHA256 and receipts establish local reproducibility, not an
    independently signed upstream checksum. Preexisting assets are checked too.
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict[str, Any]] = {}
    for filename, url in MODEL_URLS.items():
        path = model_dir / filename
        receipt = model_dir / (filename + ".provenance.json")
        downloaded = False
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=model_dir, suffix=".download", delete=False) as temporary:
                temporary_path = Path(temporary.name)
                try:
                    request = urllib.request.Request(url, headers={"User-Agent": "InterviewPilot-research-extractor/1"})
                    with urllib.request.urlopen(request, timeout=120) as response:
                        while block := response.read(1024 * 1024):
                            temporary.write(block)
                    temporary.close()
                    if temporary_path.stat().st_size < 100_000:
                        raise ValueError(f"model download is unexpectedly small: {filename}")
                    temporary_path.replace(path)
                    downloaded = True
                finally:
                    temporary_path.unlink(missing_ok=True)
        digest = _sha256(path)
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if record.get("sha256") != digest:
                raise ValueError(f"cached model hash differs from provenance receipt: {filename}")
        if digest != MODEL_SHA256[filename]:
            raise ValueError(f"model hash differs from pinned official asset: {filename}")
        if not receipt.exists():
            record = {"filename": filename, "source_url": url,
                      "source": "official_google_download" if downloaded else "preexisting_asset_origin_unverified",
                      "sha256": digest, "size_bytes": path.stat().st_size,
                      "recorded_at": datetime.now(timezone.utc).isoformat()}
            receipt.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        records[filename] = dict(record, path=str(path.resolve()))
    return records


def extract_visual(media_path: Path, output_dir: Path, model_dir: Path, *,
                   max_seconds: float | None = None, stride: int = 1) -> dict[str, Any]:
    """Run face, pose and hand Tasks on every decoded frame by default.

    Rows retain decoder PTS times ``[t,end)``. MediaPipe integer-millisecond
    timestamps are separately recorded and made strictly monotonic only for the
    inference API, never substituted for source timestamps. A stride >1 is an
    explicit preview/throughput setting and is recorded in metadata.
    """
    media_path, output_dir, model_dir = Path(media_path), Path(output_dir), Path(model_dir)
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    warnings = ["Blendshapes are not FACS action units.",
                "No calibrated gaze, screen area, attention, emotion or assistance inference is produced.",
                "Head angles are mathematical matrix rotations; anatomical sign, mirroring and accuracy need footage validation.",
                "Hand proximity is projected 2D landmark distance, not physical contact."]
    metadata: dict[str, Any] = {
        "method": "mediapipe_tasks_face_pose_hands", "schema_version": 1,
        "media_path": str(media_path.resolve()), "stride": stride, "max_seconds": max_seconds,
        "sampling": "every_decoded_frame" if stride == 1 else "explicit_frame_stride_preview",
        "documentation": DOCUMENTATION, "frames_processed": 0,
        "head_angle_convention": "R=Rz(roll)@Ry(yaw)@Rx(pitch); right-hand matrix axes; degrees",
        "head_relative_shoulder_convention": "nose_tip_minus_shoulder_midpoint_in_pixels/shoulder_width; x image-right, y image-down; speed widths/second",
        "shoulder_tilt_convention": "atan2(image-down change, image-right change), degrees; shoulder endpoints sorted by image x",
        "quality_thresholds": {"face_edge_margin_fraction": CLIP_MARGIN,
                               "shoulder_visibility_and_presence_min": POSE_CONFIDENCE,
                               "max_faces": 2, "max_poses": 2, "max_hands": 2},
        "gaze_status": "unavailable_requires_validated_calibration",
        "facs_au_status": "unavailable_blendshapes_retained_separately",
    }
    result: dict[str, Any] = {"status": "unavailable", "samples_file": None,
                              "metadata": metadata, "warnings": warnings}
    try:
        import mediapipe as mp
        import numpy as np
        from .media import iter_video
        metadata["dependency_versions"] = {name: importlib.metadata.version(name)
                                            for name in ("mediapipe", "numpy")}
        models = ensure_models(model_dir)
        metadata["models"] = models
        vision = mp.tasks.vision
        base = mp.tasks.BaseOptions
        mode = vision.RunningMode.VIDEO
        face_options = vision.FaceLandmarkerOptions(
            base_options=base(model_asset_path=models["face_landmarker.task"]["path"]),
            running_mode=mode, num_faces=2, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        pose_options = vision.PoseLandmarkerOptions(
            base_options=base(model_asset_path=models["pose_landmarker_full.task"]["path"]),
            running_mode=mode, num_poses=2, min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5, min_tracking_confidence=0.5,
            output_segmentation_masks=False)
        hand_options = vision.HandLandmarkerOptions(
            base_options=base(model_asset_path=models["hand_landmarker.task"]["path"]),
            running_mode=mode, num_hands=2, min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
        with ExitStack() as stack:
            face = stack.enter_context(vision.FaceLandmarker.create_from_options(face_options))
            pose = stack.enter_context(vision.PoseLandmarker.create_from_options(pose_options))
            hand = stack.enter_context(vision.HandLandmarker.create_from_options(hand_options))
            output_dir.mkdir(parents=True, exist_ok=True)
            partial_path = output_dir / "visual_samples.partial.jsonl.gz"
            final_path = output_dir / "visual_samples.jsonl.gz"
            result["samples_file"] = str(partial_path.resolve())
            tracker = MotionTracker()
            previous_ms = -1
            counts = {"face_valid": 0, "head_pose_valid": 0, "shoulders_valid": 0,
                      "multiple_faces": 0, "face_clipped": 0, "hands_detected": 0}
            adjusted_timestamps = 0
            result["status"] = "failed"
            with gzip.open(partial_path, "wt", encoding="utf-8") as destination:
                for t, end, rgb in iter_video(media_path, max_seconds=max_seconds, stride=stride):
                    if not (math.isfinite(t) and math.isfinite(end) and end > t >= 0):
                        raise ValueError(f"decoder returned invalid source interval: {t}, {end}")
                    timestamp_ms = max(previous_ms + 1, int(round(t * 1000)))
                    adjusted_timestamps += timestamp_ms != int(round(t * 1000))
                    previous_ms = timestamp_ms
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                    sample = build_sample(t, end, int(rgb.shape[1]), int(rgb.shape[0]),
                                          face.detect_for_video(image, timestamp_ms),
                                          pose.detect_for_video(image, timestamp_ms),
                                          hand.detect_for_video(image, timestamp_ms), tracker)
                    sample["inference_timestamp_ms"] = timestamp_ms
                    destination.write(json.dumps(sample, allow_nan=False, separators=(",", ":")) + "\n")
                    metadata["frames_processed"] += 1
                    for key in ("face_valid", "head_pose_valid", "shoulders_valid", "face_clipped"):
                        counts[key] += bool(sample[key])
                    counts["multiple_faces"] += sample["face_count"] > 1
                    counts["hands_detected"] += sample["hand_count"] > 0
                    metadata["source_end_seconds"] = end
            metadata["frame_quality_counts"] = counts
            metadata["inference_timestamp_adjustments"] = adjusted_timestamps
            metadata["primary_face_identity_tracking"] = "none; ambiguous frames invalidated"
            if metadata["frames_processed"]:
                partial_path.replace(final_path)
                result.update(status="complete", samples_file=str(final_path.resolve()))
                if not counts["face_valid"]:
                    warnings.append("No valid single-face samples; facial measures are missing.")
                if not counts["shoulders_valid"]:
                    warnings.append("No valid shoulder samples; shoulder-relative measures are missing.")
            else:
                result["status"] = "unavailable"
                warnings.append("No decoded video frames were available.")
    except Exception as exc:
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        warnings.append("Visual extraction did not complete; do not interpret partial output as full-clip coverage.")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "visual_metadata.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result
