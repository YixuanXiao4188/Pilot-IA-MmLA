"""Additional prerecorded-video modalities mapped to the EZ-MMLA catalog.

Local implementations are named explicitly: POS/CHROM are not TS-CAN, and
torchvision SSDLite is not YOLOv10. No recordings leave this process. Pulse and
expression outputs are unvalidated research signals, not medical measurements
or verified psychological states. Missing evidence remains missing.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import math
from pathlib import Path
import urllib.request

SER_REPO = "onnx-community/wav2vec2-base-Speech_Emotion_Recognition-ONNX"
SER_REVISION = "8aad397ba03ded6b7613c178ed708c91a9081b6b"
SER_LABELS = ("SAD", "ANGRY", "DISGUST", "FEAR", "HAPPY", "NEUTRAL")
COCO_LABELS = tuple(("person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush").split("|"))
SSD_NAME = "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
SSD_URL = f"https://download.pytorch.org/models/{SSD_NAME}"
MODEL_HASHES = {
    SSD_NAME: "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2",
    "speech-expression/config.json": "32367f3f18d56e0b8e22b235b4bf91381bccb071d052d1fcf8b8485530871d24",
    "speech-expression/preprocessor_config.json": "8cdfd65ff4115423185a1512bdae100e2e0cd744f5b322417429944aaafd0827",
    "speech-expression/onnx/model_quantized.onnx": "97545d7a08d8f29e41b84f46229603528aad9099301326db69e34ae9818c12ae",
}
PATCHES = {
    "forehead": (10, 109, 108, 151, 337, 338),
    "left_cheek": (50, 101, 205, 187, 123, 116),
    "right_cheek": (280, 330, 425, 411, 352, 345),
}
SOURCE_MAP = {
    "body_face_hands": {"ez": "https://mmla.gse.harvard.edu/tools/", "implementation": "Existing MediaPipe face, pose, hand and gesture tracks"},
    "gaze_au_expression": {"ez": "https://mmla.gse.harvard.edu/tools/", "implementation": "Existing OpenFace 3.0 gaze, AU and expression-head scores"},
    "rppg": {"ez": "https://mmla.gse.harvard.edu/tools/rppg-toolbox/run/", "implementation": "POS+CHROM classical research baselines, not EZ TS-CAN", "references": ["https://doi.org/10.1109/TBME.2016.2609282", "https://doi.org/10.1109/TBME.2013.2266196"]},
    "objects": {"ez": "https://mmla.gse.harvard.edu/tools/yolov10-object-detector/run/", "implementation": "Torchvision SSDLite320 MobileNetV3 COCO_V1, not YOLOv10", "reference": "https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html"},
    "color": {"ez": "https://mmla.gse.harvard.edu/tools/tracking-js-color-tracker/run/", "implementation": "HSV connected components with color centroids; no object identity inference"},
    "fiducials": {"ez": "https://mmla.gse.harvard.edu/tools/js-aruco-marker-detector/run/", "implementation": "OpenCV ArUco 4x4_50 and ARUCO_ORIGINAL dictionaries; image-space corners only"},
    "speech_expression": {"ez": "https://mmla.gse.harvard.edu/tools/speech-emotion-recognition/run/", "implementation": "Same onnx-community Wav2Vec2 six-category model, quantized ONNX CPU"},
}


def ensure_ez_models(model_dir, *, download=True):
    from .common import sha256
    root = Path(model_dir)
    if root.name != "ez_mmla":
        root = root / "ez_mmla"
    artifacts = []
    for relative, expected in MODEL_HASHES.items():
        path = root / relative
        source = (SSD_URL if relative == SSD_NAME else
                  f"https://huggingface.co/{SER_REPO}/resolve/{SER_REVISION}/{relative.removeprefix('speech-expression/')}")
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing EZ modality weight: {path}; run setup-models")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".download")
            try:
                with urllib.request.urlopen(source, timeout=60) as response, temporary.open("wb") as target:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        target.write(chunk)
                if sha256(temporary) != expected:
                    raise ValueError(f"Model SHA-256 mismatch: {relative}")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        digest = sha256(path)
        if digest != expected:
            raise ValueError(f"Model SHA-256 mismatch: {path}; retained original file")
        artifacts.append({"name": relative, "path": str(path.resolve()), "source_url": source,
                          "sha256": digest, "size_bytes": path.stat().st_size})
    return {"root": str(root.resolve()), "artifacts": artifacts, "speech_revision": SER_REVISION}


def category_scores(logits, labels):
    values = [float(v) for v in logits]
    if len(values) != len(labels) or not all(math.isfinite(v) for v in values):
        return {"valid": False, "logits": {k: None for k in labels},
                "scores": {k: None for k in labels}, "top_category": None}
    weights = [math.exp(v - max(values)) for v in values]
    return {"valid": True, "logits": dict(zip(labels, values)),
            "scores": dict(zip(labels, [v / sum(weights) for v in weights])),
            "top_category": labels[max(range(len(values)), key=values.__getitem__)]}


class ObjectDetector:
    """Actual pretrained COCO detector; no embeddings or person identity."""
    def __init__(self, model_dir):
        import torch
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
        from .common import sha256
        root = Path(model_dir)
        root = root if root.name == "ez_mmla" else root / "ez_mmla"
        path = root / SSD_NAME
        if not path.exists() or sha256(path) != MODEL_HASHES[SSD_NAME]:
            raise ValueError("Official SSDLite model is missing or hash-mismatched; run setup-models")
        self.torch = torch
        self.labels = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.meta["categories"]
        self.model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=len(self.labels))
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.model.eval()

    def predict(self, rgb, threshold=0.45):
        import numpy as np
        tensor = self.torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255
        with self.torch.inference_mode():
            prediction = self.model([tensor])[0]
        boxes = []
        for box, label, score in zip(prediction["boxes"].tolist(), prediction["labels"].tolist(), prediction["scores"].tolist()):
            if score >= threshold and all(math.isfinite(float(v)) for v in box + [score]):
                boxes.append({"label_id": label, "label": self.labels[label], "score": score, "bbox_xyxy": box})
        return boxes


def color_blobs(rgb):
    """Fixed HSV color masks and image components, not semantic object labels."""
    import cv2
    import numpy as np
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    bands = {"red": [(0, 10), (170, 180)], "yellow": [(20, 35)], "green": [(36, 85)],
             "cyan": [(86, 100)], "blue": [(101, 130)], "magenta": [(131, 169)]}
    result = []
    for color, intervals in bands.items():
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for low, high in intervals:
            mask |= cv2.inRange(hsv, (low, 90, 50), (high, 255, 255))
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        for index in range(1, count):
            x, y, width, height, area = [int(v) for v in stats[index]]
            if area >= max(25, rgb.shape[0] * rgb.shape[1] * 0.001):
                result.append({"color": color, "area_pixels": area, "area_fraction": area / mask.size,
                               "bbox_xyxy": [x, y, x + width, y + height],
                               "centroid_xy": centers[index].tolist()})
    return sorted(result, key=lambda row: row["area_pixels"], reverse=True)


def marker_detections(rgb):
    import cv2
    result = []
    for name in ("DICT_4X4_50", "DICT_ARUCO_ORIGINAL"):
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)))
        corners, identifiers, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if identifiers is not None:
            for identifier, points in zip(identifiers.reshape(-1).tolist(), corners):
                result.append({"dictionary": name, "marker_id": int(identifier),
                               "corners_xy": points.reshape(-1, 2).tolist(),
                               "center_xy": points.reshape(-1, 2).mean(axis=0).tolist()})
    return result


def skin_patch_sample(rgb, face_row):
    """Anatomical skin-candidate polygons; avoid fixed skin-tone thresholds."""
    import cv2
    import numpy as np
    missing = {"rppg_rgb_valid": False, "rgb_mean": None, "face_center_xy": None,
               "face_scale_pixels": None, "patches": [], "rppg_reason": "face_unassessable"}
    if not face_row or not face_row.get("face_valid") or face_row.get("face_count") != 1:
        return missing
    faces = face_row.get("face_landmarks", [])
    if len(faces) != 1 or len(faces[0]) < 478:
        return missing
    landmarks, height, width = faces[0], rgb.shape[0], rgb.shape[1]
    try:
        points = np.asarray([[float(p["x"]) * width, float(p["y"]) * height] for p in landmarks])
    except (KeyError, TypeError, ValueError):
        return dict(missing, rppg_reason="invalid_face_landmarks")
    if (not np.isfinite(points).all() or np.any(points[:, 0] < 0) or np.any(points[:, 0] > width)
            or np.any(points[:, 1] < 0) or np.any(points[:, 1] > height)):
        return missing
    low, high = points.min(axis=0), points.max(axis=0)
    patches = []
    for name, indices in PATCHES.items():
        polygon = cv2.convexHull(np.rint(points[list(indices)]).astype(np.int32))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, polygon, 1)
        pixels = rgb[mask.astype(bool)].astype(float)
        if len(pixels) < 50:
            continue
        keep = (pixels.min(axis=1) > 5) & (pixels.max(axis=1) < 250)
        if keep.mean() < 0.8 or keep.sum() < 50:
            continue
        patches.append({"name": name, "rgb": pixels[keep].mean(axis=0).tolist(),
                        "pixel_count": int(keep.sum()), "unclipped_pixel_fraction": float(keep.mean())})
    if len(patches) < 2:
        return dict(missing, rppg_reason="insufficient_unclipped_skin_candidate_pixels", patches=patches)
    return {"rppg_rgb_valid": True, "rgb_mean": np.mean([p["rgb"] for p in patches], axis=0).tolist(),
            "face_center_xy": ((low + high) / 2).tolist(), "face_scale_pixels": float(max(high - low)),
            "patches": patches, "rppg_reason": None}


def _pulse_waveforms(rgb, sample_rate):
    import numpy as np
    from scipy import signal
    colors = np.asarray(rgb, dtype=float)
    size = max(3, int(math.ceil(1.6 * sample_rate)))
    pos, exposure = np.zeros(len(colors)), np.zeros(len(colors))
    for end in range(size, len(colors) + 1):
        segment = colors[end - size:end]
        normalized = segment / segment.mean(axis=0) - 1
        first = normalized[:, 1] - normalized[:, 2]
        second = -2 * normalized[:, 0] + normalized[:, 1] + normalized[:, 2]
        if second.std() > 1e-10:
            candidate = first + first.std() / second.std() * second
            pos[end - size:end] += candidate - candidate.mean()
            exposure[end - size:end] += 1
    pos /= np.maximum(1, exposure)
    normalized = colors / colors.mean(axis=0) - 1
    x = 3 * normalized[:, 0] - 2 * normalized[:, 1]
    y = 1.5 * normalized[:, 0] + normalized[:, 1] - 1.5 * normalized[:, 2]
    sos = signal.butter(3, [0.7, 3.0], btype="bandpass", fs=sample_rate, output="sos")
    x, y = signal.sosfiltfilt(sos, x), signal.sosfiltfilt(sos, y)
    chrom = x - (x.std() / y.std()) * y if y.std() > 1e-10 else np.zeros(len(colors))
    return signal.sosfiltfilt(sos, signal.detrend(pos)), signal.detrend(chrom)


def _spectral_peak(waveform, sample_rate):
    import numpy as np
    from scipy import signal
    if not np.isfinite(waveform).all() or np.std(waveform) < 1e-8:
        return None
    frequencies, power = signal.periodogram(waveform, fs=sample_rate, window="hann", detrend="linear")
    keep = (frequencies >= .7) & (frequencies <= 3)
    f, p = frequencies[keep], power[keep]
    if not len(p) or p.sum() <= 0:
        return None
    peak = int(np.argmax(p))
    concentrated = float(p[abs(f - f[peak]) <= .1].sum() / p.sum())
    return {"bpm": float(60 * f[peak]), "spectral_concentration": concentrated,
            "frequency_bin_bpm": float(60 * sample_rate / len(waveform))}


def estimate_pulse(rows, start, end, *, include_waveform=False):
    """Strict abstention on sparse, moving, unstable or nonpulsatile windows."""
    import numpy as np
    from .intervals import duration
    result = {"status": "abstain", "reason": None, "pulse_bpm_candidate": None,
              "pos_bpm": None, "chrom_bpm": None, "context_start": start, "context_end": end,
              "valid_rgb_fraction": 0.0}
    def abstain(reason):
        return dict(result, reason=reason)
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (start, end)) or start < 0 or end <= start:
        return abstain("invalid_context")
    valid = []
    for row in rows:
        if not row.get("rppg_rgb_valid"):
            continue
        if not all(type(row.get(key)) in (int, float) and math.isfinite(row[key]) for key in ("t", "end")) or row["t"] < 0 or row["end"] <= row["t"]:
            return abstain("invalid_source_timestamps")
        if row["end"] > start and row["t"] < end:
            valid.append(row)
    spans = [[max(start, r["t"]), min(end, r["end"])] for r in valid]
    result["valid_rgb_fraction"] = duration(spans) / (end - start)
    if any(current["t"] < previous["end"] - 1e-6 for previous, current in zip(valid, valid[1:])):
        return abstain("invalid_source_timestamps")
    if end - start < 10 - 1e-6:
        return abstain("less_than_10s_context")
    if result["valid_rgb_fraction"] < .95 or len(valid) < 150:
        return abstain("insufficient_valid_rgb_exposure")
    times = np.asarray([(r["t"] + r["end"]) / 2 for r in valid])
    steps = np.diff(times)
    if not np.isfinite(times).all() or not np.isfinite(steps).all() or np.any(steps <= 0):
        return abstain("invalid_source_timestamps")
    sample_rate = float(1 / np.median(steps)) if len(steps) and np.median(steps) > 0 else 0
    result["effective_fps"] = sample_rate if math.isfinite(sample_rate) else None
    if not math.isfinite(sample_rate) or sample_rate < 15 or sample_rate > 240 or np.max(steps) > .12:
        return abstain("sampling_rate_or_gap")
    try:
        colors = np.asarray([r["rgb_mean"] for r in valid], dtype=float)
        centers = np.asarray([r["face_center_xy"] for r in valid], dtype=float)
        scales = np.asarray([r["face_scale_pixels"] for r in valid], dtype=float)
    except (KeyError, ValueError, TypeError):
        return abstain("invalid_rgb_or_geometry")
    if (colors.shape != (len(valid), 3) or centers.shape != (len(valid), 2) or scales.shape != (len(valid),)
            or not np.isfinite(colors).all() or np.any(colors <= 5) or np.any(colors >= 250)
            or not np.isfinite(centers).all() or np.any(centers < 0)
            or not np.isfinite(scales).all() or np.any(scales < 16)):
        return abstain("invalid_rgb_or_geometry")
    luminance = colors.mean(axis=1)
    result["lighting_cv"] = float(luminance.std() / luminance.mean())
    with np.errstate(over="ignore", invalid="ignore"):
        motion = np.linalg.norm(np.diff(centers, axis=0), axis=1) / scales[1:]
    if not np.isfinite(motion).all():
        return abstain("invalid_rgb_or_geometry")
    result["motion_p95_face_widths_per_frame"] = float(np.quantile(motion, .95))
    if result["lighting_cv"] > .05 or np.max(abs(np.diff(luminance))) / luminance.mean() > .03:
        return abstain("unstable_lighting")
    if result["motion_p95_face_widths_per_frame"] > .01 or np.ptp(scales) / np.median(scales) > .15:
        return abstain("excessive_motion_or_scale_change")
    grid = np.arange(times[0], times[-1] + .1 / sample_rate, 1 / sample_rate)
    colors = np.column_stack([np.interp(grid, times, colors[:, i]) for i in range(3)])
    pos, chrom = _pulse_waveforms(colors, sample_rate)
    if not np.isfinite(pos).all() or not np.isfinite(chrom).all():
        return abstain("nonfinite_recovered_waveform")
    if include_waveform:
        result["waveform"] = [{"t": float(t), "pos": float(a), "chrom": float(b)} for t, a, b in zip(grid, pos, chrom)]
    first, second = _spectral_peak(pos, sample_rate), _spectral_peak(chrom, sample_rate)
    if first is None or second is None:
        return abstain("no_stable_chrominance_waveform")
    result.update(pos_bpm=first["bpm"], chrom_bpm=second["bpm"], pos_quality=first, chrom_quality=second)
    if min(first["spectral_concentration"], second["spectral_concentration"]) < .4:
        return abstain("diffuse_spectrum")
    if abs(first["bpm"] - second["bpm"]) > 8:
        return abstain("pos_chrom_disagreement")
    return dict(result, status="candidate", reason=None,
                pulse_bpm_candidate=(first["bpm"] + second["bpm"]) / 2,
                inference_scope="research signal candidate; not validated heart rate")


class SpeechExpression:
    def __init__(self, model_dir):
        import onnxruntime as ort
        from .common import sha256
        root = Path(model_dir)
        root = (root if root.name == "ez_mmla" else root / "ez_mmla") / "speech-expression"
        for name in ("config.json", "preprocessor_config.json", "onnx/model_quantized.onnx"):
            if not (root / name).exists() or sha256(root / name) != MODEL_HASHES[f"speech-expression/{name}"]:
                raise ValueError("Pinned speech-expression model/config missing or hash-mismatched")
        self.config = json.loads((root / "config.json").read_text())
        self.preprocessing = json.loads((root / "preprocessor_config.json").read_text())
        self.labels = tuple(self.config["id2label"][str(i)] for i in range(6))
        if self.labels != SER_LABELS or self.preprocessing.get("sampling_rate") != 16000:
            raise ValueError("Unexpected speech-expression class order or sampling rate")
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
        ort.disable_telemetry_events()
        self.session = ort.InferenceSession(str(root / "onnx/model_quantized.onnx"), sess_options=options, providers=["CPUExecutionProvider"])

    def predict(self, samples):
        import numpy as np
        values = np.asarray(samples, dtype=np.float32)
        if values.ndim != 1 or len(values) < 16000 or not np.isfinite(values).all():
            raise ValueError("Speech-expression needs >=1s finite mono 16kHz audio")
        if self.preprocessing.get("do_normalize"):
            values = (values - values.mean()) / np.sqrt(values.var() + 1e-7)
        output = self.session.run(None, {"input_values": values[None, :]})[0]
        return category_scores(np.asarray(output).reshape(-1).tolist(), self.labels)


def _speech_windows(media_path, model_dir, duration_seconds, audio_result, max_seconds):
    import numpy as np
    from .media import read_audio
    from .intervals import intersect, duration, windows
    from .audio import detect_speech
    engine = SpeechExpression(model_dir)
    waveform, sample_rate, valid = read_audio(media_path, max_seconds=max_seconds)
    speech = audio_result.get("speech_intervals") if audio_result and audio_result.get("vad_status") == "complete" else None
    if speech is None:
        speech, _, _ = detect_speech(waveform, sample_rate, valid, Path(model_dir))
    output = []
    for start, end in windows([[0, duration_seconds]], 5):
        exposure = duration(intersect([[start, end]], valid))
        speaking = duration(intersect([[start, end]], speech))
        row = {"start": start, "end": end, "valid_audio_seconds": exposure,
               "detected_speech_seconds": speaking, "status": "abstain", "reason": None,
               "logits": {k: None for k in SER_LABELS}, "scores": {k: None for k in SER_LABELS}, "top_category": None}
        if exposure < 5 - .001:
            row["reason"] = "audio_gap_or_incomplete_coverage"
        elif speaking < 1:
            row["reason"] = "less_than_1s_detected_speech"
        else:
            samples = waveform[round(start * sample_rate):round(end * sample_rate)]
            if np.sqrt(np.mean(samples ** 2)) < 1e-5:
                row["reason"] = "near_silent_audio"
            else:
                prediction = engine.predict(samples)
                row.update(prediction, status="scored" if prediction["valid"] else "abstain",
                           reason=None if prediction["valid"] else "nonfinite_model_output")
        output.append(row)
    return output


def summarize_modalities(tracks, pulse, speech, labels):
    """Finite numeric summaries with exposure gates; raw evidence stays native."""
    from .intervals import duration, intersect
    colors = ("red", "yellow", "green", "cyan", "blue", "magenta")
    output = []
    speech_map = {r["start"]: r for r in speech}
    def slug(name):
        return name.replace(" ", "_").replace("-", "_")
    for candidate in pulse:
        start, end = candidate["start"], candidate["end"]
        row = {"start": start, "end": end, "features": {}, "valid_fraction": {}, "missing_reasons": {},
               "rppg": candidate, "speech_expression": speech_map.get(start),
               "contexts": {"rppg": {"start": candidate["context_start"], "end": candidate["context_end"]}}}
        def add(name, value, fraction, reason):
            row["features"][name], row["valid_fraction"][name] = value, fraction
            if value is None:
                row["missing_reasons"][name] = reason
        for component, prefix in (("objects", "object"), ("color_blobs", "color"), ("markers", "fiducial")):
            available = [(r, max(0, min(end, r["end"]) - max(start, r["t"])))
                         for r in tracks if r["end"] > start and r["t"] < end and r.get(component) is not None]
            exposure = duration([[max(start, r["t"]), min(end, r["end"])] for r, _ in available])
            fraction, valid = exposure / (end - start), exposure >= .8 * (end - start) - 1e-6
            reason = f"less_than_80pct_valid_{component}_exposure"
            def mean_value(function):
                return sum(function(r[component]) * weight for r, weight in available) / exposure if valid and exposure else None
            add(f"{prefix}_mean_detection_count", mean_value(len), fraction, reason)
            if component == "objects":
                for label in labels:
                    detections = [d for r, _ in available for d in r[component] if d["label"] == label]
                    stem = f"object_{slug(label)}"
                    add(stem + "_max_score", max((d["score"] for d in detections), default=0.0) if valid else None, fraction, reason)
                    add(stem + "_detection_fraction", mean_value(lambda ds: int(any(d["label"] == label for d in ds))), fraction, reason)
                    add(stem + "_mean_count", mean_value(lambda ds: sum(d["label"] == label for d in ds)), fraction, reason)
            elif component == "color_blobs":
                for color in colors:
                    add(f"color_{color}_mean_area_fraction", mean_value(lambda ds: sum(d["area_fraction"] for d in ds if d["color"] == color)), fraction, reason)
                    add(f"color_{color}_detection_fraction", mean_value(lambda ds: int(any(d["color"] == color for d in ds))), fraction, reason)
            else:
                add("fiducial_detection_fraction", mean_value(lambda ds: int(bool(ds))), fraction, reason)
        rgb_fraction = candidate.get("valid_rgb_fraction", 0)
        candidate_valid = candidate["status"] == "candidate"
        for name, key in (("rppg_pulse_candidate_bpm", "pulse_bpm_candidate"), ("rppg_pos_peak_bpm", "pos_bpm"), ("rppg_chrom_peak_bpm", "chrom_bpm")):
            add(name, candidate.get(key) if candidate_valid else None, rgb_fraction, candidate.get("reason", "no_candidate"))
        for name, key in (("rppg_lighting_cv", "lighting_cv"), ("rppg_motion_p95", "motion_p95_face_widths_per_frame")):
            add(name, candidate.get(key), rgb_fraction, candidate.get("reason", "unassessed"))
        sound = speech_map.get(start)
        for label in SER_LABELS:
            valid = sound and sound.get("status") == "scored"
            fraction = sound.get("valid_audio_seconds", 0) / (end - start) if sound else 0
            for field, suffix in (("scores", "score"), ("logits", "logit")):
                add(f"speech_expression_{label.lower()}_{suffix}", sound[field].get(label) if valid else None,
                    fraction, sound.get("reason", "model_unavailable") if sound else "model_unavailable")
        output.append(row)
    return output


def extract_ez(media_path: Path, out_dir: Path, model_dir: Path, *, max_seconds=None,
               sample_hz=5.0, visual_result=None, audio_result=None) -> dict:
    """Extract independent additional streams; abstention is a valid outcome."""
    import numpy as np
    from .common import read_jsonl, write_jsonl, write_json, versions
    from .media import iter_video
    from .intervals import windows
    from .openface import SourceGridSampler
    media_path, out_dir, model_dir = Path(media_path), Path(out_dir), Path(model_dir)
    if not math.isfinite(sample_hz) or not 0 < sample_hz <= 60:
        raise ValueError("sample_hz must be finite and in (0,60]")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings = ["POS/CHROM pulse candidates are unvalidated research estimates, not measured heart rate, health status or stress.",
                "Expression category scores are learned outputs, not verified psychological states; audio is not speaker-separated.",
                "Objects are COCO classes; no detection does not establish absence. Color blobs and fiducials are image geometry, not calibrated distances.",
                "These local methods map EZ-MMLA modalities; POS/CHROM are not TS-CAN and SSDLite is not YOLOv10."]
    statuses, errors, tracks, rgb_rows = {}, {}, [], []
    try:
        objects = ObjectDetector(model_dir)
        statuses["objects"] = "complete"
    except Exception as exc:
        objects = None
        statuses["objects"], errors["objects"] = "unavailable", f"{type(exc).__name__}: {exc}"
    duration_seconds, sampler, skipped_grid_targets = 0.0, SourceGridSampler(sample_hz), 0
    with ExitStack() as stack:
        face = None
        visual_rows = None
        if visual_result and visual_result.get("samples_file"):
            visual_rows = iter(read_jsonl(visual_result["samples_file"]))
            next_face = next(visual_rows, None)
            statuses["rppg_rgb"] = "complete"
        else:
            try:
                import mediapipe as mp
                from .visual import ensure_models
                assets = ensure_models(model_dir / "mediapipe")
                options = mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=assets["face_landmarker.task"]["path"]),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=2)
                face = stack.enter_context(mp.tasks.vision.FaceLandmarker.create_from_options(options))
                statuses["rppg_rgb"] = "complete"
            except Exception as exc:
                statuses["rppg_rgb"], errors["rppg_rgb"] = "unavailable", f"{type(exc).__name__}: {exc}"
        last_ms = -1
        for t, end, image in iter_video(media_path, max_seconds=max_seconds):
            duration_seconds = max(duration_seconds, end)
            decision = sampler.choose(t, end)
            skipped_grid_targets += decision["skipped_targets"]
            if tracks and not decision["gap"]:
                # Extend sampled outputs only across contiguous observed frames.
                tracks[-1]["end"] = end
            face_row = None
            if visual_rows is not None:
                while next_face is not None and next_face["t"] < t - 1e-5:
                    next_face = next(visual_rows, None)
                if next_face is not None and abs(next_face["t"] - t) < 1e-5:
                    face_row = next_face
            elif face is not None:
                from .visual import _landmarks, face_is_clipped
                last_ms = max(last_ms + 1, round(t * 1000))
                result = face.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)), last_ms)
                landmarks = _landmarks(result.face_landmarks)
                face_row = {"face_count": len(landmarks), "face_valid": len(landmarks) == 1 and not face_is_clipped(landmarks[0]), "face_landmarks": landmarks}
            rgb_rows.append({"t": t, "end": end, **skin_patch_sample(image, face_row)})
            if not decision["take"]:
                continue
            if tracks and not decision["gap"]:
                tracks[-1]["end"] = min(tracks[-1]["end"], t)
            row = {"t": t, "end": end, "objects": None, "color_blobs": None, "markers": None,
                   "sampling_target_seconds": decision["target"], "sampling_reason": decision["reason"]}
            if objects is not None:
                row["objects"] = objects.predict(image)
            for name, function in (("color_blobs", color_blobs), ("markers", marker_detections)):
                try:
                    row[name] = function(image)
                    statuses[name] = "complete"
                except Exception as exc:
                    statuses[name], errors[name] = "unavailable", f"{type(exc).__name__}: {exc}"
            tracks.append(row)
    pulse = [dict(start=a, end=b, **estimate_pulse(rgb_rows, max(0, b - 20), b, include_waveform=True))
             for a, b in windows([[0, duration_seconds]], 5)]
    waveforms = [{"start": r["start"], "end": r["end"], "context_start": r["context_start"],
                  "context_end": r["context_end"], "status": r["status"],
                  "samples": r.pop("waveform")} for r in pulse if "waveform" in r]
    try:
        speech = _speech_windows(media_path, model_dir, duration_seconds, audio_result, max_seconds)
        statuses["speech_expression"] = "complete"
    except Exception as exc:
        speech = []
        statuses["speech_expression"], errors["speech_expression"] = "unavailable", f"{type(exc).__name__}: {exc}"
    if objects is not None:
        labels = [name for name in objects.labels if name not in {"N/A", "__background__"}]
    else:
        labels = list(COCO_LABELS)
    combined = summarize_modalities(tracks, pulse, speech, labels)
    paths = {"tracks_file": out_dir / "ez_tracks.jsonl.gz", "windows_file": out_dir / "ez_windows.jsonl.gz",
             "rgb_file": out_dir / "rppg_rgb.jsonl.gz", "events_file": out_dir / "fiducial_events.jsonl.gz",
             "rppg_waveforms_file": out_dir / "rppg_waveforms.jsonl.gz"}
    write_jsonl(paths["tracks_file"], tracks)
    write_jsonl(paths["windows_file"], combined)
    write_jsonl(paths["rgb_file"], rgb_rows)
    write_jsonl(paths["rppg_waveforms_file"], waveforms)
    write_jsonl(paths["events_file"], [{"t": r["t"], "end": r["end"], **m} for r in tracks for m in (r["markers"] or [])])
    metadata = {"schema_version": 1, "source_media": str(media_path.resolve()), "max_seconds": max_seconds,
                "sample_hz": sample_hz, "rppg_sampling": "every decoded frame", "object_threshold": .45,
                "sampling_clock": "clip-origin integer grid with half-native-frame tolerance; future clock not reset after gaps",
                "sampling_rule_version": "source-origin-grid-nearest-1", "skipped_grid_targets": skipped_grid_targets,
                "sampled_exposure": "forward hold to next selected native frame across contiguous decoded intervals only",
                "color_rules": "HSV saturation>=90,value>=50; area>=max(25pixels,0.1% frame)",
                "rppg_rules": {"context_seconds": 20, "minimum_context_seconds": 10, "minimum_fps": 15,
                               "methods": "POS 1.6s overlap projection; CHROM full-context projection variant; spectral comparison",
                               "minimum_valid_rgb_fraction": .95, "max_gap_seconds": .12,
                               "pulse_band_hz": [.7, 3], "minimum_spectral_concentration": .4,
                               "maximum_pos_chrom_disagreement_bpm": 8},
                "speech_expression_labels": list(SER_LABELS), "speech_revision": SER_REVISION,
                "source_map": SOURCE_MAP, "versions": versions(["numpy", "scipy", "torch", "torchvision", "onnxruntime", "opencv-contrib-python"]),
                "statuses": statuses, "errors": errors, "source_end_seconds": duration_seconds,
                "sampled_video_rows": len(tracks), "rgb_rows": len(rgb_rows), "native_windows": len(combined),
                "pulse_candidates": sum(r["status"] == "candidate" for r in pulse),
                "speech_scored_windows": sum(r["status"] == "scored" for r in speech),
                "model_expected_sha256": MODEL_HASHES, "measurement_accuracy_verified": False}
    result = {"status": "complete" if tracks and not errors else "partial" if tracks else "unavailable",
              **{k: str(v.resolve()) for k, v in paths.items()}, "metadata": metadata, "warnings": warnings}
    write_json(out_dir / "ez_metadata.json", result)
    return result
