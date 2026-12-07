"""Pinned OpenFace 3.0 gaze/AU inference, with source-time and quality masks.

This adapter calls the models in the maintainers' ``openface-test`` package.
It does not redistribute the OpenFace source or weights. OpenFace's research
license and third-party model terms remain applicable. The preprocessing and
RetinaFace decoding follow the official package; full checkpoints are loaded
strictly, without the upstream constructor's cwd-relative pretraining load.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import urllib.request

AU_NAMES = ("AU1", "AU2", "AU4", "AU6", "AU9", "AU12", "AU25", "AU26")
EXPRESSION_NAMES = ("neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt")
HF_REPO = "nutPace/openface_weights"
HF_REVISION = "3844412b54706ed0a930b99589508ed3c101f39e"
SOURCE_REVISION = "662a555a8566ae3aec8139cb8c72acf6d06e0eb3"
WEIGHTS = {
    "Alignment_RetinaFace.pth": "2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220",
    "MTL_backbone.pth": "72f45843c7a3ed9500835c507467f32e864a23971160f733aeb23797a05a5bcd",
}
DETECTION_THRESHOLD = 0.6


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def ensure_openface_models(model_dir: str | Path, *, download=True) -> dict:
    """Fetch only the two versioned official checkpoints; verify known hashes.

    ``model_dir`` is the shared model-cache directory. Passing its ``openface``
    child directly is also accepted. No participant data is sent to the hub.
    """
    root = Path(model_dir)
    if root.name != "openface":
        root = root / "openface"
    root.mkdir(parents=True, exist_ok=True)
    paths, artifacts = {}, []
    for name, expected in WEIGHTS.items():
        path = root / name
        url = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{name}"
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing OpenFace checkpoint {path}. Run the setup-models command with network access.")
            partial = path.with_suffix(path.suffix + ".partial")
            try:
                with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as target:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        target.write(chunk)
                if _digest(partial) != expected:
                    raise ValueError(f"OpenFace checkpoint SHA-256 mismatch: {name}")
                partial.replace(path)
            finally:
                if partial.exists():
                    partial.unlink()
        actual = _digest(path)
        if actual != expected:
            raise ValueError(f"OpenFace checkpoint SHA-256 mismatch: {path}; original file retained")
        paths[name] = str(path.resolve())
        artifacts.append({"name": name, "path": str(path.resolve()), "sha256": actual,
                          "source_url": url, "size_bytes": path.stat().st_size})
    return {"paths": paths, "artifacts": artifacts, "hub_revision": HF_REVISION,
            "source_revision_inspected": SOURCE_REVISION}


def expression_fields(logits=None) -> dict:
    """Retain the actual AffectNet-head outputs, without assigning a state."""
    values = [] if logits is None else list(logits)
    missing = {"expression_prediction_valid": False,
               "expression_logits": {name: None for name in EXPRESSION_NAMES},
               "expression_scores": {name: None for name in EXPRESSION_NAMES},
               "expression_top_category": None}
    if len(values) != len(EXPRESSION_NAMES) or not all(math.isfinite(float(v)) for v in values):
        return missing
    values = [float(v) for v in values]
    exponentials = [math.exp(v - max(values)) for v in values]
    probabilities = [v / sum(exponentials) for v in exponentials]
    return {"expression_prediction_valid": True,
            "expression_logits": dict(zip(EXPRESSION_NAMES, values)),
            "expression_scores": dict(zip(EXPRESSION_NAMES, probabilities)),
            "expression_top_category": EXPRESSION_NAMES[max(range(len(values)), key=values.__getitem__)]}


def prediction_fields(gaze, au_scores, expression_logits=None) -> dict:
    """Convert native yaw/pitch radians and preserve AU cosine scores.

    A finite output is not proof of calibrated gaze. Reject impossible angular
    ranges and nonfinite/incorrectly shaped outputs instead of serializing NaN.
    """
    gaze = list(gaze)
    aus = list(au_scores)
    valid = (len(gaze) == 2 and len(aus) == len(AU_NAMES)
             and all(math.isfinite(float(v)) for v in gaze + aus)
             and abs(float(gaze[0])) <= math.pi
             and abs(float(gaze[1])) <= math.pi / 2
             and all(-1.00001 <= float(v) <= 1.00001 for v in aus))
    if not valid:
        return {"prediction_valid": False, "gaze_yaw_deg": None, "gaze_pitch_deg": None,
                "gaze_yaw_rad": None, "gaze_pitch_rad": None, "au_scores": {k: None for k in AU_NAMES},
                **expression_fields(expression_logits)}
    return {"prediction_valid": True, "gaze_yaw_deg": math.degrees(float(gaze[0])),
            "gaze_pitch_deg": math.degrees(float(gaze[1])),
            "gaze_yaw_rad": float(gaze[0]), "gaze_pitch_rad": float(gaze[1]),
            "au_scores": {name: float(value) for name, value in zip(AU_NAMES, aus)},
            **expression_fields(expression_logits)}


def detection_quality(detections, width: int, height: int, *, threshold=DETECTION_THRESHOLD) -> dict:
    """Assess un-clamped source-image boxes before choosing a single face."""
    good = []
    for det in detections:
        if len(det) < 5 or not all(math.isfinite(float(v)) for v in det[:5]):
            continue
        if float(det[4]) >= threshold:
            good.append([float(v) for v in det[:5]])
    good.sort(key=lambda row: row[4], reverse=True)
    count = len(good)
    bbox = good[0][:4] if count else None
    clipped = bool(bbox and (bbox[0] <= 1 or bbox[1] <= 1
                            or bbox[2] >= width - 1 or bbox[3] >= height - 1))
    small = bool(bbox and (bbox[2] - bbox[0] < 16 or bbox[3] - bbox[1] < 16))
    valid = count == 1 and not clipped and not small
    reason = ("no_face" if not count else "multiple_faces" if count > 1 else
              "clipped_face" if clipped else "face_too_small" if small else None)
    return {"face_count": count, "face_clipped": clipped, "face_valid": valid,
            "quality_reason": reason, "face_bbox_xyxy": bbox,
            "face_confidence": good[0][4] if count else None, "detections_xyxy_score": good}


class _Runner:
    def __init__(self, paths):
        try:
            import torch
            from torchvision import transforms
            from openface.model.MTL import MTL
            from openface.Pytorch_Retinaface.models.retinaface import RetinaFace
            from openface.Pytorch_Retinaface.data import cfg_mnet
            from openface.Pytorch_Retinaface.layers.functions.prior_box import PriorBox
            from openface.Pytorch_Retinaface.utils.box_utils import decode
            from openface.Pytorch_Retinaface.utils.nms.py_cpu_nms import py_cpu_nms
        except ImportError as exc:
            raise RuntimeError("OpenFace dependencies are missing. Use the project ML environment and install openface-test, torch, torchvision and timm.") from exc
        self.torch, self.PriorBox, self.decode, self.nms = torch, PriorBox, decode, py_cpu_nms
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.cfg = dict(cfg_mnet, pretrain=False)
        self.detector = RetinaFace(cfg=self.cfg, phase="test")
        state = torch.load(paths["Alignment_RetinaFace.pth"], map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.detector.load_state_dict(state, strict=True)
        self.detector.eval()
        self.multitask = MTL()
        state = torch.load(paths["MTL_backbone.pth"], map_location="cpu", weights_only=True)
        self.multitask.load_state_dict(state, strict=True)
        self.multitask.eval()
        self.transform = transforms.Compose([
            transforms.ToTensor(), transforms.Resize((224, 224)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def detect(self, rgb):
        import cv2
        import numpy as np
        torch = self.torch
        height, width = rgb.shape[:2]
        # Resize only detection; crop for multitask inference from source pixels.
        scale_factor = min(1.0, 960.0 / max(width, height))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        image = cv2.resize(bgr, None, fx=scale_factor, fy=scale_factor) if scale_factor < 1 else bgr
        h, w = image.shape[:2]
        tensor = torch.from_numpy((image.astype(np.float32) - (104, 117, 123)).astype(np.float32).transpose(2, 0, 1).copy()).unsqueeze(0)
        with torch.inference_mode():
            loc, conf, _ = self.detector(tensor)
            priors = self.PriorBox(self.cfg, image_size=(h, w)).forward()
            boxes = self.decode(loc.squeeze(0), priors, self.cfg["variance"])
            boxes = boxes * torch.tensor([w, h, w, h])
            # Use actual horizontal/vertical resizing factors (rounding matters).
            boxes = boxes / torch.tensor([w / width, h / height, w / width, h / height])
            scores = conf.squeeze(0)[:, 1]
            mask = scores >= DETECTION_THRESHOLD
            boxes, scores = boxes[mask].cpu().numpy(), scores[mask].cpu().numpy()
        if len(scores) == 0:
            return [], scale_factor
        dets = np.hstack((boxes, scores[:, None])).astype(np.float32)
        dets = dets[self.nms(dets, 0.4)]
        return dets.tolist(), scale_factor

    def infer(self, rgb):
        height, width = rgb.shape[:2]
        detections, scale_factor = self.detect(rgb)
        result = detection_quality(detections, width, height)
        result["detector_resize_factor"] = scale_factor
        missing = prediction_fields([], [])
        if not result["face_valid"]:
            result.update(missing)
            return result
        x1, y1, x2, y2 = result["face_bbox_xyxy"]
        # int truncation matches the official crop for an unclipped positive box.
        crop = rgb[int(y1):int(y2), int(x1):int(x2)].copy()
        with self.torch.inference_mode():
            expression, gaze, aus = self.multitask(self.transform(crop).unsqueeze(0))
        result.update(prediction_fields(gaze[0].cpu().tolist(), aus[0].cpu().tolist(), expression[0].cpu().tolist()))
        if not result["prediction_valid"]:
            result["face_valid"] = False
            result["quality_reason"] = "invalid_model_prediction"
        return result


class SourceGridSampler:
    """One inference per observed frame, on a clock anchored at clip time zero.

    Select the first native frame whose interval midpoint reaches the next grid
    target. Thus the native timestamp is within a half-frame of that target on
    contiguous footage. A gap forces a new observation, skips clock targets that
    cannot be observed, and leaves all future targets on the original grid.
    Integer indices prevent accumulated floating-point phase drift.
    """
    epsilon = 1e-8

    def __init__(self, sample_hz):
        if not math.isfinite(sample_hz) or sample_hz <= 0:
            raise ValueError("sample_hz must be finite and positive")
        self.period, self.index, self.previous_end = 1.0 / sample_hz, 0, None

    def choose(self, t, end):
        if not math.isfinite(t) or not math.isfinite(end) or t < 0 or end <= t:
            raise ValueError("Invalid source video interval")
        if self.previous_end is not None and t < self.previous_end - self.epsilon:
            raise ValueError("Overlapping or unsorted source video intervals")
        gap = self.previous_end is None or t > self.previous_end + self.epsilon
        first = self.previous_end is None
        self.previous_end = end
        midpoint = t + (end - t) / 2
        skipped = 0
        if gap:
            # Targets farther than a half-native interval before this frame
            # have no eligible observation; do not drag them into this segment.
            first_possible = max(0, math.ceil((t - (end - t) / 2 - self.epsilon) / self.period))
            skipped = max(0, first_possible - self.index)
            self.index = max(self.index, first_possible)
        target = self.index * self.period
        due = midpoint + self.epsilon >= target
        selected_target = target if due else None
        take = gap or due
        if due:
            following = math.floor((midpoint + self.epsilon) / self.period) + 1
            skipped += max(0, following - self.index - 1)
            self.index = max(self.index + 1, following)
        return {"take": take, "gap": gap, "target": selected_target,
                "skipped_targets": skipped,
                "reason": "first_source_frame" if first else "first_frame_after_gap" if gap else "source_grid"}


def _sample_rows(frames, infer, sample_hz, counts):
    """Source-grid estimates held only over contiguous observed frame intervals.

    Each hold ends at the next selected native frame, rather than an assumed
    nominal period. This preserves VFR exposure without inventing gap coverage.
    """
    sampler, pending = SourceGridSampler(sample_hz), None
    for t, end, rgb in frames:
        decision = sampler.choose(t, end)
        counts["skipped_grid_targets"] = counts.get("skipped_grid_targets", 0) + decision["skipped_targets"]
        if pending is not None and decision["gap"]:
            yield pending
            pending = None
        if decision["take"]:
            if pending is not None:
                pending["end"] = min(pending["end"], t)
                yield pending
            values = infer(rgb)
            pending = {"t": float(t), "end": float(end), **values,
                       "sampling_target_seconds": decision["target"], "sampling_reason": decision["reason"]}
            counts["sample_count"] += 1
            counts["valid_sample_count"] += int(values.get("face_valid", False))
            reason = values.get("quality_reason")
            if reason:
                counts["quality_reasons"][reason] = counts["quality_reasons"].get(reason, 0) + 1
        elif pending is not None:
            pending["end"] = float(end)
    if pending is not None:
        yield pending


def extract_openface(media_path: str | Path, output_dir: str | Path, model_dir: str | Path,
                     *, sample_hz=5.0, max_seconds=None) -> dict:
    """Run local CPU RetinaFace + OpenFace multitask inference on real frames."""
    from .common import versions, write_json, write_jsonl
    from .media import iter_video
    if not math.isfinite(sample_hz) or sample_hz <= 0:
        raise ValueError("sample_hz must be finite and positive")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    models = ensure_openface_models(model_dir, download=False)
    runner = _Runner(models["paths"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "openface.samples.jsonl.gz"
    counts = {"sample_count": 0, "valid_sample_count": 0, "quality_reasons": {}}
    rows = _sample_rows(iter_video(media_path, max_seconds=max_seconds), runner.infer, sample_hz, counts)
    write_jsonl(path, rows)
    metadata = {
        "tool": "OpenFace 3.0", "distribution": "openface-test",
        "source_media": str(Path(media_path).resolve()), "max_seconds": max_seconds,
        "scope": "limited prefix" if max_seconds is not None else "entire decoded video",
        "versions": versions(["openface-test", "torch", "torchvision", "timm", "numpy"]),
        "models": models, "device": "cpu", "sample_hz": sample_hz,
        "detection_threshold": DETECTION_THRESHOLD, "nms_iou_threshold": 0.4,
        "sampling_rule_version": "source-origin-grid-nearest-1",
        "gaze_units": "degrees converted from native yaw/pitch radians; raw radians retained",
        "au_names": list(AU_NAMES), "au_units": "raw model cosine scores; not calibrated intensities or probabilities",
        "expression_names": list(EXPRESSION_NAMES),
        "expression_units": "AffectNet-trained head logits and softmax category scores; no verified emotional state or confidence in mental state",
        "coordinate_convention": "Official OpenFace camera-relative yaw/pitch; input is display-oriented RGB. Encoded rotations/reflections are applied; physical camera mirroring and anatomical signs remain unvalidated.",
        "sampling_clock": "clip-origin integer grid; nearest native frame using half-frame midpoint tolerance; skip unobservable targets after gaps",
        "exposure_convention": "Forward hold to next sampled native frame over contiguous decoded intervals only; never across gaps",
        "timestamp_basis": "source decoded PTS minus container origin; seconds",
        "source_code": "https://github.com/CMU-MultiComp-Lab/OpenFace-3.0",
        "model_hub": f"https://huggingface.co/{HF_REPO}/tree/{HF_REVISION}",
        **counts,
    }
    result = {"status": "ok" if counts["sample_count"] else "no_video_samples",
              "samples_file": str(path.resolve()), "metadata": metadata,
              "warnings": ["Finite model output does not establish calibrated gaze accuracy or screen/application gaze.",
                           "Clipped faces, multiple faces, and invalid predictions are excluded from primary gaze/AU evidence.",
                           "Expression category scores describe this model's learned output, not a verified emotion or psychological state."]}
    write_json(output / "openface.metadata.json", result)
    return result


def derive_openface(result, out_dir, regions, window_seconds=5):
    """Summarize actual AU/expression/gaze outputs on the declared source grid."""
    from .common import read_jsonl, write_jsonl, write_json
    from .intervals import windows, duration
    samples = list(read_jsonl(result["samples_file"])) if result.get("samples_file") else []
    output = []
    specifications = [(f"{name.lower()}_cosine_mean", "au_scores", name, "mean") for name in AU_NAMES]
    specifications += [(f"{name.lower()}_cosine_max", "au_scores", name, "max") for name in AU_NAMES]
    for label in EXPRESSION_NAMES:
        specifications += [(f"expression_{label}_score_mean", "expression_scores", label, "mean"),
                           (f"expression_{label}_logit_mean", "expression_logits", label, "mean")]
    specifications += [("gaze_yaw_mean_deg", None, "gaze_yaw_deg", "mean"),
                       ("gaze_pitch_mean_deg", None, "gaze_pitch_deg", "mean")]
    for start, end in windows(regions, window_seconds):
        row = {"start": start, "end": end, "features": {}, "valid_fraction": {}, "missing_reasons": {}}
        present = [s for s in samples if s["end"] > start and s["t"] < end]
        for name, group, key, operation in specifications:
            observed = []
            for sample in present:
                value = sample.get(group, {}).get(key) if group else sample.get(key)
                valid = sample.get("face_valid") and (sample.get("expression_prediction_valid") if group in {"expression_scores", "expression_logits"} else sample.get("prediction_valid"))
                if valid and isinstance(value, (int, float)) and math.isfinite(value):
                    weight = min(end, sample["end"]) - max(start, sample["t"])
                    observed.append((value, weight))
            exposure = sum(weight for _, weight in observed)
            fraction = exposure / (end - start)
            value = None
            if fraction >= .8 - 1e-6 and observed:
                value = (sum(value * weight for value, weight in observed) / exposure if operation == "mean" else max(value for value, _ in observed))
            row["features"][name], row["valid_fraction"][name] = value, fraction
            if value is None:
                row["missing_reasons"][name] = "less_than_80pct_eligible_model_output_exposure"
        exposure = duration([[max(start, s["t"]), min(end, s["end"])] for s in present])
        for name, flag in (("single_face_detection_fraction", lambda s: s.get("face_count") == 1),
                           ("clipped_face_detection_fraction", lambda s: bool(s.get("face_clipped"))),
                           ("multiple_face_detection_fraction", lambda s: s.get("face_count", 0) > 1)):
            row["features"][name] = (sum((min(end, s["end"]) - max(start, s["t"])) * flag(s) for s in present) / exposure if exposure >= .8 * (end - start) else None)
            row["valid_fraction"][name] = exposure / (end - start)
            if row["features"][name] is None:
                row["missing_reasons"][name] = "insufficient_sampled_video_exposure"
        output.append(row)
    out_dir = Path(out_dir)
    path = out_dir / "openface_windows.jsonl.gz"
    write_jsonl(path, output)
    derived = {**result, "windows_file": str(path.resolve()), "window_count": len(output),
               "summary_metadata": {"window_seconds": window_seconds, "coverage_threshold": .8,
                                    "aggregation": "source-exposure weighted mean or observed maximum",
                                    "interpretation": "AU cosine and expression model category outputs, not verified psychological states"}}
    write_json(out_dir / "openface_with_windows.json", derived)
    return derived
