"""Real official MediaPipe canned hand-gesture inference on source video frames.

The finite supported vocabulary is retained explicitly. None/low confidence,
missing hands, clipping and ambiguous handedness never become a named gesture.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile
import urllib.request

from .common import read_jsonl, versions, write_json, write_jsonl
from .visual import _categories, _landmarks
from .visual_events import HandTracker
from .visual_events import _region_rows, contiguous

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
# Official version-1 artifact downloaded over HTTPS and SHA256 pinned locally;
# a local download receipt is also checked on every reuse.
MODEL_SHA256 = "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482"
SCORE_THRESHOLD = .65
VOCABULARY = ("None", "Closed_Fist", "Open_Palm", "Pointing_Up", "Thumb_Down", "Thumb_Up", "Victory", "ILoveYou")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_gesture_model(model_dir: Path) -> dict:
    root = Path(model_dir)
    if root.name != "mediapipe":
        root = root / "mediapipe"
    root.mkdir(parents=True, exist_ok=True)
    path = root / "gesture_recognizer.task"
    receipt = root / "gesture_recognizer.task.provenance.json"
    downloaded = False
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=root, suffix=".download", delete=False) as target:
            partial = Path(target.name)
            try:
                with urllib.request.urlopen(MODEL_URL, timeout=120) as response:
                    for data in iter(lambda: response.read(1024*1024), b""):
                        target.write(data)
                target.close()
                if partial.stat().st_size < 100_000:
                    raise ValueError("Gesture model asset is unexpectedly small")
                if MODEL_SHA256 is not None and _sha(partial) != MODEL_SHA256:
                    raise ValueError("Gesture model SHA256 mismatch")
                partial.replace(path)
                downloaded = True
            finally:
                partial.unlink(missing_ok=True)
    digest = _sha(path)
    if MODEL_SHA256 is not None and digest != MODEL_SHA256:
        raise ValueError("Cached gesture model differs from pinned official asset")
    record = json.loads(receipt.read_text()) if receipt.exists() else None
    if record is not None and record.get("sha256") != digest:
        raise ValueError("Cached gesture model differs from provenance receipt")
    if record is None:
        record = {"source_url": MODEL_URL, "sha256": digest, "size_bytes": path.stat().st_size,
                  "source": "official_google_download" if downloaded else "preexisting_asset_checksum_verified" if MODEL_SHA256 else "preexisting_origin_unverified"}
        write_json(receipt, record)
    return {**record, "path": str(path.resolve())}


def classify_hand(categories, geometry_valid):
    """Return a named supported model gesture only for valid hand geometry."""
    finite = [category for category in categories if type(category.get("score")) in (int,float)
              and math.isfinite(category["score"]) and 0 <= category["score"] <= 1]
    top = max(finite, key=lambda category: category["score"], default={})
    name, score = top.get("category_name"), top.get("score")
    accepted = bool(geometry_valid and name in VOCABULARY and name != "None" and score >= SCORE_THRESHOLD)
    reason = None if accepted else "invalid_hand_geometry_or_identity" if not geometry_valid else "no_supported_gesture_or_low_confidence"
    return {"gesture": name if accepted else None, "gesture_valid": accepted,
            "top_model_label": name, "top_model_score": score, "quality_reason": reason}


def extract_gestures(media_path: Path, output_dir: Path, model_dir: Path,
                     max_seconds=None) -> dict:
    if max_seconds is not None and (type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be positive and finite")
    media_path, output_dir = Path(media_path), Path(output_dir)
    path = output_dir / "gesture_samples.jsonl.gz"
    result = {"status": "unavailable", "samples_file": None,
              "metadata": {"tool": "MediaPipe Tasks GestureRecognizer", "rule_version": "canned-gestures-1.0",
                           "source_media": str(media_path.resolve()), "max_seconds": max_seconds,
                           "sampling": "every decoded frame", "score_threshold": SCORE_THRESHOLD,
                           "vocabulary": VOCABULARY, "measurement_accuracy_verified": False,
                           "documentation": "https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer/python",
                           "track_association": "unique confident handedness plus plausible source-time palm displacement; restart on gaps",
                           "frames_processed": 0, "valid_hand_samples": 0, "accepted_gesture_samples": 0},
              "warnings": ["Canned gestures cover only the explicitly listed finite vocabulary, not general behavior or writing.",
                           "Missing/low-confidence gestures are unknown, not evidence of absent gesture activity.",
                           "Model confidence is uncalibrated; handedness depends on unverified input mirroring."]}
    try:
        import mediapipe as mp
        import numpy as np
        from .media import iter_video
        model = ensure_gesture_model(model_dir)
        result["metadata"].update(model=model, versions=versions(["mediapipe", "numpy"]))
        options = mp.tasks.vision.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model["path"]),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=.5, min_hand_presence_confidence=.5, min_tracking_confidence=.5)
        output_dir.mkdir(parents=True, exist_ok=True)
        with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
            tracker, previous_ms = HandTracker(), -1
            def rows():
                nonlocal previous_ms
                for t, end, rgb in iter_video(media_path, max_seconds=max_seconds):
                    timestamp_ms = max(previous_ms + 1, int(round(t*1000)))
                    previous_ms = timestamp_ms
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                    detection = recognizer.recognize_for_video(image, timestamp_ms)
                    raw = {"t": t, "end": end, "region_id": 0,
                           "image_width": int(rgb.shape[1]), "image_height": int(rgb.shape[0]),
                           "hand_landmarks": _landmarks(detection.hand_landmarks),
                           "hand_world_landmarks": _landmarks(detection.hand_world_landmarks),
                           "handedness": _categories(detection.handedness),
                           "gesture_scores": _categories(detection.gestures),
                           "inference_timestamp_ms": timestamp_ms,
                           "face_count": 0, "pose_count": 0, "shoulders_valid": False}
                    tracks = tracker.update(raw, {"t": t, "end": end, "region_id": 0})
                    for hand in tracks:
                        index = hand["source_hand_index"]
                        scores = raw["gesture_scores"][index] if index < len(raw["gesture_scores"]) else []
                        hand.update(classify_hand(scores, hand["valid"]))
                        result["metadata"]["valid_hand_samples"] += bool(hand["valid"])
                        result["metadata"]["accepted_gesture_samples"] += hand["gesture_valid"]
                    raw["hands"], raw["hand_count"] = tracks, len(tracks)
                    result["metadata"]["frames_processed"] += 1
                    yield raw
            result["status"] = "failed"
            result["samples_file"] = str(path.resolve())
            write_jsonl(path, rows())
            result["status"] = "complete" if result["metadata"]["frames_processed"] else "unavailable"
    except Exception as exc:
        result["metadata"]["error"] = f"{type(exc).__name__}: {exc}"
        result["warnings"].append("Gesture extraction did not complete; partial trajectories must not be treated as full exposure.")
    write_json(output_dir / "gesture_metadata.json", result)
    return result


def summarize_gestures(gesture_result: dict, output_dir: Path, regions: list,
                       *, window_seconds=5) -> dict:
    """Source-grid confidence summaries and observed gesture episode candidates.

    Reliable geometry exposure and named-gesture exposure remain separate. Rates
    and named-class fractions require >=80% valid classification exposure, so a
    visible hand with uncertain classification cannot become seven zero rates.
    """
    if type(window_seconds) not in (int,float) or not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be positive and finite")
    output_dir = Path(output_dir)
    events, samples = [], []
    available = gesture_result.get("status") in {"complete", "ok"} and gesture_result.get("samples_file")
    if available:
        for raw, timing in _region_rows(read_jsonl(gesture_result["samples_file"]), regions):
            samples.append({**timing, "hands": raw.get("hands", []),
                            "gesture_scores": raw.get("gesture_scores", [])})
    for side in ("left", "right"):
        run, label, track, before, previous = [], None, None, None, None
        def close(after):
            if run and run[-1]["end"] - run[0]["t"] >= .2 - 1e-9:
                events.append({"type": "gesture_" + label + "_candidate", "start": run[0]["t"],
                               "end": run[-1]["end"], "duration_seconds": run[-1]["end"] - run[0]["t"],
                               "region_id": run[0]["region_id"], "handedness": side,
                               "track_id": track, "label": label, "candidate": True,
                               "boundary_censored": before is None or after is None,
                               "left_censored": before is None, "right_censored": after is None,
                               "mean_model_score": sum(r["score"]*(r["end"]-r["t"]) for r in run) / sum(r["end"]-r["t"] for r in run),
                               "rule_version": "canned-gesture-episodes-1.0"})
        for row in samples:
            hand = next((h for h in row["hands"] if h.get("valid") and h.get("handedness") == side), {})
            current_label = hand.get("gesture") if hand.get("gesture_valid") else None
            current_track = hand.get("track_id")
            adjacent = contiguous(previous, row)
            if run and (not adjacent or current_label != label or current_track != track):
                close(row if adjacent and current_label is not None and current_track == track else None)
                run = []
            if current_label:
                if not run:
                    label, track = current_label, current_track
                    before = previous if adjacent and previous.get("known_gesture") and previous.get("track") == track else None
                run.append({**row, "score": hand["top_model_score"]})
            previous = {**row, "known_gesture": current_label, "track": current_track}
        close(None)
    windows = []
    for region_id, (a,b) in enumerate(sorted(regions)):
        start = a
        while start < b - 1e-9:
            end = min(b, (math.floor((start + 1e-9)/window_seconds)+1)*window_seconds)
            features, valid_fraction, missing, feature_exposure = {}, {}, {}, {}
            source_fraction=min(1.,sum(max(0.,min(end,r["end"])-max(start,r["t"])) for r in samples if r["region_id"]==region_id)/(end-start))
            for side in ("left", "right"):
                geometry_exposure = named_exposure = 0.
                scores = {name: [] for name in VOCABULARY}
                seconds = {name: 0. for name in VOCABULARY if name != "None"}
                for row in samples:
                    if row["region_id"] != region_id:
                        continue
                    overlap = max(0.,min(end,row["end"])-max(start,row["t"]))
                    if not overlap:
                        continue
                    hand = next((h for h in row["hands"] if h.get("valid") and h.get("handedness") == side), None)
                    if hand is None:
                        continue
                    geometry_exposure += overlap
                    if hand.get("gesture_valid") and hand.get("gesture") in seconds:
                        named_exposure += overlap
                        seconds[hand["gesture"]] += overlap
                    index = hand.get("source_hand_index", -1)
                    categories = row["gesture_scores"][index] if 0 <= index < len(row["gesture_scores"]) else []
                    for category in categories:
                        name, score = category.get("category_name"), category.get("score")
                        if name in scores and type(score) in (int,float) and math.isfinite(score):
                            scores[name].append((score,overlap))
                features[side + "_valid_hand_exposure_seconds"] = geometry_exposure if source_fraction >= .8 else None
                features[side + "_named_gesture_exposure_seconds"] = named_exposure if source_fraction >= .8 else None
                feature_exposure[side + "_valid_hand_exposure_seconds"] = source_fraction
                feature_exposure[side + "_named_gesture_exposure_seconds"] = source_fraction
                features[side + "_gesture_unknown_fraction_of_valid_hand"] = 1-named_exposure/geometry_exposure if geometry_exposure else None
                feature_exposure[side + "_gesture_unknown_fraction_of_valid_hand"] = min(1.,geometry_exposure/(end-start))
                valid_fraction[side + "_hand"] = min(1.,geometry_exposure/(end-start))
                valid_fraction[side + "_named_gesture"] = min(1.,named_exposure/(end-start))
                accepted = valid_fraction[side + "_named_gesture"] >= .8
                if not accepted:
                    missing[side + "_gesture_classification"] = "insufficient_confident_named_gesture_exposure"
                for name in VOCABULARY:
                    key = side + "_gesture_" + name.lower()
                    weight = sum(w for _,w in scores[name])
                    features[key + "_model_score_mean"] = sum(v*w for v,w in scores[name])/weight if weight/(end-start) >= .8 else None
                    feature_exposure[key + "_model_score_mean"] = min(1.,weight/(end-start))
                    if name == "None":
                        continue
                    features[key + "_fraction_of_named_exposure"] = seconds[name]/named_exposure if accepted and named_exposure else None
                    episodes = [e for e in events if e["handedness"] == side and e["label"] == name and e["region_id"] == region_id and start <= e["start"] < end]
                    onsets=[e for e in episodes if not e["left_censored"]]
                    complete=[e for e in episodes if not e["boundary_censored"]]
                    features[key + "_observed_segment_count"] = len(episodes) if accepted else None
                    features[key + "_onset_count"] = len(onsets) if accepted else None
                    features[key + "_onset_rate_per_valid_minute"] = len(onsets)*60/named_exposure if accepted and named_exposure else None
                    features[key + "_left_censored_segment_count"] = sum(e['left_censored'] for e in episodes) if accepted else None
                    features[key + "_right_censored_segment_count"] = sum(e['right_censored'] for e in episodes) if accepted else None
                    features[key + "_complete_episode_duration_mean_seconds"] = sum(e['duration_seconds'] for e in complete)/len(complete) if accepted and complete else None
                    for suffix in ("fraction_of_named_exposure","observed_segment_count","onset_count","onset_rate_per_valid_minute","left_censored_segment_count","right_censored_segment_count","complete_episode_duration_mean_seconds"):
                        feature_exposure[key + "_" + suffix] = valid_fraction[side + "_named_gesture"]
                        if not accepted:
                            missing[key + "_" + suffix] = "insufficient_confident_named_gesture_exposure"
                    if accepted and not complete:
                        missing[key + "_complete_episode_duration_mean_seconds"] = "no_complete_uncensored_episode"
            for name,value in features.items():
                if value is None:
                    missing.setdefault(name,"insufficient_valid_exposure" if feature_exposure.get(name,0.) < .8 else "no_valid_opportunity")
            windows.append({"start":start,"end":end,"region_id":region_id,"features":features,
                            "valid_fraction":feature_exposure,"basis_valid_fraction":valid_fraction,"missing_reasons":missing,
                            "partial_window":end-start<window_seconds-1e-9,"rule_version":"canned-gesture-episodes-1.0"})
            start=end
    result={"status":"complete" if available and samples else "unavailable",
            "events_file":str((output_dir/'gesture_events.jsonl.gz').resolve()),
            "windows_file":str((output_dir/'gesture_windows.jsonl.gz').resolve()),
            "metadata":{"rule_version":"canned-gesture-episodes-1.0","minimum_episode_seconds":.2,
                        "score_threshold":SCORE_THRESHOLD,"named_valid_fraction_gate":.8,
                        "window_seconds":window_seconds,"window_alignment":"source-time grid plus explicit partial region edges",
                        "event_count":len(events),"window_count":len(windows),
                        "episode_censoring":"Observed segments include censored episodes; onset counts/rates exclude left-censored onsets; complete-duration summaries exclude either censored boundary",
                        "feature_names":sorted({k for row in windows for k in row['features']}),
                        "measurement_accuracy_verified":False},
            "warnings":["Observed gesture episodes are finite-vocabulary model candidates; boundaries may be censored.",
                        "Unknown classifications are separate from valid hand exposure and never become named-class absence."]}
    write_jsonl(result['events_file'],sorted(events,key=lambda e:(e['start'],e['handedness'])))
    write_jsonl(result['windows_file'],windows)
    write_json(output_dir/'gesture_summary_metadata.json',result)
    return result
