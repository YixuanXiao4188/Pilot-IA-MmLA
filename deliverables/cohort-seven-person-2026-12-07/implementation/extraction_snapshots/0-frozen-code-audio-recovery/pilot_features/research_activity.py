"""Source-timed material activity: direct evidence, not gaze/role/state inference.

Assigned reading tasks and prompt alignment are context outside predictors.
FE13–15 require text-registered gaze absent from the inspected recordings.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median

from .common import read_jsonl, write_json, write_jsonl
from .intervals import duration, intersect, normalize_regions, union, windows as grid_windows

FEATURE_FAMILIES = {
    "material_activity_fraction": "FE11",
    "material_speech_overlap_fraction": "FE12",
    "material_speech_suspensions_per_minute": "FE12",
    "material_resumption_after_speech_lag_median_s": "FE12",
}
FEATURE_NAMES = tuple(FEATURE_FAMILIES)
ACTIVITY_TYPES = {"reading", "writing", "typing", "material_manipulation"}
EVIDENCE_TYPES = {"direct_visual", "direct_auditory", "synchronized_task_log"}
MIN_VALID_FRACTION = .8
MIN_ACTIVITY_SECONDS = .5
MIN_GAP_SECONDS = .2
MIN_GAP_SPEECH_SECONDS = .2


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _span(a, b):
    if not _number(a) or not _number(b) or a < 0 or b <= a:
        raise ValueError("Activity times must be finite positive-duration source intervals")
    return [float(a), float(b)]


def _window_rows(receipt, supplied, regions):
    if supplied is None:
        path = receipt.get("expanded", {}).get("windows_file")
        if path and Path(path).is_file():
            supplied = list(read_jsonl(path))
        else:
            supplied = [{"start": a, "end": b} for region in regions for a, b in grid_windows([region], 5.)]
    spans, seen = [], set()
    for row in supplied:
        a, b = _span(row.get("start"), row.get("end"))
        key = (round(a, 9), round(b, 9))
        if key in seen:
            raise ValueError("Duplicate research activity window")
        seen.add(key)
        spans.append([a, b])
    return sorted(spans)


def _reference(receipt):
    """Only an explicitly independent, reviewed, source-bound reference qualifies.

    A complete observed interval may legitimately contain no material activity.
    Participant reports, assigned task, object detections and ASR are not references.
    """
    ref = receipt.get("research_activity_reference")
    if ref is None:
        return [], [], "direct_material_activity_not_observed"
    if (not isinstance(ref, dict) or ref.get("status") != "complete" or
            ref.get("independent_reference") is not True or ref.get("reviewed") is not True):
        return [], [], "independent_direct_activity_reference_not_complete"
    if ref.get("timebase") != "clip_source_seconds":
        raise ValueError("Activity reference must use clip_source_seconds")
    digest = receipt.get("source", {}).get("sha256")
    if not isinstance(digest, str) or not digest or ref.get("source_sha256") != digest:
        raise ValueError("Activity reference is not bound to this source hash")
    valid = normalize_regions(ref.get("valid_intervals", []))
    events = []
    for item in ref.get("events", []):
        if not isinstance(item, dict):
            raise ValueError("Activity reference event must be an object")
        if (item.get("type") not in ACTIVITY_TYPES or item.get("evidence") not in EVIDENCE_TYPES or
                item.get("verified") is not True or not isinstance(item.get("reference_id"), str) or not item["reference_id"]):
            raise ValueError("Activity events require verified direct evidence and a reference ID")
        a, b = _span(item.get("start"), item.get("end"))
        if duration(intersect([[a, b]], valid)) < b - a - 1e-6:
            raise ValueError("Activity event extends outside independently observed exposure")
        events.append({"type": "direct_material_activity", "activity_type": item["type"], "start": a, "end": b,
                       "evidence": item["evidence"], "reference_id": item["reference_id"],
                       "independent_reference": True, "verified": True})
    return events, valid, None


def _image_exposure(receipt):
    visual = receipt.get("visual", {})
    path = visual.get("samples_file")
    if visual.get("status") not in {"complete", "ok"} or not path or not Path(path).is_file():
        return [], "decoded_image_channel_unavailable"
    spans = []
    for row in read_jsonl(path):
        a, b = row.get("t"), row.get("end")
        if _number(a) and _number(b) and a >= 0 and b > a:
            spans.append([a, b])
    # Raw landmarks are never retained; frame existence is distinct from a valid
    # face, gaze estimate, action label or adequate view of material activity.
    return union(spans), None


def _tag_admission(event, regions):
    a, b = event["start"], event["end"]
    seconds = duration(intersect([[a, b]], regions))
    return {**event, "selected_response_overlap_seconds": seconds,
            "response_admission": "inside" if seconds >= b - a - 1e-6 else "outside" if seconds <= 1e-9 else "partial"}


def derive_research_activity(receipt: dict | Path, output_dir: Path, *, windows: list[dict] | None = None,
                             regions: list[list[float]] | None = None) -> dict:
    """Return a root-callable windows/events component without model inference.

    Explicit ``windows`` retain the caller's full-source clock and grid. ``regions``
    only tags selected-response overlap, never discards source events. Without an
    explicit grid, use the receipt's existing expanded windows.
    """
    receipt_path = None
    if isinstance(receipt, (str, Path)):
        receipt_path = str(Path(receipt).resolve())
        receipt = json.loads(Path(receipt).read_text())
    if not isinstance(receipt, dict):
        raise TypeError("receipt must be a dict or extraction JSON path")
    regions = normalize_regions(receipt.get("regions", []) if regions is None else regions)
    spans = _window_rows(receipt, windows, regions)
    direct_events, observed, reference_error = _reference(receipt)
    activity = union([[x["start"], x["end"]] for x in direct_events])
    audio = receipt.get("audio", {})
    vad_ok = audio.get("status") in {"complete", "ok"} and audio.get("vad_status") in {"complete", "ok"}
    audio_valid = normalize_regions(audio.get("valid_intervals", [])) if vad_ok else []
    speech = intersect(audio.get("speech_intervals", []), audio_valid) if vad_ok else []
    images, image_error = _image_exposure(receipt)
    context = receipt.get("response_context") or receipt.get("export_reference") or {}
    role, question_id = context.get("role", "unknown"), context.get("question_id")
    admission = receipt.get("admission") or {}
    excluded = admission.get("excluded_intervals", []) if admission.get("status") == "complete" else []
    match = admission.get("prompt_match") or {}
    matched = []
    if (admission.get("status") == "complete" and _number(match.get("start")) and _number(match.get("end"))
            and match["end"] > match["start"]):
        matched = [[match["start"], match["end"]]]
    joint = intersect(observed, audio_valid)
    # Candidate bounded gaps are computed on whole source evidence before windows.
    # Only same-type runs within the same observed span can form a gap; no bridge
    # across missing exposure, and no claim that speech caused the interruption.
    gap_events = []
    if reference_error is None and vad_ok:
        for kind in sorted(ACTIVITY_TYPES):
            runs = union([[e["start"], e["end"]] for e in direct_events if e["activity_type"] == kind])
            for (_, stop), (resume, _) in zip(runs, runs[1:]):
                gap = resume - stop
                if gap < MIN_GAP_SECONDS - 1e-9:
                    continue
                if not any(a <= stop and resume <= b for a, b in observed):
                    continue
                if duration(intersect([[stop, resume]], audio_valid)) < gap - 1e-6:
                    continue
                talking = intersect([[stop, resume]], speech)
                if duration(talking) < MIN_GAP_SPEECH_SECONDS - 1e-9:
                    continue
                gap_events.append({"type": "material_activity_gap_with_speech_candidate", "activity_type": kind,
                    "start": stop, "end": resume, "speech_seconds_during_gap": duration(talking),
                    "resumption_after_speech_lag_seconds": resume - talking[-1][1],
                    "candidate": True, "interpretation": "bounded observed gap with speech; cause/function not established"})
    rows = []
    for a, b in spans:
        win, length = [[a, b]], b - a
        valid = duration(intersect(win, observed)) / length
        joint_seconds = duration(intersect(win, joint))
        material = duration(intersect(win, activity))
        joint_material = duration(intersect(intersect(win, activity), audio_valid))
        material_speech = duration(intersect(intersect(win, activity), speech))
        values = dict.fromkeys(FEATURE_NAMES)
        qualification = dict.fromkeys(FEATURE_NAMES, False)
        reasons, fractions = {}, {}
        for name in FEATURE_NAMES:
            fractions[name] = valid if name == "material_activity_fraction" else joint_seconds / length
            reason = reference_error
            if reason is None and valid < MIN_VALID_FRACTION - 1e-9:
                reason = "insufficient_independently_observed_material_exposure"
            if reason is None and name != "material_activity_fraction" and not vad_ok:
                reason = "VAD_unavailable_or_incomplete"
            if reason is None and name != "material_activity_fraction" and joint_seconds / length < MIN_VALID_FRACTION - 1e-9:
                reason = "insufficient_joint_audio_material_observation_exposure"
            if reason is None and name != "material_activity_fraction" and joint_material < MIN_ACTIVITY_SECONDS - 1e-9:
                reason = "no_material_activity_opportunity"
            if reason is None:
                if name == "material_activity_fraction":
                    values[name] = material / (valid * length)
                elif name == "material_speech_overlap_fraction":
                    values[name] = material_speech / joint_material
                elif name == "material_speech_suspensions_per_minute":
                    values[name] = sum(a <= e["start"] < b for e in gap_events) * 60 / joint_seconds
                else:
                    lags = [e["resumption_after_speech_lag_seconds"] for e in gap_events if a <= e["end"] < b]
                    if lags:
                        values[name] = median(lags)
                    else:
                        reason = "no_observed_bounded_material_resumption_with_speech"
            qualification[name] = reason is None
            if qualification[name] and not _number(values[name]):
                raise ValueError("Qualified activity measurement did not yield a finite numeric value")
            if reason:
                reasons[name] = reason
        audio_seconds = duration(intersect(win, audio_valid))
        image_seconds = duration(intersect(win, images))
        av_joint = intersect(intersect(win, audio_valid), images)
        av_seconds = duration(av_joint)
        source_context = {
            "assigned_task_role": role, "question_id": question_id, "assigned_reading_task": role == "reading",
            "assigned_task_is_observed_activity": False,
            "selected_response_overlap_fraction": duration(intersect(win, regions)) / length,
            "known_prompt_exclusion_fraction": duration(intersect(win, excluded)) / length,
            "recognized_prompt_match_overlap_fraction": duration(intersect(win, matched)) / length if matched else None,
            "prompt_alignment_independently_reviewed": admission.get("independent_review") is True,
            "source_valid_audio_fraction": audio_seconds / length if vad_ok else None,
            "source_decoded_image_fraction": image_seconds / length if image_error is None else None,
            "source_speech_fraction": duration(intersect(win, speech)) / audio_seconds if vad_ok and audio_seconds / length >= MIN_VALID_FRACTION - 1e-9 else None,
            "speech_and_decoded_image_overlap_fraction": duration(intersect(av_joint, speech)) / av_seconds if vad_ok and image_error is None and av_seconds / length >= MIN_VALID_FRACTION - 1e-9 else None,
            "context_is_not_a_reading_or_planning_reference": True,
        }
        rows.append({"start": a, "end": b, "features": values, "valid_fraction": fractions,
                     "missing_reasons": reasons, "qualification": qualification, "qualification_reasons": reasons.copy(),
                     "context": source_context})
    definitions = {
        "material_activity_fraction": {"definition": "Union of directly evidenced material activity seconds / independently observed material seconds", "unit": "fraction", "qualifying_rule": "independent reviewed source-bound direct reference; >=80% observed exposure"},
        "material_speech_overlap_fraction": {"definition": "VAD speech overlapping direct material activity / direct material activity seconds with valid audio", "unit": "fraction", "qualifying_rule": ">=80% jointly observed source audio/material exposure and >=0.5s material activity"},
        "material_speech_suspensions_per_minute": {"definition": "Same-type bounded material gaps >=0.2s containing >=0.2s VAD speech, assigned to gap onset / joint observed minutes; descriptive candidate, not causal suspension label", "unit": "candidates/min", "qualifying_rule": ">=80% joint observation and >=0.5s material activity; no missing-exposure bridge"},
        "material_resumption_after_speech_lag_median_s": {"definition": "Median material resumption minus last VAD speech end within its bounded gap; assigned to resumption window", "unit": "seconds", "qualifying_rule": "joint gate plus at least one observed same-type bounded gap/resumption with speech"},
    }
    metadata = {"schema_version": 1, "rule_version": "research-activity-v1", "feature_names": list(FEATURE_NAMES),
        "feature_families": FEATURE_FAMILIES, "feature_definitions": definitions,
        "family_blocked_reasons": {"FE11": reference_error, "FE12": reference_error or (None if vad_ok else "VAD_unavailable_or_incomplete"),
            "FE13": "text_registered_gaze_calibration_AOIs_and_display_clock_not_established",
            "FE14": "validated_text_registered_fixation_saccade_and_line_sequence_not_established",
            "FE15": "mapped_lexical_observations_and_eligible_many_word_profiles_not_established"},
        "family_scope": {"FE11": "direct evidence only", "FE12": "direct material/VAD temporal descriptors; no causal or mental label", "FE13": "feasibility only; no fabricated feature columns", "FE14": "feasibility only; no fabricated feature columns", "FE15": "feasibility only; no fabricated feature columns"},
        "reference_present": reference_error is None, "independent_activity_observation_seconds": duration(observed),
        "context_fields_are_predictors": False, "participant_reports_used": False,
        "assignment_or_role_used_as_activity_ground_truth": False,
        "source_clock": "canonical clip source seconds; caller window grid retained",
        "qualification_policy": "coverage is assessed among qualifying windows per field; zero qualifying windows is NA, never100%",
        "valid_zero_policy": "fully observed material absence may yield0 activity fraction; unknown observation never yields0",
        "context_definitions": {"source_decoded_image_fraction": "elapsed decoded-frame coverage, not face/material visibility or action validity",
            "source_speech_fraction": "VAD speech / valid source audio with >=80% audio exposure",
            "speech_and_decoded_image_overlap_fraction": "VAD speech / joint decoded-image and valid-audio exposure with >=80% joint exposure",
            "recognized_prompt_match_overlap_fraction": "known-prompt ASR alignment context, not silent reading or speaker identity"},
        "input_receipt": receipt_path, "measurement_accuracy_verified": False, "modeling_ready": False}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    windows_file, events_file = output_dir / "research_activity_windows.jsonl.gz", output_dir / "research_activity_events.jsonl.gz"
    write_jsonl(windows_file, rows)
    write_jsonl(events_file, [_tag_admission(e, regions) for e in sorted(direct_events + gap_events, key=lambda x: (x["start"], x["end"], x["type"]))])
    write_json(output_dir / "research_activity_metadata.json", metadata)
    return {"status": "complete", "windows_file": str(windows_file.resolve()), "events_file": str(events_file.resolve()),
            "metadata": metadata, "window_count": len(rows), "measurement_accuracy_verified": False,
            "warnings": ["Assigned tasks and VAD/image overlap are context, not observed material activity or private cognition.",
                         "Direct material and text-registered reading features require independent observation/capture; unknown is not absence."]}
