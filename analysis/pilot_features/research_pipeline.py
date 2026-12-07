"""Literature-feature extraction from source-bound tracks, with ML-ready exports.

Completion is a finite measurement, never diagnostic accuracy. No reference
labels, assigned condition or question/task identifiers become predictors.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .common import code_fingerprint, read_jsonl, sha256, verify_artifacts, write_json, write_jsonl
from .intervals import windows as time_windows

VERSION = "literature-features-1.0"
COMPONENTS = ("research_visual", "research_speech", "research_activity")
QUALITY_ONLY_FIELDS = {"research_visual.head_gaze_joint_valid_seconds", "research_visual.valid_bilateral_eye_seconds"}
TIMING_QUARANTINE_SOURCE = "f9de768c55008be3a9c16483044c6e2c62b2b6cc70700a7ab8731ed90c8b2ad2"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _key(row):
    a, b = row["start"], row["end"]
    if not _finite(a) or not _finite(b) or a < 0 or b <= a:
        raise ValueError("Invalid source-time window")
    return round(a, 6), round(b, 6)


def _csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_timing_quarantine(receipt, media):
    """One source-specific, observed duplicate-PTS exception; no clock repair."""
    recovery = receipt.get("source_timing_recovery")
    if recovery is None:
        return None
    expected = {"policy": "exact-duplicate-video-PTS-quarantine-v1",
                "source_sha256": TIMING_QUARANTINE_SOURCE, "decoded_video_frames": 3991,
                "presented_video_frames": 3990, "discarded_zero_exposure_frame_indices": [31],
                "retained_duplicate_frame_index": 32, "duplicate_pts_seconds": 1.09986,
                "masked_visual_windows": [[0, 5]], "original_media_status": "fail",
                "original_media_issues": ["Nonmonotonic video PTS"],
                "no_source_bytes_changed": True, "no_clock_shift": True}
    if not isinstance(recovery, dict) or any(recovery.get(k) != v for k, v in expected.items()):
        raise ValueError("Timing quarantine differs from the independently observed source-specific exception")
    if receipt.get("source", {}).get("sha256") != TIMING_QUARANTINE_SOURCE:
        raise ValueError("Timing quarantine source digest differs")
    if media.get("status") != "fail" or media.get("issues") != expected["original_media_issues"]:
        raise ValueError("Original failed media audit must remain visible")
    videos = [row for row in media.get("streams", []) if row.get("type") == "video"]
    if len(videos) != 1:
        raise ValueError("Timing quarantine requires one original video track")
    decoded = media.get("decoded", {}).get(str(videos[0]["index"]), {})
    if decoded.get("frames") != 3991 or decoded.get("nonmonotonic") != 1:
        raise ValueError("Timing quarantine original decoded counts differ")
    if receipt.get("visual", {}).get("metadata", {}).get("frames_processed") != 3990:
        raise ValueError("Timing quarantine must account for every positive-exposure video frame")
    return recovery


def partial_derivation_admission(receipt, *, duration_seconds=None):
    """Admit successful raw inference with explicit linguistic exclusions.

    This is a reuse policy, never a rewrite of the original completion flags.
    A fresh research derivation must still finish and retain its own masks.
    """
    if receipt.get("suite_steps_finished") is True:
        return None
    if receipt.get("profile") != "research":
        raise ValueError("Partial derivation reuse requires the research profile")
    config = receipt.get("configuration", {})
    if config.get("max_seconds") is not None or config.get("visual_stride") != 1 or config.get("asr") is not True:
        raise ValueError("Partial derivation reuse requires every source frame and requested ASR")
    for name in ("visual", "openface", "audio"):
        if receipt.get(name, {}).get("status") not in {"complete", "ok"}:
            raise ValueError("Partial derivation reuse cannot admit a failed raw engine: " + name)
    audio = receipt["audio"]
    if audio.get("asr_status") not in {"complete", "complete_with_untimed_words", "insufficient_speech"}:
        raise ValueError("Partial derivation reuse requires successful ASR with preserved untimed words")
    if not audio.get("untimed_words_file") or not audio.get("words_file") or not audio.get("transcript_segments_file"):
        raise ValueError("Partial ASR alignment artifacts are missing")
    components = {name: receipt.get(name, {}) for name in
                  ("visual", "openface", "audio", "visual_events", "openface_summaries", "acoustics", "language", "research")}
    components.update({"all_content." + name: receipt.get("all_content", {}).get(name, {})
                       for name in ("visual_events", "openface_summaries", "acoustics", "language")})
    statuses = {name: item.get("status") for name, item in components.items()}
    if receipt.get("quality", {}).get("component_statuses") != statuses:
        raise ValueError("Partial component statuses differ from sealed quality evidence")
    if audio["asr_status"] == "insufficient_speech":
        if (not _finite(duration_seconds) or duration_seconds <= 0 or duration_seconds >= 5
                or list(time_windows([[0, duration_seconds]]))):
            raise ValueError("No-full-window admission requires sealed source duration below five seconds")
        expected = {"language": "unavailable", "all_content.language": "unavailable", "research": "partial"}
        if any(status != expected[name] if name in expected else status not in {"complete", "ok"}
               for name, status in statuses.items()):
            raise ValueError("Short-source admission cannot hide unrelated incomplete components")
        research = receipt["research"]
        if (type(research.get("window_count")) is not int or research["window_count"] != 0
                or not research.get("windows_file") or list(read_jsonl(research["windows_file"]))):
            raise ValueError("Short-source research must contain no full five-second windows")
        if {name: value.get("status") for name, value in research.get("components", {}).items()} != {
                "research_visual": "complete", "research_speech": "partial", "research_activity": "complete"}:
            raise ValueError("Short-source admission requires only the expected ASR opportunity limitation")
        from .intervals import duration, intersect
        speech = duration(intersect(audio.get("speech_intervals", []), audio.get("valid_intervals", [])))
        if audio.get("vad_status") != "complete" or audio.get("pitch_status") != "complete" or speech >= .5:
            raise ValueError("Short-source skipped-ASR evidence lacks completed physical channels or has enough speech")
        if any(list(read_jsonl(audio[key])) for key in ("words_file", "untimed_words_file", "transcript_segments_file")):
            raise ValueError("Skipped ASR must not contain fabricated transcript artifacts")
        return {"policy": "successful-raw-inference-with-no-full-window-v1",
                "original_suite_steps_finished": False,
                "original_partial_components": sorted(name for name, status in statuses.items() if status not in {"complete", "ok"}),
                "raw_engines_completed": True, "source_asr_status": "insufficient_speech", "asr_executed": False,
                "original_flags_and_artifacts_unchanged": True, "sealed_duration_seconds": duration_seconds,
                "detected_speech_seconds": speech, "empty_window_grid": True,
                "measurement_policy": "Retain physical source measurements and original unavailable language status. No full five-second ML window, label or probability is fabricated."}
    allowed = {"language", "all_content.language", "research"}
    partial = sorted(name for name, status in statuses.items() if status == "partial")
    if not partial or any(status not in {"complete", "ok", "partial"} or
                          (status == "partial" and name not in allowed) for name, status in statuses.items()):
        raise ValueError("Partial derivation reuse has unsupported incomplete components")
    research_components = receipt.get("research", {}).get("components", {})
    if set(research_components) != set(COMPONENTS) or any(
            component.get("status") not in ({"complete", "ok", "partial"} if name == "research_speech" else {"complete", "ok"})
            for name, component in research_components.items()):
        raise ValueError("Partial derivation reuse cannot admit an unrelated research failure")
    for name in ("language", "all_content.language"):
        if components[name].get("metadata", {}).get("source_asr_status") != audio["asr_status"]:
            raise ValueError("Partial language output is not bound to the declared ASR status")
    policy = "successful-raw-inference-with-untimed-ASR-v1"
    extra = {}
    if audio["asr_status"] == "complete":
        if partial != ["language"] or any(item.get("status") not in {"complete", "ok"}
                                           for item in research_components.values()):
            raise ValueError("Boundary reuse requires only selected language to be partial; full research must be complete")
        metadata = receipt["language"].get("metadata", {})
        declared = metadata.get("boundary_ambiguous_word_count")
        if type(declared) is not int or declared <= 0 or metadata.get("response_regions") != receipt.get("regions"):
            raise ValueError("Boundary reuse requires an explicit selected-region word exclusion")
        from .intervals import intersect
        regions = receipt["regions"]
        valid = intersect(audio.get("valid_intervals", []), regions)
        count = 0
        previous = -math.inf
        for word in read_jsonl(audio["words_file"]):
            a, b = word.get("start"), word.get("end")
            if not _finite(a) or not _finite(b) or b <= a or a < previous - 1e-6:
                raise ValueError("Boundary reuse requires valid monotonic timed words")
            previous = a
            middle = (a + b) / 2
            region = next((span for span in regions if span[0] <= middle < span[1]), None)
            exposure = next((span for span in valid if span[0] <= middle < span[1]), None)
            if region is not None and exposure is not None and (
                    a < max(region[0], exposure[0]) - 1e-6 or b > min(region[1], exposure[1]) + 1e-6):
                count += 1
        if count != declared or list(read_jsonl(audio["untimed_words_file"])):
            raise ValueError("Selected-region boundary evidence differs from original timed/untimed words")
        policy = "successful-raw-inference-with-selected-region-word-boundary-v1"
        extra = {"selected_region_boundary_word_count": count,
                 "selected_region_boundary_count_independently_recomputed": True,
                 "full_source_research_was_complete": True}
    return {"policy": policy,
            "original_suite_steps_finished": False, "original_partial_components": partial,
            "raw_engines_completed": True, "source_asr_status": audio["asr_status"],
            "original_flags_and_artifacts_unchanged": True,
            **extra,
            "measurement_policy": "Re-derive full-source research features from sealed raw artifacts; preserve original selected-region exclusions and untimed-word uncertainty. No word times are imputed."}


def validate_saved_receipt(path, *, verify_seal=True, allow_partial_derivations=False):
    """Bind editable receipt pointers to the sealed source and component records."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Saved receipt must be a regular file")
    path = path.resolve()
    parent = path.parent
    receipt = json.loads(path.read_text())
    if receipt.get("profile") not in {"full", "research"} or receipt.get("scope") != "full_clip":
        raise ValueError("Research reuse requires full or research profile with full-clip extraction")
    flags = ("extractors_completed", "implementation_unchanged_during_run", "source_unchanged_during_extraction")
    if not allow_partial_derivations:
        flags += ("suite_steps_finished",)
    for flag in flags:
        if receipt.get(flag) is not True:
            raise ValueError("Research reuse requires original completion and source/code stability: " + flag)
    if verify_seal and not verify_artifacts(parent):
        raise ValueError("Saved extraction artifact seal failed")
    sealed = json.loads((parent / "derived_manifest.json").read_text())["files"]
    def sealed_json(name):
        if name not in sealed:
            raise ValueError("Required reuse metadata is not sealed: " + name)
        return json.loads((parent / name).read_text())
    quality = sealed_json("qa/quality_report.json")
    if quality.get("source") != receipt.get("source"):
        raise ValueError("Receipt source differs from sealed source binding")
    if quality.get("export_reference") != receipt.get("export_reference"):
        raise ValueError("Receipt export reference differs from sealed source binding")
    if allow_partial_derivations and receipt.get("suite_steps_finished") is not True:
        if {k: v for k, v in quality.items() if k != "export_reference"} != receipt.get("quality"):
            raise ValueError("Partial receipt quality differs from sealed quality evidence")
    media = sealed_json("media.json")
    if not _finite(media.get("container_duration_seconds")) or media["container_duration_seconds"] <= 0:
        raise ValueError("Sealed source duration unavailable")
    if receipt.get("source_timing_recovery") is not None:
        recovery = validate_timing_quarantine(receipt, media)
        if sealed_json("source_timing_recovery.json") != recovery or quality.get("source_timing_recovery") != recovery:
            raise ValueError("Timing quarantine differs from sealed source/quality evidence")
    if "response_regions.json" in sealed and sealed_json("response_regions.json").get("regions") != receipt.get("regions"):
        raise ValueError("Receipt response regions differ from sealed admission")
    for name in ("visual", "openface", "audio", "visual_events", "acoustics", "language", "all_content"):
        if sealed_json(name + "_result.json") != receipt.get(name):
            raise ValueError("Receipt component differs from sealed record: " + name)
    if allow_partial_derivations and receipt.get("suite_steps_finished") is not True:
        for name, filename in (("openface_summaries", "openface_summaries_result.json"),
                               ("research", "research/research_result.json")):
            if sealed_json(filename) != receipt.get(name):
                raise ValueError("Partial receipt component differs from sealed record: " + name)
    artifact_keys = {"samples_file", "tracks_file", "gaze_tracks_file", "windows_file", "events_file", "csv_file",
                     "pitch_file", "words_file", "vad_probabilities_file", "transcript_segments_file", "untimed_words_file", "transcript_file"}
    def check_paths(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in artifact_keys and isinstance(item, str) and item:
                    p = Path(item)
                    if not p.is_absolute() or parent not in p.resolve().parents or p.resolve().relative_to(parent).as_posix() not in sealed:
                        raise ValueError("Runtime input is outside its sealed source extraction: " + key)
                check_paths(item)
        elif isinstance(value, list):
            for item in value:
                check_paths(item)
    names = ["visual", "openface", "audio", "visual_events", "acoustics", "language", "all_content"]
    if allow_partial_derivations and receipt.get("suite_steps_finished") is not True:
        names += ["research", "openface_summaries"]
    for name in names:
        check_paths(receipt[name])
    if allow_partial_derivations and receipt.get("suite_steps_finished") is not True:
        admission = partial_derivation_admission(receipt, duration_seconds=media["container_duration_seconds"])
        if admission["policy"] == "successful-raw-inference-with-no-full-window-v1":
            if "windows.jsonl.gz" not in sealed or list(read_jsonl(parent / "windows.jsonl.gz")):
                raise ValueError("Short-source primary ML grid must be sealed and empty")
    return receipt


def derive_research_features(receipt, output_dir, *, windows=None, regions=None):
    """Derive all research components on one exact source-time grid.

    Does not modify a prior extraction receipt or invoke new neural inference.
    A fresh full extraction also calls this function before sealing its receipt.
    """
    from .research_visual import derive_research_visual
    from .research_speech import derive_research_speech
    from .research_activity import derive_research_activity
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    regions = receipt["regions"] if regions is None else regions
    if windows is None:
        windows = [{"start": a, "end": b} for a, b in time_windows(regions)]
    keys = [_key(w) for w in windows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate research source-time windows")
    methods = {
        "research_visual": derive_research_visual,
        "research_speech": derive_research_speech,
        "research_activity": derive_research_activity,
    }
    components, maps, definitions, family_map = {}, {}, {}, {}
    for name, method in methods.items():
        component_regions = receipt["regions"] if name == "research_activity" else regions
        result = method(receipt, output_dir / name, windows=windows, regions=component_regions)
        if result.get("status") not in {"complete", "ok", "partial"}:
            raise RuntimeError(f"Research component {name} failed: {result}")
        native = list(read_jsonl(result["windows_file"]))
        mapping = {_key(row): row for row in native}
        if len(mapping) != len(native) or set(mapping) != set(keys):
            raise ValueError(f"{name}: output grid does not exactly match requested source windows")
        maps[name], components[name] = mapping, result
        metadata = result.get("metadata", {})
        for field, family in metadata.get("feature_families", {}).items():
            family_map[f"{name}.{field}"] = family
        for field, definition in metadata.get("feature_definitions", {}).items():
            definitions[f"{name}.{field}"] = definition
    joined = []
    for window, key in zip(windows, keys):
        row = {"start": key[0], "end": key[1], "features": {}, "valid_fraction": {},
               "missing_reasons": {}, "qualification": {}, "qualification_reasons": {}, "context": {}}
        for name, mapping in maps.items():
            native = mapping[key]
            if native.get("context"):
                row["context"][name] = native["context"]
            for field, value in native.get("features", {}).items():
                full = f"{name}.{field}"
                if value is not None and not _finite(value):
                    raise ValueError(f"Nonfinite/nonnumeric research predictor: {full}")
                row["features"][full] = value
                row["valid_fraction"][full] = native.get("valid_fraction", {}).get(field)
                if value is None:
                    row["missing_reasons"][full] = native.get("missing_reasons", {}).get(field, "not_observed")
                qualified = native.get("qualification", {}).get(field)
                if type(qualified) is not bool:
                    raise ValueError(f"Missing independent prerequisite qualification: {full}")
                if not qualified and value is not None:
                    raise ValueError(f"Unqualified predictor cannot carry a numeric measurement: {full}")
                row["qualification"][full] = qualified
                if not qualified:
                    row["qualification_reasons"][full] = native.get("qualification_reasons", {}).get(field, "prerequisite_not_met")
        joined.append(row)
    names = sorted({name for row in joined for name in row["features"]})
    if set(names) - set(family_map):
        raise ValueError(f"Features without literature family mapping: {sorted(set(names)-set(family_map))}")
    path = output_dir / "research_windows.jsonl.gz"
    write_jsonl(path, joined)
    _csv(output_dir / "research_features.csv", ["start", "end"] + names,
         [{"start": row["start"], "end": row["end"], **row["features"]} for row in joined])
    events = []
    for name, result in components.items():
        if result.get("events_file"):
            events.extend({**event, "component": name} for event in read_jsonl(result["events_file"]))
    events.sort(key=lambda row: row.get("start", row.get("t", 0)))
    write_jsonl(output_dir / "research_events.jsonl.gz", events)
    status = "complete" if all(x.get("status") in {"complete", "ok"} for x in components.values()) else "partial"
    result = {"status": status, "version": VERSION, "windows_file": str(path),
              "csv_file": str(output_dir / "research_features.csv"),
              "events_file": str(output_dir / "research_events.jsonl.gz"),
              "window_count": len(joined), "feature_count": len(names), "event_count": len(events),
              "metadata": {"feature_names": names, "feature_families": family_map,
                           "feature_definitions": definitions},
              "components": components, "code_fingerprint": code_fingerprint(),
              "source_sha256": receipt.get("source", {}).get("sha256"),
              "measurement_accuracy_verified": False}
    write_json(output_dir / "research_result.json", result)
    return result


def coverage_table(rows, family_map):
    """Keep the unconditional denominator beside prerequisite-based completion."""
    names = sorted({name for row in rows for name in row["features"]})
    table = []
    for name in names:
        eligible = [row for row in rows if row["qualification"].get(name) is True]
        observed = [row for row in rows if _finite(row["features"].get(name))]
        observed_eligible = sum(_finite(row["features"].get(name)) for row in eligible)
        table.append({"feature": name, "family": family_map.get(name), "total_windows": len(rows),
                      "qualifying_windows": len(eligible), "observed_windows": len(observed),
                      "observed_qualifying_windows": observed_eligible,
                      "all_window_fraction": len(observed) / len(rows) if rows else None,
                      "qualifying_completion_fraction": observed_eligible / len(eligible) if eligible else None,
                      "distinct_observed_values": len({row["features"][name] for row in observed}),
                      "missing_reasons": json.dumps(dict(Counter(row["missing_reasons"].get(name, "not_observed")
                                            for row in rows if not _finite(row["features"].get(name)))), sort_keys=True),
                      "nonqualifying_reasons": json.dumps(dict(Counter(row["qualification_reasons"].get(name, "unknown")
                                                  for row in rows if not row["qualification"].get(name))), sort_keys=True)})
    return table


def select_ml_features(rows, coverage, *, minimum=0.90):
    """Missingness-only selection; no labels or identity are inspected.

    Available: every nonconstant field observed in >=90% of interview windows.
    Core: deterministic subset retaining >=90% jointly complete windows.
    No imputation is performed on the collection before splitting a model.
    """
    available = sorted(x["feature"] for x in coverage if x["feature"] not in QUALITY_ONLY_FIELDS and x["all_window_fraction"] is not None
                       and x["all_window_fraction"] + 1e-12 >= minimum and x["distinct_observed_values"] > 1)
    complete = set(range(len(rows)))
    core, excluded = [], []
    for name in available:
        candidate = complete & {i for i, row in enumerate(rows) if _finite(row["features"].get(name))}
        if rows and len(candidate) / len(rows) + 1e-12 >= minimum:
            core.append(name)
            complete = candidate
        else:
            excluded.append({"feature": name, "reason": "would_reduce_joint_complete_windows_below_90_percent"})
    return {"available": available, "core": core, "complete_indices": sorted(complete) if core else [],
            "not_in_joint_core": excluded, "minimum_fraction": minimum}


def build_research_dataset(roots, output_dir, *, allow_partial_derivations=False):
    """Upgrade verified existing receipts; no source videos leave the machine."""
    from .runner import collect_dataset
    output_dir = Path(output_dir).resolve()
    roots = [Path(root).resolve() for root in roots]
    if any(output_dir == root or root in output_dir.parents or output_dir in root.parents for root in roots):
        raise ValueError("Research output must be disjoint from input extraction trees")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError("Research output must be new or empty; existing outputs are preserved")
    output_dir.mkdir(parents=True, exist_ok=True)
    implementation = code_fingerprint()
    original = collect_dataset(roots, output_dir / "verified_input", research_reuse=allow_partial_derivations)
    if original["rejected_receipts"]:
        # Explicitly retain exclusions; canonical valid recordings may proceed.
        write_json(output_dir / "input_exclusions.json", original["rejected_receipts"])
    original_rows = list(read_jsonl(original["dataset_file"]))
    groups = {path: [] for path in original["canonical_receipts"]}
    for row in original_rows:
        groups.setdefault(row["receipt"], []).append(row)
    if not groups:
        raise ValueError("No verified canonical extraction receipts with analysis windows")
    rows, events, receipts, families, definitions = [], [], [], {}, {}
    for receipt_path, selected in sorted(groups.items()):
        path = Path(receipt_path)
        receipt = validate_saved_receipt(path, verify_seal=False, allow_partial_derivations=allow_partial_derivations)
        duration = json.loads((path.parent / "media.json").read_text())["container_duration_seconds"]
        regions = [[0.0, duration]]
        grid = [{"start": a, "end": b} for a, b in time_windows(regions)]
        digest = receipt["source"]["sha256"]
        print(f"Research features: {receipt.get('export_reference', {}).get('response_id', digest[:12])} ({len(grid)} windows)", flush=True)
        result = derive_research_features(receipt, output_dir / "clips" / digest[:16], windows=grid, regions=regions)
        families.update(result["metadata"]["feature_families"])
        definitions.update(result["metadata"].get("feature_definitions", {}))
        selected_map = {_key(row): row for row in selected}
        reference = receipt.get("export_reference", receipt.get("response_context", {}))
        for row in read_jsonl(result["windows_file"]):
            parent = selected_map.get(_key(row))
            metadata = {k: reference.get(k) for k in ("participant_id", "response_id", "question_id", "role")}
            rows.append({**row, **metadata, "source_sha256": digest,
                         "analysis_selected": parent is not None,
                         "participant_reports": parent.get("participant_reports", []) if parent else [],
                         "parent_receipt": str(path), "target": None})
        events.extend({**event, "source_sha256": digest, "participant_id": reference.get("participant_id"),
                       "response_id": reference.get("response_id"), "role": reference.get("role")}
                      for event in read_jsonl(result["events_file"]))
        receipts.append({"parent_receipt": str(path), "parent_receipt_sha256": sha256(path),
                         "participant_id": reference.get("participant_id"), "response_id": reference.get("response_id"),
                         "role": reference.get("role"),
                         "status": result["status"] if grid else "not_applicable_no_full_windows",
                         "derivation_status": result["status"], "empty_window_grid": not grid,
                         "unmodeled_source_intervals": [[0.0, duration]] if not grid else [],
                         "source_timing_recovery": receipt.get("source_timing_recovery"),
                         "parent_suite_steps_finished": receipt.get("suite_steps_finished"),
                         "partial_admission": partial_derivation_admission(receipt, duration_seconds=duration) if allow_partial_derivations else None,
                         "source_sha256": digest, "duration_seconds": duration,
                         "full_five_second_windows": len(grid), "analysis_windows": len(selected),
                         "research_receipt": str(Path(result["windows_file"]).parent / "research_result.json")})
        write_json(output_dir / "progress.json", {"clips_finished": len(receipts), "windows": len(rows)})
    keys = [(row["source_sha256"], *_key(row)) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate source/window identifiers in research dataset")
    selected = [row for row in rows if row["analysis_selected"]]
    if len(selected) != len(original_rows):
        raise ValueError("Original analysis windows were lost or expanded by the join")
    interviews = [row for row in selected if row["role"] == "interview"]
    write_jsonl(output_dir / "all_source_windows.jsonl.gz", rows)
    write_jsonl(output_dir / "analysis_windows.jsonl.gz", selected)
    write_jsonl(output_dir / "events.jsonl.gz", events)
    metadata_fields = ["row_id", "participant_id", "response_id", "question_id", "role", "source_sha256", "start", "end", "analysis_selected"]
    names = sorted(families)
    for population, population_rows in (("all_source", rows), ("analysis", selected), ("interview", interviews)):
        _csv(output_dir / f"{population}_features.csv", metadata_fields + names,
             [{"row_id": i, **{key: row[key] for key in metadata_fields if key != "row_id"}, **row["features"]}
              for i, row in enumerate(population_rows)])
        profile = coverage_table(population_rows, families)
        if profile:
            _csv(output_dir / f"coverage_{population}.csv", list(profile[0]), profile)
    interview_coverage = coverage_table(interviews, families)
    selection = select_ml_features(interviews, interview_coverage)
    ml_dir = output_dir / "ml"
    ml_dir.mkdir(exist_ok=True)
    for label, fields in (("available", selection["available"]), ("core", selection["core"])):
        _csv(ml_dir / f"X_{label}.csv", fields, [{name: row["features"].get(name) for name in fields} for row in interviews])
    conditional_names = sorted(x["feature"] for x in interview_coverage if x["observed_windows"]
                               and x["distinct_observed_values"] > 1 and x["feature"] not in QUALITY_ONLY_FIELDS)
    _csv(ml_dir / "X_all_measured.csv", conditional_names,
         [{name: row["features"].get(name) for name in conditional_names} for row in interviews])
    _csv(ml_dir / "qualification_all_measured.csv", conditional_names,
         [{name: int(row["qualification"].get(name, False)) for name in conditional_names} for row in interviews])
    voiced_indices = [i for i, row in enumerate(interviews)
                      if row["qualification"].get("research_speech.f0_speech_median_hz") is True]
    voiced_rows = [interviews[i] for i in voiced_indices]
    voiced_coverage = coverage_table(voiced_rows, families)
    speech_fields = sorted(x["feature"] for x in voiced_coverage if x["family"] == "FE18"
                           and x["all_window_fraction"] is not None and x["all_window_fraction"] + 1e-12 >= .90
                           and x["distinct_observed_values"] > 1)
    _csv(ml_dir / "X_speech_voiced.csv", speech_fields,
         [{name: row["features"].get(name) for name in speech_fields} for row in voiced_rows])
    _csv(ml_dir / "rows_speech_voiced.csv", metadata_fields,
         [{"row_id": i, **{key: interviews[i][key] for key in metadata_fields if key != "row_id"}} for i in voiced_indices])
    write_json(ml_dir / "conditional_feature_sets.json", {"all_measured": conditional_names,
               "speech_voiced": {"features": speech_fields, "row_ids": voiced_indices,
               "qualification": "Predeclared valid source/acoustic exposure and >=0.5s positive speech F0; not a target label. No silent windows replaced by zero pitch."}})
    _csv(ml_dir / "rows.csv", metadata_fields, [{"row_id": i, **{key: row[key] for key in metadata_fields if key != "row_id"}}
                                              for i, row in enumerate(interviews)])
    indices = selection["complete_indices"]
    _csv(ml_dir / "X_core_complete.csv", selection["core"],
         [{name: interviews[i]["features"].get(name) for name in selection["core"]} for i in indices])
    _csv(ml_dir / "rows_core_complete.csv", metadata_fields,
         [{"row_id": i, **{key: interviews[i][key] for key in metadata_fields if key != "row_id"}} for i in indices])
    write_jsonl(ml_dir / "participant_reports_separate.jsonl.gz",
                [{"row_id": i, "reports": row["participant_reports"], "independent_display_target": None}
                 for i, row in enumerate(interviews)])
    write_json(ml_dir / "feature_selection.json", selection)
    write_jsonl(ml_dir / "labeled_rows_template.jsonl.gz",
                [{**{key: row[key] for key in ("participant_id", "response_id", "question_id", "role", "start", "end")},
                  "features": {name: row["features"].get(name) for name in selection["core"]},
                  "target": None, "assessable": False, "target_source": None}
                 for row in interviews])
    write_json(output_dir / "feature_dictionary.json", {"feature_families": families, "feature_definitions": definitions})
    if implementation != code_fingerprint():
        raise RuntimeError("Implementation changed during run; use a new destination after code is stable")
    result = {"status": "complete" if all(x["status"] in {"complete", "not_applicable_no_full_windows"} for x in receipts) else "partial", "version": VERSION, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "code_fingerprint": implementation, "parent_dataset": original, "recordings": receipts,
              "counts": {"participants": len({r["participant_id"] for r in receipts}), "clips": len(receipts),
                         "all_source_windows": len(rows), "analysis_windows": len(selected), "interview_windows": len(interviews),
                         "research_numeric_features": len(names), "events": len(events),
                         "ml_available_features": len(selection["available"]), "ml_core_features": len(selection["core"]),
                         "ml_joint_complete_windows": len(indices), "ml_all_measured_features": len(conditional_names),
                         "speech_voiced_windows": len(voiced_rows), "speech_voiced_features": len(speech_fields)},
              "ml_joint_complete_fraction": len(indices) / len(interviews) if interviews and selection["core"] else None,
              "quality_policy": "Predeclared channel/opportunity qualification is reported alongside ALL-window coverage. Empty qualifying denominators are NA, never 100%. ML column selection uses >=90% ALL interview windows and nonconstant values; joint core retains >=90% complete windows.",
              "ml_policy": "Predictor matrices contain only measurements. Identity/task/time metadata and participant self-reports are separate. No collection-wide imputation or psychological labels are fabricated.",
              "feature_selection_scope": "Provisional development-data descriptive selection using this collection's missingness and constancy. Recompute eligibility/column selection within each training fold for an independent evaluation; full measured fields are retained for that purpose.",
              "measurement_accuracy_verified": False,
              "partial_derivation_reuse_enabled": allow_partial_derivations,
              "interpretation": "Actual saved-model-track extraction on recorded participant data; completion/coverage is not event detection accuracy or held-out ML performance."}
    write_json(output_dir / "run.json", result)
    return result
