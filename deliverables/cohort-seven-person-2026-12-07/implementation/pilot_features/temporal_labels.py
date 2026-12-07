"""Source-bound, overlapping participant-report targets for temporal modeling.

These targets describe retrospective reports during annotated time. They are not
independent psychological truth, activity detectors, or assistance labels.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from .common import read_jsonl, sha256, write_json, write_jsonl
from .intervals import duration, intersect, union

PROTOCOL_ORDER = ("taking-in", "remembering", "working-out", "wording", "following", "mixed")
DEFAULT_LABELS = {"taking-in": "Taking in information", "remembering": "Remembering information",
                  "working-out": "Working out an answer", "wording": "Choosing wording",
                  "following": "Following existing wording", "mixed": "Mixed / concurrent activity"}
MINIMUM_KNOWN_FRACTION = .8


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _validate_reports(reports, *, max_end=None, require_ids=False):
    if not isinstance(reports, list):
        raise ValueError("Participant reports must be a list")
    ids, text = set(), {}
    for report in reports:
        if not isinstance(report, dict):
            raise ValueError("Participant report must be an object")
        a, b = report.get("start"), report.get("end")
        if not _finite(a) or not _finite(b) or a < 0 or b <= a or (max_end is not None and b > max_end + 1e-6):
            raise ValueError("Invalid source-time report interval")
        if type(report.get("isUncertain")) is not bool:
            raise ValueError("Report uncertainty must be explicit")
        label = report.get("labelID")
        if not isinstance(label, str) or not label:
            raise ValueError("Missing report label ID")
        if label == "uncertain" and report["isUncertain"] is not True:
            raise ValueError("Cannot remember must remain uncertain")
        if require_ids:
            if b - a > 10 + 1e-6:
                raise ValueError("Report exceeds source protocol's10-second quotation limit")
            id = report.get("id")
            if not isinstance(id, str) or not id or id in ids:
                raise ValueError("Missing or duplicate report ID")
            ids.add(id)
            name = report.get("labelText")
            if not isinstance(name, str) or not name:
                raise ValueError("Missing report label text")
            if label in text and text[label] != name:
                raise ValueError("One label ID has conflicting label texts")
            text[label] = name
    return reports


def window_report_targets(start, end, reports, label_ids, *, minimum_known_fraction=MINIMUM_KNOWN_FRACTION):
    """Pure interval helper: independent label occupancy over substantive union.

    Unknown gaps and uncertainty-only exposure never become negative examples.
    In a qualified partially covered window, zero means no substantive report of
    that label within known annotated time, NOT psychological absence. Labels are
    nonexclusive and may sum above1. Substantive reports take precedence over an
    overlapping Cannot remember interval, matching the source union protocol;
    that overlap is retained as an explicit diagnostic.
    """
    if not _finite(start) or not _finite(end) or start < 0 or end <= start:
        raise ValueError("Window must have finite positive source duration")
    if not _finite(minimum_known_fraction) or not 0 < minimum_known_fraction <= 1:
        raise ValueError("Known-exposure threshold must be in(0,1]")
    labels = list(label_ids)
    if len(labels) != len(set(labels)) or any(not isinstance(x, str) or not x or x == "uncertain" for x in labels):
        raise ValueError("Target labels must be unique substantive label IDs")
    _validate_reports(reports)
    window = [[start, end]]
    substantive = [r for r in reports if not r["isUncertain"]]
    uncertain = [r for r in reports if r["isUncertain"]]
    known_spans = intersect([[r["start"], r["end"]] for r in substantive], window)
    uncertain_spans = intersect([[r["start"], r["end"]] for r in uncertain], window)
    all_spans = union(known_spans + uncertain_spans)
    known, unclear, covered = duration(known_spans), duration(uncertain_spans), duration(all_spans)
    overlap = duration(intersect(known_spans, uncertain_spans))
    length = end - start
    eligible = known / length + 1e-9 >= minimum_known_fraction
    per_label = {label: duration(intersect([[r["start"], r["end"]] for r in substantive if r["labelID"] == label], window)) for label in labels}
    targets = {label: min(1., max(0., seconds / known)) if eligible else None for label, seconds in per_label.items()}
    clipped = [r for r in reports if r["start"] < end and start < r["end"]]
    boundaries = sorted({float(start), float(end)} | {max(float(start), r["start"]) for r in clipped} | {min(float(end), r["end"]) for r in clipped})
    sets, segments = set(), []
    for a, b in zip(boundaries, boundaries[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2
        active = sorted({r["labelID"] for r in substantive if r["start"] <= mid < r["end"]})
        uncertain_here = any(r["start"] <= mid < r["end"] for r in uncertain)
        if active:
            sets.add(tuple(active))
        segments.append({"start": a, "end": b, "substantive_label_ids": active,
                         "uncertain_reported": uncertain_here,
                         "knowledge_status": "substantive_known" if active else "uncertain_only" if uncertain_here else "unreported_unknown"})
    return {"target_fractions": targets, "target_masks": {label: eligible for label in labels},
            "label_report_seconds": per_label,
            "observed_label_ids": sorted({r["labelID"] for r in substantive if r["start"] < end and start < r["end"]}),
            "observed_label_sets": [list(x) for x in sorted(sets)], "report_segments": segments,
            "report_coverage": {"window_seconds": length, "substantive_known_seconds": known,
                "substantive_known_fraction": known / length, "reported_union_seconds": covered,
                "uncertain_only_seconds": max(0., unclear - overlap), "uncertain_and_substantive_seconds": overlap,
                "unreported_unknown_seconds": max(0., length - covered),
                "minimum_substantive_known_fraction": minimum_known_fraction, "eligible_for_report_targets": eligible},
            "target_mask_reason": None if eligible else f"substantive_known_exposure_below{minimum_known_fraction*100:g}_percent"}


def _sealed_json(parent, manifest, name):
    record = manifest.get("files", {}).get(name)
    path = parent / name
    if not isinstance(record, dict) or path.is_symlink() or not path.is_file():
        raise ValueError("Required reference binding is not sealed: " + name)
    if path.stat().st_size != record.get("size") or sha256(path) != record.get("sha256"):
        raise ValueError("Sealed reference binding changed: " + name)
    return json.loads(path.read_text())


def _bound_parent(entry):
    raw_path = Path(entry["parent_receipt"])
    if raw_path.is_symlink() or not raw_path.is_file():
        raise ValueError("Missing/symlink parent receipt")
    path = raw_path.resolve()
    if sha256(path) != entry.get("parent_receipt_sha256"):
        raise ValueError("Parent receipt differs from research-run provenance")
    receipt = json.loads(path.read_text());parent = path.parent
    manifest = json.loads((parent / "derived_manifest.json").read_text())
    if manifest.get("format") != "interview-derived-artifacts-v1":
        raise ValueError("Missing parent artifact seal")
    qa = _sealed_json(parent, manifest, "qa/quality_report.json")
    expanded = _sealed_json(parent, manifest, "expanded/quality.json")
    media = _sealed_json(parent, manifest, "media.json")
    if qa.get("source") != receipt.get("source") or qa.get("export_reference") != receipt.get("export_reference"):
        raise ValueError("Parent source/reference differs from sealed QA")
    reference = qa.get("export_reference")
    context = expanded.get("source_metadata")
    if not isinstance(reference, dict) or not isinstance(context, dict):
        raise ValueError("Missing sealed response/assignment context")
    if any(context.get(k) != reference.get(k) for k in ("participant_id", "response_id", "question_id", "role", "archive", "relative_file")):
        raise ValueError("Sealed assignment/report context differs from sealed source identity")
    reports = receipt.get("participant_reports")
    _validate_reports(reports, max_end=media.get("container_duration_seconds"), require_ids=True)
    if context.get("participant_reports_sha256") != _digest(reports):
        raise ValueError("Full participant reports differ from sealed source-context digest")
    if receipt["source"].get("sha256") != entry.get("source_sha256"):
        raise ValueError("Research-run source digest differs from parent")
    return receipt, reference, context, reports, {"parent_receipt": str(path), "parent_receipt_sha256": sha256(path),
        "source_qa_sha256": sha256(parent / "qa/quality_report.json"),
        "sealed_context_sha256": sha256(parent / "expanded/quality.json"),
        "participant_reports_sha256": _digest(reports)}


def prepare_temporal_labels(research_root, out):
    """Prepare164all-source interview windows and a separately masked inference set.

    Counts are determined from the supplied verified run, not hardcoded. Read full
    parent reports; row-level summaries may omit pre-prompt reports. Only small
    sealed metadata artifacts are hashed here; no media or model inference runs.
    """
    root, out = Path(research_root).resolve(), Path(out).resolve()
    run = json.loads((root / "run.json").read_text())
    if run.get("status") != "complete":
        raise ValueError("Research extraction run must be complete")
    entries = run.get("recordings", [])
    parents, labels, sources = {}, DEFAULT_LABELS.copy(), []
    observed_ids = set()
    for entry in entries:
        receipt, ref, context, reports, proof = _bound_parent(entry)
        digest = receipt["source"]["sha256"]
        if digest in parents:
            raise ValueError("Duplicate source recording in research run")
        parents[digest] = (receipt, ref, context, reports, proof)
        if ref.get("role") == "interview":
            for report in reports:
                if not report["isUncertain"]:
                    observed_ids.add(report["labelID"])
                    if report["labelID"] in labels and labels[report["labelID"]] != report["labelText"]:
                        raise ValueError("One label ID has conflicting names across sources")
                    labels[report["labelID"]] = report["labelText"]
        sources.append({**{k: ref.get(k) for k in ("participant_id", "response_id", "question_id", "role")},
            "source_sha256": digest, "eligible_interview_training": ref.get("role") == "interview",
            "assigned_condition": context.get("assigned_condition"), "assignment_source": context.get("assignment_source"),
            "substantive_report_events": sum(not r["isUncertain"] for r in reports),
            "uncertain_report_events": sum(r["isUncertain"] for r in reports), "provenance": proof})
    order = [x for x in PROTOCOL_ORDER if x in labels] + sorted(set(labels) - set(PROTOCOL_ORDER))
    raw_rows = list(read_jsonl(root / "all_source_windows.jsonl.gz"))
    output, training, seen = [], [], set()
    for index, row in enumerate(raw_rows):
        digest = row.get("source_sha256")
        if digest not in parents:
            raise ValueError("Window has no source-bound parent")
        receipt, ref, context, reports, proof = parents[digest]
        for k in ("participant_id", "response_id", "question_id", "role"):
            if row.get(k) != ref.get(k):
                raise ValueError("Window metadata differs from sealed parent: " + k)
        a, b = row.get("start"), row.get("end")
        target = window_report_targets(a, b, reports, order)
        key = (digest, round(a, 9), round(b, 9))
        if key in seen:
            raise ValueError("Duplicate source-time target window")
        seen.add(key)
        features = row.get("features")
        if not isinstance(features, dict) or any(v is not None and not _finite(v) for v in features.values()):
            raise ValueError("Features must remain finite numeric or null")
        forbidden = {"participant_id", "response_id", "question_id", "role", "assigned_condition", "assignment_source", "target", "target_fractions", "participant_reports"}
        if forbidden & set(features):
            raise ValueError("Reference/identity metadata cannot be predictors")
        for label in set(order) - observed_ids:
            target["target_fractions"][label] = None
            target["target_masks"][label] = False
        if ref.get("role") != "interview":
            target["target_fractions"] = dict.fromkeys(order)
            target["target_masks"] = dict.fromkeys(order, False)
            target["target_mask_reason"] = "noninterview_inference_only"
        result = {"row_id": index, "source_sha256": digest, "start": a, "end": b,
            "participant_id": ref.get("participant_id"), "response_id": ref.get("response_id"),
            "question_id": ref.get("question_id"), "role": ref.get("role"),
            "groups": {"participant": ref.get("participant_id"), "response": ref.get("response_id"),
                       "question": ref.get("question_id"), "source": digest},
            "assigned_condition": context.get("assigned_condition"), "assignment_source": context.get("assignment_source"),
            "analysis_selected": row.get("analysis_selected") is True,
            "features": features, **target, "parent_provenance": proof,
            "target_interpretation": "substantive participant-report occupancy within known annotated time; not independent mental-state truth"}
        output.append(result)
        if ref.get("role") == "interview":
            training.append(result)
    support = {}
    for label in order:
        relevant = [(digest, reports) for digest, (_, ref, _, reports, _) in parents.items() if ref.get("role") == "interview"]
        event_count = sum(r["labelID"] == label and not r["isUncertain"] for _, reports in relevant for r in reports)
        clip_count = sum(any(r["labelID"] == label and not r["isUncertain"] for r in reports) for _, reports in relevant)
        support[label] = {"label_text": labels[label], "configured": label in DEFAULT_LABELS,
            "observed_in_interview_reports": label in observed_ids,
            "support_status": "observed_report_support" if label in observed_ids else "unsupported_no_positive_report_events", "report_events": event_count, "clips_with_reports": clip_count,
            "interview_windows": len(training), "qualifying_windows": sum(r["target_masks"][label] for r in training),
            "positive_target_windows": sum(r["target_fractions"][label] is not None and r["target_fractions"][label] > 0 for r in training),
            "zero_report_fraction_windows": sum(r["target_fractions"][label] == 0 for r in training),
            "masked_windows": sum(not r["target_masks"][label] for r in training),
            "windows_with_any_label_report_overlap": sum(r["label_report_seconds"][label] > 0 for r in training),
            "clip_union_report_seconds": sum(duration([[r["start"], r["end"]] for r in reports if r["labelID"] == label and not r["isUncertain"]]) for _, reports in relevant)}
    out.mkdir(parents=True, exist_ok=True)
    rows_file, inference_file = out / "temporal_training_windows.jsonl.gz", out / "temporal_all_source_windows.jsonl.gz"
    write_jsonl(rows_file, training);write_jsonl(inference_file, output)
    schema = {"labels": [{"id": x, "text": labels[x], "configured": x in DEFAULT_LABELS,
                            "observed_in_interview_reports": x in observed_ids} for x in order], "exclusive": False,
        "configured_label_ids": list(PROTOCOL_ORDER), "observed_label_ids": [x for x in order if x in observed_ids],
        "unobserved_protocol_labels_not_modeled": [x for x in PROTOCOL_ORDER if x not in observed_ids],
        "target_definition": "per-label substantive report union seconds / union of all substantive reported seconds in each window",
        "known_exposure_gate": MINIMUM_KNOWN_FRACTION, "unknown_and_uncertain_only_are_zero": False,
        "zero_interpretation": "label not substantively reported within known annotated time; not psychological absence",
        "overlap_policy": "independent fractional targets; sums may exceed1; no softmax/collapse",
        "measurement_accuracy_verified": False, "independent_display_labels": False}
    labels_file, support_file = out / "temporal_label_schema.json", out / "temporal_label_support.json"
    write_json(labels_file, schema);write_json(support_file, support);write_json(out / "sources_recordings.json", sources)
    result = {"status": "complete", "rows_file": str(rows_file), "inference_rows_file": str(inference_file),
        "labels_file": str(labels_file), "support_file": str(support_file), "sources_recordings": sources,
        "counts": {"all_source_windows": len(output), "interview_windows": len(training), "labels": len(order),
            "participants": len({r["participant_id"] for r in training}),
            "qualifying_interview_windows": sum(r["report_coverage"]["eligible_for_report_targets"] for r in training),
            "unknown_or_insufficient_interview_windows": sum(not r["report_coverage"]["eligible_for_report_targets"] for r in training)},
        "assigned_conditions": dict(Counter(x["assigned_condition"] or "unknown" for x in sources if x["eligible_interview_training"])),
        "source_run_sha256": sha256(root / "run.json"), "source_windows_sha256": sha256(root / "all_source_windows.jsonl.gz"),
        "participant_reports_from_full_parent_receipts": True, "window_report_summaries_used": False,
        "assignment_binding": "sealed QA binds source identity; sealed expanded/quality source_metadata binds assignment and full report digest",
        "target_policy": schema, "support": support,
        "limitations": ["Retrospective participant reports are training references, not independent mental-state ground truth.",
            "Unknown/uncertain-only time is masked; reported labels may overlap.",
            "One participant/one assigned condition cannot validate participant-general assistance prediction."]}
    write_json(out / "temporal_labels_result.json", result)
    return result
