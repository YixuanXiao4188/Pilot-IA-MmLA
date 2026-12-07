#!/usr/bin/env python3
"""Independent saved-artifact cohort QA; no production imports or media reads.

Run during extraction for a pending progress receipt, and rerun with
--verify-derived --require-complete after the combined feature export exists.
The hash option reads derived artifacts only, never original media/archives.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
WORKSPACE = BASE.parents[2]
EXPECTED_PEOPLE = {
    "P07",
    "P06",
    "P03",
    "P01",
    "P05",
    "P02",
    "P04",
}
EXPECTED_SOURCE_COUNT = 105
EXPECTED_INTERVIEW_SOURCE_COUNT = 84
REQUESTED_PEOPLE = frozenset(EXPECTED_PEOPLE)
DEVELOPMENT_PERSON = "P07"
FROZEN_SCHEMA = None
RECOVERY_SOURCE = "f9de768c55008be3a9c16483044c6e2c62b2b6cc70700a7ab8731ed90c8b2ad2"
RECOVERY_FINGERPRINT = "73b4282e8fe8680afbfc6d3d896087ea93538889802cf6c06044533888ee94ec"
RECOVERY_PROOF = None
AUDIO_RECOVERY_FINGERPRINT = "5a02616242650f19178883f029d86e9f89c79e042edd6706f44aa5cd88ff8808"
AUDIO_RECOVERY_PROOF = None
FIXED_FEATURES = [
    "research_speech.conditional_phrase_candidate_count",
    "research_speech.immediate_repetition_count",
    "research_speech.phrase_repetition_count",
    "research_speech.silent_pause_count",
    "research_speech.silent_pause_fraction",
    "research_speech.silent_pause_rate_per_valid_minute",
    "research_speech.tentative_phrase_candidate_count",
    "research_visual.head_pitch_mean_deg",
    "research_visual.head_relative_hold_fraction",
    "research_visual.head_speed_mean_deg_s",
    "research_visual.head_yaw_mean_deg",
    "research_visual.model_gaze_pitch_mean_deg",
    "research_visual.model_gaze_speed_mean_deg_s",
    "research_visual.model_gaze_yaw_mean_deg",
    "research_visual.relative_gaze_excursion_count",
    "research_visual.relative_gaze_excursion_during_nonvad_fraction",
    "research_visual.relative_gaze_excursion_occupancy",
    "research_visual.relative_gaze_return_count",
]
BLOCKED_FAMILIES = {"FE11", "FE12", "FE13", "FE14", "FE15", "FE17"}
GOOD = {"complete", "ok"}
ASR_FREE_SPEECH = {"silent_pause_count", "silent_pause_rate_per_valid_minute", "silent_pause_fraction",
                  "silent_pause_duration_median_s", "silent_pause_duration_p90_s",
                  "first_vocalization_from_region_start_s", "matched_prompt_to_vocalization_s",
                  "substantive_answer_onset_s", "self_directed_talk_count"}


def load(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSON: " + x)))


def read_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSONL: " + x)))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def package_fingerprint(directory):
    h = hashlib.sha256()
    for path in sorted(Path(directory).glob("*.py")):
        h.update(path.name.encode());h.update(path.read_bytes())
    return h.hexdigest()


def timing_block_valid(block, trace_hash):
    expected = {"policy": "exact-duplicate-video-PTS-quarantine-v1", "source_sha256": RECOVERY_SOURCE,
        "decoded_video_frames": 3991, "presented_video_frames": 3990, "discarded_zero_exposure_frame_indices": [31],
        "retained_duplicate_frame_index": 32, "duplicate_pts_seconds": 1.09986, "masked_visual_windows": [[0, 5]],
        "original_media_status": "fail", "original_media_issues": ["Nonmonotonic video PTS"],
        "no_source_bytes_changed": True, "no_clock_shift": True, "runtime_trace_sha256": trace_hash,
        "runtime_full_trace_checked": True}
    return isinstance(block, dict) and all(block.get(k) == v for k, v in expected.items())


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def key(row):
    return (round(row["start"], 6), round(row["end"], 6))


def union(intervals):
    result = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1][1] = max(b, result[-1][1])
        else:
            result.append([a, b])
    return result


def exposure(intervals, start, end):
    return sum(max(0., min(b, end) - max(a, start)) for a, b in union(intervals))


def localize_asr_uncertainty(untimed, segments):
    """Independent interval control using only original unresolved anchors."""
    spans = []
    if not untimed or not segments:
        return {"global_mask": True, "intervals": []}
    previous = -math.inf
    for segment in segments:
        a, b = segment.get("start"), segment.get("end")
        if not finite(a) or not finite(b) or a < 0 or b <= a or a < previous-1e-6:
            return {"global_mask": True, "intervals": []}
        previous = a
    for word in untimed:
        a, b = word.get("start"), word.get("end")
        if not finite(a) or not finite(b) or a < 0 or b < a:
            return {"global_mask": True, "intervals": []}
        containing = [[s["start"], s["end"]] for s in segments if s["start"] <= a+1e-7 and b <= s["end"]+1e-7]
        if not containing:
            return {"global_mask": True, "intervals": []}
        spans.extend(containing)
    return {"global_mask": False, "intervals": union(spans)}


def asr_uncertainty(audio):
    status = audio.get("asr_status")
    if status == "complete":
        return {"global_mask": False, "intervals": []}
    if status != "complete_with_untimed_words":
        return {"global_mask": True, "intervals": []}
    try:
        return localize_asr_uncertainty(list(read_rows(audio["untimed_words_file"])), list(read_rows(audio["transcript_segments_file"])))
    except (OSError, ValueError, KeyError, TypeError):
        return {"global_mask": True, "intervals": []}


class Audit:
    def __init__(self):
        self.checks = []
        self.pending = []
        self.receipts = []
        self.seal_cache = {}

    def check(self, name, passed, detail=None):
        self.checks.append({"check": name, "passed": bool(passed), **({"detail": detail} if detail is not None else {})})

    def seal(self, directory, full_hash):
        directory = Path(directory).resolve()
        if directory in self.seal_cache:
            return self.seal_cache[directory]
        manifest = load(directory / "derived_manifest.json")
        files = manifest.get("files", {})
        self.check(str(directory) + ":seal_schema", manifest.get("format") == "interview-derived-artifacts-v1" and bool(files))
        failures = []
        for name, expected in files.items():
            relative = Path(name)
            path = directory / relative
            valid = (not relative.is_absolute() and ".." not in relative.parts and "\\" not in name
                     and directory in path.resolve().parents and not path.is_symlink() and path.is_file()
                     and type(expected.get("size")) is int)
            if valid:
                valid = path.stat().st_size == expected["size"]
            if valid and (full_hash or path.suffix == ".json"):
                valid = sha(path) == expected.get("sha256")
            if not valid:
                failures.append(name)
        self.check(str(directory) + ":sealed_files", not failures, failures[:20])
        self.seal_cache[directory] = files
        return files


def source_audits(new_root=None):
    records = {}
    paths = set(BASE.glob("source-*/audit.json"))
    if new_root:
        paths.update(Path(new_root).glob("*/audit.json"))
    for path in sorted(paths):
        data = load(path)
        by_path = {r["relativeFile"]: r for r in data.get("responses", [])}
        for item in data.get("files", []):
            if Path(item["path"]).suffix.lower() not in {".mov", ".mp4", ".webm"}:
                continue
            response = by_path.get(item["path"], {})
            scoped = None
            scope_path = path.parent / "scoped_admission.json"
            if data.get("integrity_pass") is False and scope_path.is_file():
                scoped = load(scope_path)
            scoped_entry = next((r for r in (scoped or {}).get("safe_sources", []) if r.get("sha256") == item["sha256"] and r.get("relative_file") == item["path"]), None)
            scoped_ok = bool(scoped_entry and RECOVERY_PROOF and RECOVERY_PROOF.get("valid")
                             and scoped.get("original_audit_sha256") == sha(path) and scoped.get("original_integrity_pass") is False)
            recovery_pending = bool(item["sha256"] == RECOVERY_SOURCE and RECOVERY_PROOF and RECOVERY_PROOF.get("valid")
                                    and data.get("integrity_pass") is False)
            media = response.get("media")
            if media is None and scoped:
                media = scoped.get("unreferenced_media_scoped_probes", {}).get(item["path"])
            records[item["sha256"]] = {"source_audit": str(path), "integrity_pass": data.get("integrity_pass"),
                "participant_id": data.get("participant_id"), "path": item["path"], "size_bytes": item["size_bytes"],
                "verified": item.get("verified"), "role": response.get("role", "unreferenced"), "media": media,
                "scoped_verified_source": scoped_ok, "source_specific_clock_exception": recovery_pending,
                "admissible_source_scope": data.get("integrity_pass") is True or scoped_ok or recovery_pending}
    return records


def audit_recovery_proofs(audit, new_root):
    """Recompute source-specific code/trace/control proof from saved bytes."""
    freeze_path = BASE / "pts-recovery-code-freeze.json"
    if not freeze_path.is_file():
        return None
    first_check = len(audit.checks)
    freeze = load(freeze_path);controls_path = BASE / "pts-recovery-controls.json";controls = load(controls_path)
    base = BASE / "frozen-code/pilot_features";recovery = BASE / "frozen-code-pts-recovery/pilot_features"
    base_files = {p.name: sha(p) for p in base.glob("*.py")}
    recovery_files = {p.name: sha(p) for p in recovery.glob("*.py")}
    declared = {r["path"]: r["sha256"] for r in freeze["files"]}
    changed = sorted(name for name in base_files if recovery_files.get(name) != base_files[name])
    audit.check("PTS_recovery:module_bytes_and_exact_change_scope", set(recovery_files) == set(base_files) and recovery_files == declared
                and changed == freeze.get("changed_modules") == ["media.py", "pipeline.py"])
    audit.check("PTS_recovery:independent_code_fingerprint", package_fingerprint(recovery) == freeze.get("recovery_code_fingerprint") == RECOVERY_FINGERPRINT
                and package_fingerprint(base) == freeze.get("base_fingerprint") and freeze.get("original_source_sha256") == RECOVERY_SOURCE)
    wrapper = WORKSPACE / "scripts/extract-0B-timing-recovery.py"
    audit.check("PTS_recovery:wrapper_and_controls_hashes", wrapper.resolve() == Path(freeze["wrapper_path"]).resolve() and sha(wrapper) == freeze["wrapper_sha256"]
                and Path(freeze["controls_file"]).resolve() == controls_path.resolve() and sha(controls_path) == freeze["controls_sha256"])
    diagnosis = load(BASE / "P01-B480614D-pts-diagnosis.json")
    trace_path = BASE / "P01-B480614D-decoded-video-pts.jsonl.gz"
    audit.check("PTS_recovery:independent_original_trace_hash", sha(trace_path) == diagnosis["raw_metadata_sha256"]
                and diagnosis["prior_full_file_hash_proof"]["sha256"] == RECOVERY_SOURCE and diagnosis["prior_full_file_hash_proof"]["verified"] is True)
    rows = list(read_rows(trace_path));h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps([row["frame_index_zero_based"], row["pts"], row["time_base"], row["source_t"]], separators=(",", ":")).encode())
    bad = [(a["frame_index_zero_based"], b["frame_index_zero_based"], a["source_t"], b["source_t"]) for a, b in zip(rows, rows[1:]) if b["source_t"] <= a["source_t"]]
    block = controls.get("source_timing_recovery", {})
    audit.check("PTS_recovery:exact_source_accounting_and_quarantine_block", timing_block_valid(block, h.hexdigest()))
    audit.check("PTS_recovery:full_original_clock_trace", len(rows) == 3991 and bad == [(31, 32, 1.09986, 1.09986)]
                and h.hexdigest() == block.get("runtime_trace_sha256") and block.get("runtime_full_trace_checked") is True)
    retained = [r for r in rows if r["frame_index_zero_based"] != 31]
    presented = [{"start": a["source_t"], "end": min(b["source_t"], a["source_t"]+.1), "pts": a["pts"]} for a, b in zip(retained, retained[1:])]
    last = retained[-1]
    last_duration = float(last["duration"]*Fraction(last["time_base"])) if last.get("duration") else 1/float(Fraction(diagnosis["stream"]["average_rate"]))
    presented.append({"start": last["source_t"], "end": last["source_t"]+min(last_duration,.1), "pts": last["pts"]})
    audit.check("PTS_recovery:presented_interval_controls", len(retained) == 3990 and 3991 == len(retained)+1
                and all(b["source_t"] > a["source_t"] for a, b in zip(retained, retained[1:]))
                and len(presented) == 3990 and all(r["end"] > r["start"] for r in presented)
                and presented[:40] == controls.get("first41_presented_trace") and controls.get("actual_full_presented_intervals") == 3990
                and controls.get("retained_actual_frame32") is True and controls.get("discarded_actual_frame31") is True
                and controls.get("strictly_positive_exposure") is True and controls.get("status") == "passed")
    original_path = Path(new_root) / "P01/audit.json";original = load(original_path)
    scoped_path = original_path.parent / "scoped_admission.json";scoped = load(scoped_path)
    media_files = {r["sha256"]: r for r in original["files"] if Path(r["path"]).suffix.lower() in {".mov", ".mp4"}}
    expected_safe = set(media_files)-{RECOVERY_SOURCE}
    safe = scoped.get("safe_sources", [])
    safe_ok = len(safe) == 14 and {r["sha256"] for r in safe} == expected_safe
    for entry in safe:
        item = media_files.get(entry["sha256"], {})
        response = next((r for r in original["responses"] if r.get("relativeFile") == entry.get("relative_file")), None)
        media = response.get("media", {}) if response else scoped.get("unreferenced_media_scoped_probes", {}).get(entry.get("relative_file"), {})
        safe_ok = safe_ok and item.get("path") == entry.get("relative_file") and item.get("verified") is True and media.get("status") == "pass" and not media.get("issues")
    bad_responses = [r for r in original["responses"] if r.get("issues")]
    audit.check("PTS_recovery:original_failed_audit_preserved_and_14_safe_admitted", sha(original_path) == freeze.get("original_audit_sha256") == scoped.get("original_audit_sha256")
                and original.get("integrity_pass") is False and scoped.get("original_integrity_pass") is False and safe_ok
                and len(bad_responses) == 1 and bad_responses[0]["media"].get("issues") == ["Nonmonotonic video PTS"]
                and scoped.get("pending_bad_source", {}).get("sha256") == RECOVERY_SOURCE)
    return {"valid": all(r["passed"] for r in audit.checks[first_check:]), "freeze_sha256": sha(freeze_path), "controls_sha256": sha(controls_path),
            "code_fingerprint": RECOVERY_FINGERPRINT, "block": block, "runtime_trace_sha256": h.hexdigest(),
            "original_audit_remains_failed": original.get("integrity_pass") is False,
            "module_changes": changed, "original_decoded_frames": len(rows), "positive_presented_frames": len(retained)}


def audit_audio_recovery_proofs(audit, new_root):
    freeze_path = BASE / "audio-recovery-code-freeze.json"
    if not freeze_path.is_file():
        return None
    start = len(audit.checks);freeze = load(freeze_path);controls_path = BASE / "audio-recovery-controls.json";controls = load(controls_path)
    package = BASE / "frozen-code-audio-recovery/pilot_features";parent_package = BASE / "frozen-code-pts-recovery/pilot_features"
    files = {p.name: sha(p) for p in package.glob("*.py")};parents = {p.name: sha(p) for p in parent_package.glob("*.py")}
    changed = sorted(name for name in parents if files.get(name) != parents[name])
    audit.check("audio_recovery:exact_frozen_module_proof", set(files) == set(parents) and files == {r["path"]: r["sha256"] for r in freeze["files"]}
                and changed == freeze.get("changed_modules") == ["media.py", "pipeline.py"]
                and package_fingerprint(package) == freeze.get("code_fingerprint") == controls.get("audio_code_fingerprint") == AUDIO_RECOVERY_FINGERPRINT
                and freeze.get("base_visual_parent_fingerprint") == RECOVERY_FINGERPRINT)
    wrapper = WORKSPACE / "scripts/extract-0B-audio-recovery.py"
    audit.check("audio_recovery:wrapper_and_controls_bound", Path(freeze["wrapper_path"]).resolve() == wrapper.resolve() and sha(wrapper) == freeze["wrapper_sha256"]
                and Path(freeze["controls_file"]).resolve() == controls_path.resolve() and sha(controls_path) == freeze["controls_sha256"]
                and freeze.get("source_sha256") == controls.get("source_sha256") == RECOVERY_SOURCE and controls.get("status") == "passed")
    diagnosis = load(BASE / "P01-B480614D-audio-pts-diagnosis.json")
    native_path = BASE / "P01-B480614D-audio-native-pts.jsonl.gz";resampled_path = BASE / "P01-B480614D-audio-resampled-pts.jsonl.gz"
    audit.check("audio_recovery:independent_original_audio_traces", sha(native_path) == diagnosis["metadata_files"]["native"]["sha256"]
                and sha(resampled_path) == diagnosis["metadata_files"]["resampled"]["sha256"] and diagnosis["source_sha256"] == RECOVERY_SOURCE)
    native = list(read_rows(native_path));resampled = list(read_rows(resampled_path))
    ns = [[b["input_frame_index"], b["pts"], a["pts"]+a["samples"]] for a,b in zip(native,native[1:]) if b["source_t"] < a["source_end"]-1/48000]
    rs = [[b["resampled_index"], b["start_sample_index"], a["end_sample_index"]] for a,b in zip(resampled,resampled[1:]) if b["start_sample_index"] < a["end_sample_index"]-1]
    intervals = [(Fraction(a,48000),Fraction(b,48000)) for _,a,b in ns]+[(Fraction(a,16000),Fraction(b,16000)) for _,a,b in rs]
    guards = union([[math.floor((a-Fraction(1,50))*16000), math.ceil((b+Fraction(1,50))*16000)] for a,b in intervals])
    guards = [[int(a),int(b)] for a,b in guards];size = max(r["end_sample_index"] for r in resampled)
    valid = [];cursor = 0
    for a,b in guards:
        if a>cursor:valid.append([cursor/16000,a/16000])
        cursor=max(cursor,b)
    if cursor<size:valid.append([cursor/16000,size/16000])
    proof = controls["proof"]
    expected = {"policy":"exact-source-overlapping-audio-PTS-quarantine-v1","source_sha256":RECOVERY_SOURCE,"sample_rate":16000,
        "native_audio_frames":len(native),"resampled_audio_frames":len(resampled),"native_overlap_signatures":ns,"resampled_overlap_signatures":rs,
        "guard_seconds":.02,"invalid_sample_ranges":guards,"invalid_source_intervals":[[a/16000,b/16000] for a,b in guards],
        "valid_intervals":valid,"sample_count":size,"zero_padding_sample_count":sum(b-a for a,b in guards),
        "zero_padding_is_known_missing_not_observed_silence":True,"no_clock_shift":True,"no_concatenation":True,"no_source_bytes_changed":True,
        "original_audio_status":"unavailable","original_audio_error":"Overlapping/nonmonotonic decoded audio"}
    audit.check("audio_recovery:independent_exact_sample_mask", all(proof.get(k)==v for k,v in expected.items()) and guards == [[1796,2710],[4400,5184],[16728,17686]]
                and size == 2111144 and expected["zero_padding_sample_count"] == 2656 and controls.get("invalid_padding_excluded_from_valid_exposure") is True)
    waveform_path = BASE / "audio-recovery-independent-waveform.json"
    if not waveform_path.is_file():
        audit.pending.append("Independent actual waveform recovery control not ready")
        audit.check("audio_recovery:actual_waveform_control_ready", False)
    else:
        w = load(waveform_path)
        audit.check("audio_recovery:actual_waveform_and_unchanged_samples", w.get("status") == "pass" and all(w.get("checks",{}).values())
                    and w.get("source_sha256") == RECOVERY_SOURCE and w.get("audio_code_fingerprint") == AUDIO_RECOVERY_FINGERPRINT
                    and w.get("invalid_sample_ranges") == guards and w.get("guarded_samples") == 2656
                    and w.get("whole_original_chunks_after2s_compared") == controls.get("samples_after2s_bitwise_equal_to_original_resampled_chunks") == 2079077
                    and abs(w.get("first5s_valid_fraction",0)-.9668)<1e-10)
    parent = Path(freeze["original_failed_receipt"]);old = load(parent)
    audit.check("audio_recovery:failed_parent_preserved", sha(parent) == freeze["original_failed_receipt_sha256"] and sha(parent.parent/"derived_manifest.json") == freeze["original_failed_manifest_sha256"]
                and old.get("code_fingerprint") == RECOVERY_FINGERPRINT and old.get("suite_steps_finished") is False and old.get("audio",{}).get("status") == "unavailable"
                and sha(Path(new_root)/"P01/audit.json") == freeze["original_export_audit_sha256"])
    return {"valid":all(c["passed"] for c in audit.checks[start:]),"code_fingerprint":AUDIO_RECOVERY_FINGERPRINT,"block":proof,
            "freeze_sha256":sha(freeze_path),"controls_sha256":sha(controls_path),"parent_receipt":str(parent.resolve()),
            "parent_receipt_sha256":sha(parent),"parent_manifest_sha256":sha(parent.parent/"derived_manifest.json"),
            "guarded_sample_count":2656,"first5s_valid_fraction":exposure(valid,0,5)/5}


def audit_audio_reuse_receipt(audit, receipt, directory, sealed):
    source = receipt.get("source",{}).get("sha256");reuse = receipt.get("raw_visual_reuse",{});audio = receipt.get("audio",{})
    proof = AUDIO_RECOVERY_PROOF or {};parent = Path(proof.get("parent_receipt","/missing"));ledger = reuse.get("copied_raw_files",[])
    audit.check(source+":audio_recovery_blocks_sealed", proof.get("valid") is True and source == RECOVERY_SOURCE
                and receipt.get("audio_timestamp_recovery") == audio.get("metadata",{}).get("audio_timestamp_recovery") == proof.get("block")
                and "audio_timestamp_recovery.json" in sealed and load(directory/"audio_timestamp_recovery.json") == proof.get("block")
                and "raw_visual_reuse.json" in sealed and load(directory/"raw_visual_reuse.json") == reuse
                and receipt.get("quality",{}).get("audio_timestamp_recovery") == proof.get("block")
                and receipt.get("quality",{}).get("raw_visual_reuse") == reuse and audio.get("valid_intervals") == proof.get("block",{}).get("valid_intervals"))
    audit.check(source+":audio_only_parent_chain", reuse.get("policy") == "sealed-exact-source-visual-copy-audio-only-recovery-v1"
                and reuse.get("source_sha256") == source and reuse.get("parent_receipt_sha256") == proof.get("parent_receipt_sha256")
                and reuse.get("parent_manifest_sha256") == proof.get("parent_manifest_sha256") and reuse.get("parent_code_fingerprint") == RECOVERY_FINGERPRINT
                and reuse.get("parent_original_suite_steps_finished") is False and reuse.get("parent_original_audio_status") == "unavailable"
                and reuse.get("visual_and_openface_nn_rerun") is False and load(directory/"reused_visual_parent_receipt.json") == load(parent))
    expected = {"visual/visual_metadata.json","visual/visual_samples.jsonl.gz","openface/openface.metadata.json","openface/openface.samples.jsonl.gz"}
    audit.check(source+":exact_four_NN_files_copied_bitwise", len(ledger) == 4 and {r["relative_file"] for r in ledger} == expected and all(
        sha(parent.parent/r["relative_file"]) == r["source_sha256"] == r["copied_sha256"] == sha(directory/r["relative_file"])
        and (directory/r["relative_file"]).stat().st_size == r["bytes"] for r in ledger))


def boundary_word_profile(words, regions, valid):
    """Recount language-boundary drops from source times, without raw text."""
    selected = sorted(regions)
    spans = union([[max(a, x), min(b, y)] for a, b in valid for x, y in selected if min(b, y) > max(a, x)])
    previous = -math.inf
    dropped = []
    retained = 0
    for index, word in enumerate(words):
        a, b = word.get("start"), word.get("end")
        if not finite(a) or not finite(b) or a < 0 or b <= a or a < previous-1e-6:
            raise ValueError("malformed_or_nonmonotonic_timed_word")
        previous = a
        midpoint = (a+b)/2
        owner = next((r for r in selected if r[0] <= midpoint < r[1]), None)
        span = next((r for r in spans if r[0] <= midpoint < r[1]), None)
        if owner is None or span is None:
            continue
        if a < max(owner[0], span[0])-1e-6 or b > min(owner[1], span[1])+1e-6:
            dropped.append({"word_index": index, "start": a, "end": b})
        else:
            retained += 1
    return {"boundary_word_count": len(dropped), "retained_timed_words": retained, "boundary_words": dropped}


def partial_candidate(receipt, files, directory):
    """Recognize narrowly documented timing/selected-region exceptions.

    This permits qualified saved measurements; it never relabels original
    extraction completion and does not grant permission for other failures.
    Combined outputs must additionally carry their own explicit admission.
    """
    audio = receipt.get("audio", {})
    statuses = receipt.get("quality", {}).get("component_statuses", {})
    permitted_partial = {"language", "research", "all_content.language"}
    reasons = []
    components = {name: receipt.get(name, {}) for name in ("visual", "openface", "audio", "visual_events", "openface_summaries", "acoustics", "language", "research")}
    components.update({"all_content." + name: receipt.get("all_content", {}).get(name, {}) for name in ("visual_events", "openface_summaries", "acoustics", "language")})
    if statuses != {name: component.get("status") for name, component in components.items()}:
        reasons.append("quality_statuses_do_not_match_actual_components")
    if any(receipt.get(name, {}).get("status") not in GOOD for name in ("visual", "openface", "audio")):
        reasons.append("raw_visual_or_audio_engine_failed")
    if audio.get("status") != "complete" or any(audio.get(k) != "complete" for k in ("vad_status", "pitch_status")):
        reasons.append("raw_audio_or_physical_channels_not_complete")
    if receipt.get("extractors_completed") is not True:
        reasons.append("raw_extractors_not_complete")
    short_asr = audio.get("asr_status") == "insufficient_speech"
    allowed_incomplete = {"language": "unavailable", "all_content.language": "unavailable", "research": "partial"} if short_asr else {name: "partial" for name in permitted_partial}
    if not statuses or any(status not in GOOD and allowed_incomplete.get(name) != status for name, status in statuses.items()):
        reasons.append("other_requested_component_failure")
    if not any(status == "partial" for status in statuses.values()):
        reasons.append("no_partial_derivation_declared")
    expected_research = {"research_visual", "research_speech", "research_activity"}
    research_components = receipt.get("research", {}).get("components", {})
    if set(research_components) != expected_research or any(
            component.get("status") not in (GOOD | {"partial"} if name == "research_speech" else GOOD)
            for name, component in research_components.items()):
        reasons.append("unrelated_or_missing_research_component")
    for component in (receipt.get("language", {}), receipt.get("all_content", {}).get("language", {})):
        if not short_asr and component.get("metadata", {}).get("source_asr_status") != audio.get("asr_status"):
            reasons.append("language_not_bound_to_source_ASR_status")
    counts = {}
    input_rows = {}
    for name in ("words_file", "untimed_words_file", "transcript_segments_file"):
        value = audio.get(name)
        path = Path(value) if isinstance(value, str) else None
        try:
            relative = path.resolve().relative_to(Path(directory).resolve()).as_posix() if path else None
            if not path or relative not in files or path.is_symlink():
                raise ValueError("input_not_sealed_inside_parent")
            records = list(read_rows(path))
            counts[name] = len(records)
            input_rows[name] = records
        except (ValueError, TypeError, OSError, AttributeError):
            reasons.append("untrusted_or_missing_" + name)
    policy = None
    boundary = None
    short_proof = None
    if audio.get("asr_status") == "complete_with_untimed_words":
        policy = "successful-raw-inference-with-untimed-ASR-v1"
    elif audio.get("asr_status") == "complete":
        policy = "successful-raw-inference-with-selected-region-word-boundary-v1"
        partial_names = sorted(k for k, v in statuses.items() if v == "partial")
        if partial_names != ["language"]:
            reasons.append("selected_boundary_exception_requires_only_selected_language_partial")
        if receipt.get("research", {}).get("status") not in GOOD or any(x.get("status") not in GOOD for x in research_components.values()):
            reasons.append("selected_boundary_exception_requires_complete_full_source_research")
        if counts.get("untimed_words_file") != 0:
            reasons.append("selected_boundary_exception_has_unresolved_words")
        metadata = receipt.get("language", {}).get("metadata", {})
        full = receipt.get("all_content", {}).get("language", {})
        full_metadata = full.get("metadata", {})
        if metadata.get("response_regions") != receipt.get("regions"):
            reasons.append("selected_language_regions_differ_from_admission")
        try:
            if "media.json" not in files:
                raise ValueError("source_duration_not_sealed")
            duration = load(Path(directory) / "media.json")["container_duration_seconds"]
            if not finite(duration) or duration <= 0:
                raise ValueError("invalid_source_duration")
            boundary = boundary_word_profile(input_rows["words_file"], receipt["regions"], audio.get("valid_intervals", []))
            full_boundary = boundary_word_profile(input_rows["words_file"], [[0., duration]], audio.get("valid_intervals", []))
            if (boundary["boundary_word_count"] <= 0 or metadata.get("boundary_ambiguous_word_count") != boundary["boundary_word_count"]
                    or metadata.get("timed_word_count") != boundary["retained_timed_words"]):
                reasons.append("selected_boundary_metadata_count_not_reproduced")
            if (full.get("status") not in GOOD or full_metadata.get("boundary_ambiguous_word_count") != 0
                    or full_boundary["boundary_word_count"] != 0 or full_metadata.get("timed_word_count") != full_boundary["retained_timed_words"]
                    or full_metadata.get("response_regions") != [[0., duration]]):
                reasons.append("full_source_language_not_independently_complete")
        except (ValueError, OSError, KeyError, TypeError):
            reasons.append("selected_boundary_recount_unavailable")
    elif short_asr:
        policy = "successful-raw-inference-with-no-full-window-v1"
        if {name: status for name, status in statuses.items() if status not in GOOD} != {"language": "unavailable", "all_content.language": "unavailable", "research": "partial"}:
            reasons.append("no_full_window_exception_has_other_incomplete_components")
        if research_components.get("research_speech", {}).get("status") != "partial":
            reasons.append("no_full_window_exception_requires_declared_missing_ASR")
        try:
            if "media.json" not in files:
                raise ValueError("duration_not_sealed")
            duration = load(Path(directory) / "media.json")["container_duration_seconds"]
            speech_seconds = sum(exposure(audio.get("speech_intervals", []), a, b) for a, b in union(audio.get("valid_intervals", [])))
            if not finite(duration) or not 0 < duration < 5 or speech_seconds >= .5:
                raise ValueError("source_is_not_below_duration_and_speech_thresholds")
            if any(counts.get(name) != 0 for name in ("words_file", "untimed_words_file", "transcript_segments_file")):
                raise ValueError("ASR_artifacts_are_not_all_empty")
            if receipt.get("window_count") != 0 or receipt.get("research", {}).get("window_count") != 0:
                raise ValueError("raw_declares_nonempty_window_grid")
            paths = [Path(directory) / "windows.jsonl.gz", Path(receipt["research"]["windows_file"])]
            paths += [Path(component["windows_file"]) for component in research_components.values()]
            for path in paths:
                relative = path.resolve().relative_to(Path(directory).resolve()).as_posix()
                if relative not in files or list(read_rows(path)):
                    raise ValueError("unsealed_or_nonempty_window_grid")
            short_proof = {"duration_seconds": duration, "speech_union_seconds": speech_seconds,
                           "raw_full_window_count": 0, "all_ASR_artifacts_empty": True, "no_window_or_target_created": True}
        except (ValueError, OSError, TypeError, KeyError):
            reasons.append("no_full_window_proof_not_reproduced")
    else:
        reasons.append("no_recognized_successful_raw_partial_policy")
    return {"eligible_known_timing_partial": not reasons, "reasons": reasons, "policy": policy,
            "selected_region_boundary_word_count": boundary["boundary_word_count"] if boundary else None,
            "selected_boundary_word_profile": boundary,
            "no_full_window_proof": short_proof,
            "original_suite_steps_finished": receipt.get("suite_steps_finished"),
            "original_component_statuses": statuses, "original_ASR_status": audio.get("asr_status"), "sealed_input_rows": counts}


def audit_native_research(audit, receipt, prefix):
    """Check each real window now, even before a combined export is available."""
    research = receipt.get("research")
    if not research:
        audit.check(prefix + ":required_native_research", False)
        return
    audit.check(prefix + ":required_native_research", bool(research.get("components")) and research.get("source_sha256") == receipt.get("source", {}).get("sha256"))
    audio = receipt.get("audio", {})
    mask = asr_uncertainty(audio)
    native = list(read_rows(research["windows_file"]))
    speech_rows = {key(r): r for r in read_rows(research["components"]["research_speech"]["windows_file"])}
    family_map = research.get("metadata", {}).get("feature_families", {})
    problems = Counter()
    basic_vad = {"silent_pause_count", "silent_pause_rate_per_valid_minute", "silent_pause_fraction",
                 "silent_pause_duration_median_s", "silent_pause_duration_p90_s",
                 "first_vocalization_from_region_start_s", "matched_prompt_to_vocalization_s"}
    blocked = {"substantive_answer_onset_s", "self_directed_talk_count"}
    for row in native:
        for field, value in row.get("features", {}).items():
            qualified = row.get("qualification", {}).get(field)
            vf = row.get("valid_fraction", {}).get(field)
            if type(qualified) is not bool:
                problems["missing_boolean_qualification"] += 1
            if value is None:
                if not row.get("missing_reasons", {}).get(field):
                    problems["null_without_missing_reason"] += 1
                continue
            if not finite(value) or qualified is not True:
                problems["numeric_without_valid_qualification"] += 1
            if not finite(vf) or vf < .8-1e-6 or vf > 1+1e-6:
                problems["numeric_below_80percent_channel_exposure"] += 1
            if family_map.get(field) in BLOCKED_FAMILIES:
                problems["blocked_family_numeric"] += 1
            if field.startswith("research_speech."):
                name = field.split(".", 1)[1]
                if exposure(audio.get("valid_intervals", []), row["start"], row["end"]) < .8*(row["end"]-row["start"])-1e-6:
                    problems["numeric_without_source_audio_exposure"] += 1
                acoustic = name.startswith(("f0_", "speech_rms_"))
                if name in basic_vad or acoustic:
                    if audio.get("vad_status") != "complete":
                        problems["numeric_without_complete_vad"] += 1
                elif name not in blocked and (mask["global_mask"] or exposure(mask["intervals"], row["start"], row["end"]) > 0):
                    problems["numeric_without_complete_timed_asr"] += 1
                if acoustic:
                    opportunities = speech_rows.get(key(row), {}).get("opportunities", {})
                    if opportunities.get("acoustic_track_s", 0) < .8*(row["end"]-row["start"])-1e-6:
                        problems["numeric_without_acoustic_track_exposure"] += 1
                    if name.startswith("f0_") and opportunities.get("speech_voiced_s", 0) < .5-1e-6:
                        problems["numeric_pitch_without_voiced_opportunity"] += 1
            if field.startswith("research_visual.relative_gaze_") and ("_during_" in field or "_to_next_vad_" in field):
                if audio.get("vad_status") != "complete":
                    problems["coordination_without_complete_vad"] += 1
    audit.check(prefix + ":native_research_numeric_prerequisites", not problems, dict(problems))
    audit.check(prefix + ":native_research_window_schema", len(native) == research.get("window_count") and all(set(r.get("features", {})) == set(family_map) for r in native))


def audit_timing_safe_research(audit, root, record, parent):
    """Verify final recomputation excludes the quarantine and its histories."""
    digest = parent.get("source", {}).get("sha256", record.get("source_sha256", "missing-source"))
    if digest != RECOVERY_SOURCE:
        audit.check(digest + ":no_timing_recovery_on_other_record", record.get("source_timing_recovery") is None)
        return None
    block = parent.get("source_timing_recovery")
    audit.check(digest + ":timing_recovery_bound_to_final_record", RECOVERY_PROOF and RECOVERY_PROOF.get("valid") and record.get("source_timing_recovery") == block == RECOVERY_PROOF["block"])
    research = load(record["research_receipt"])
    visual = research["components"]["research_visual"];metadata = visual.get("metadata", {})
    safe = metadata.get("source_timing_recovery", {})
    audit.check(digest + ":visual_reference_recomputation_scope", metadata.get("source_scope") == "source_timing_quarantine_recomputed_from_saved_neural_outputs"
                and safe.get("usable_visual_regions") == [[5., record["duration_seconds"]]] and safe.get("event_and_motion_references_recomputed") is True
                and all(safe.get(k) == v for k, v in block.items()))
    observed = {}
    for name, proof in metadata.get("source_artifacts", {}).items():
        path = Path(proof["path"])
        audit.check(digest + ":safe_visual_artifact_proof:" + name, "timing_safe_visual_events" in path.parts
                    and path.is_file() and sha(path) == proof.get("sha256"))
        data = list(read_rows(path))
        if name in {"tracks_file", "gaze_tracks_file"}:
            audit.check(digest + ":no_quarantined_track_history:" + name, bool(data) and all(r["t"] >= 5-1e-7 for r in data))
            speed_name = "head_angular_speed_deg_s" if name == "tracks_file" else "gaze_angular_speed_deg_s"
            audit.check(digest + ":first_safe_motion_has_no_previous_sample:" + name, not data or data[0].get("features", {}).get(speed_name) is None)
        if name == "events_file":
            audit.check(digest + ":no_quarantined_event_history", all(r.get("start", r.get("t", -1)) >= 5-1e-7 for r in data))
        observed[name] = len(data)
    audit.check(digest + ":all_timing_safe_visual_channels_recorded", set(metadata.get("source_artifacts", {})) == {"tracks_file", "gaze_tracks_file", "events_file"})
    aggregate = Path(root) / "events.jsonl.gz"
    if aggregate.is_file():
        events = [r for r in read_rows(aggregate) if r.get("source_sha256") == digest and r.get("component") == "research_visual"]
        audit.check(digest + ":no_quarantined_visual_event_in_final_dataset", all(r.get("start", r.get("t", -1)) >= 5-1e-7 for r in events))
    return {"source_sha256": digest, "masked_visual_windows": [[0, 5]], "usable_visual_regions": safe.get("usable_visual_regions"),
            "history_recomputed": safe.get("event_and_motion_references_recomputed"), "safe_artifact_rows": observed}


def audit_receipt(audit, path, args, sources, frozen_fp, *, new=False):
    path = Path(path).resolve()
    receipt = load(path)
    prefix = receipt.get("source", {}).get("sha256", path.parent.name)
    files = audit.seal(path.parent, args.verify_derived)
    required = ["media.json", "qa/quality_report.json", "visual_result.json", "openface_result.json", "audio_result.json"]
    audit.check(prefix + ":required_sealed_bindings", all(name in files for name in required))
    qa = load(path.parent / "qa/quality_report.json")
    media = load(path.parent / "media.json")
    audit.check(prefix + ":source_qa_binding", qa.get("source") == receipt.get("source") and qa.get("export_reference") == receipt.get("export_reference"))
    for component in ("visual", "openface", "audio", "visual_events", "acoustics", "language", "all_content"):
        relative = component + "_result.json"
        audit.check(prefix + ":sealed_" + component, relative in files and load(path.parent / relative) == receipt.get(component))
    ref = receipt.get("export_reference", receipt.get("response_context", {}))
    context = receipt.get("response_context", {})
    source = receipt.get("source", {})
    reports = receipt.get("participant_reports", [])
    partial = partial_candidate(receipt, files, path.parent) if receipt.get("suite_steps_finished") is not True else None
    known_partial = bool(partial and partial["eligible_known_timing_partial"])
    if known_partial:
        audit.check(prefix + ":partial_sealed_quality_binding", {k: v for k, v in qa.items() if k != "export_reference"} == receipt.get("quality"))
        audit.check(prefix + ":partial_sealed_research_binding", "research/research_result.json" in files
                    and load(path.parent / "research/research_result.json") == receipt.get("research"))
    report_hash = hashlib.sha256(json.dumps(reports, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    audit.check(prefix + ":reports_hash_binding", context.get("participant_reports_sha256") == report_hash)
    for name in ("extractors_completed", "implementation_unchanged_during_run", "source_unchanged_during_extraction"):
        audit.check(prefix + ":" + name, receipt.get(name) is True)
    audit.check(prefix + ":raw_completion_or_explicitly_masked_ASR_timing_partial", receipt.get("suite_steps_finished") is True or known_partial, partial)
    audit.check(prefix + ":no_accuracy_claim", receipt.get("measurement_accuracy_verified") is False and qa.get("measurement_accuracy_verified") is False)
    statuses = qa.get("component_statuses", {})
    audit.check(prefix + ":requested_components_completed_or_known_timing_partial", (bool(statuses) and all(x in GOOD for x in statuses.values()) and qa.get("all_requested_engines_executed") is True)
                or (known_partial and qa.get("all_requested_engines_executed") is False), statuses)
    if new:
        config = receipt.get("configuration", {})
        recovery = receipt.get("source_timing_recovery")
        expected_fingerprint = frozen_fp
        if source.get("sha256") == RECOVERY_SOURCE and RECOVERY_PROOF and RECOVERY_PROOF.get("valid"):
            expected_fingerprint = AUDIO_RECOVERY_FINGERPRINT if AUDIO_RECOVERY_PROOF and AUDIO_RECOVERY_PROOF.get("valid") else RECOVERY_FINGERPRINT
        expected_requested = {"visual", "openface", "audio", "visual_events", "openface_summaries", "acoustics", "language", "research",
                              "all_content.visual_events", "all_content.openface_summaries", "all_content.acoustics", "all_content.language"}
        audit.check(prefix + ":requested_component_schema", set(statuses) == expected_requested and set(qa.get("requested_components", [])) == expected_requested)
        audit.check(prefix + ":frozen_profile", receipt.get("profile") == "research" and receipt.get("code_fingerprint") == expected_fingerprint
                    and config.get("visual_stride") == 1 and config.get("max_seconds") is None and config.get("asr") is True)
        audit.check(prefix + ":requested_audio_subcomponents_complete_or_known_timing_partial", known_partial or all(receipt.get("audio", {}).get(name) == "complete" for name in ("vad_status", "pitch_status", "asr_status")),
                    {name: receipt.get("audio", {}).get(name) for name in ("vad_status", "pitch_status", "asr_status")})
        skipped = qa.get("not_requested_components", {})
        audit.check(prefix + ":optional_engines_not_failure", all(x in skipped for x in ("ez", "gesture_tracks", "gestures")) and "ez" not in statuses)
        external = sources.get(source.get("sha256"))
        audit.check(prefix + ":external_source_hash_binding", bool(external) and external.get("admissible_source_scope") is True and external["verified"] is True
                    and external["size_bytes"] == source.get("size_bytes") and external["participant_id"] == ref.get("participant_id")
                    and external["path"] == ref.get("relative_file"))
        if external and external.get("media"):
            audit.check(prefix + ":external_decode_equality", external["media"].get("decoded") == media.get("decoded"))
        if source.get("sha256") == RECOVERY_SOURCE:
            block_ok = bool(RECOVERY_PROOF and RECOVERY_PROOF.get("valid") and recovery == RECOVERY_PROOF["block"])
            audit.check(prefix + ":sealed_source_specific_timing_recovery", block_ok and "source_timing_recovery.json" in files
                        and load(path.parent / "source_timing_recovery.json") == recovery and qa.get("source_timing_recovery") == recovery
                        and media.get("source_timing_recovery") == recovery and media.get("processing_admissible") is True
                        and media.get("status") == "fail" and media.get("issues") == ["Nonmonotonic video PTS"])
            if receipt.get("code_fingerprint") == AUDIO_RECOVERY_FINGERPRINT:
                audit_audio_reuse_receipt(audit, receipt, path.parent, files)
        else:
            audit.check(prefix + ":recovery_never_applied_to_other_source", recovery is None and receipt.get("code_fingerprint") not in {RECOVERY_FINGERPRINT,AUDIO_RECOVERY_FINGERPRINT}
                        and receipt.get("audio_timestamp_recovery") is None and receipt.get("raw_visual_reuse") is None)
    streams = [s for s in media.get("streams", []) if s.get("type") == "video"]
    video_count = media.get("decoded", {}).get(str(streams[0]["index"]), {}).get("frames") if streams else None
    visual = receipt.get("visual", {}).get("metadata", {})
    recovery_count = source.get("sha256") == RECOVERY_SOURCE and RECOVERY_PROOF and RECOVERY_PROOF.get("valid")
    expected_processed = video_count-1 if recovery_count and type(video_count) is int else video_count
    audit.check(prefix + ":every_presentable_video_frame_processed", type(video_count) is int and expected_processed == visual.get("frames_processed")
                and visual.get("stride") == 1 and visual.get("max_seconds") is None)
    duration = media.get("container_duration_seconds")
    audit.check(prefix + ":full_source_scope", receipt.get("scope") == "full_clip" and finite(duration) and duration > 0)
    for r in reports:
        audit.check(prefix + ":report_interval:" + str(r.get("id")), finite(r.get("start")) and finite(r.get("end")) and 0 <= r["start"] < r["end"] <= duration + .001)
    if new:
        audit_native_research(audit, receipt, prefix)
    audit.receipts.append({"parent_receipt": str(path), "parent_receipt_sha256": sha(path), "source_sha256": source.get("sha256"),
        "participant_id": ref.get("participant_id"), "response_id": ref.get("response_id"), "role": ref.get("role", "unreferenced"),
        "question_id": ref.get("question_id"), "profile": receipt.get("profile"), "assigned_condition": context.get("assigned_condition"),
        "duration_seconds": duration,
        "assignment_source": context.get("assignment_source"), "video_frames": video_count, "requested_component_statuses": statuses,
        "not_requested_components": qa.get("not_requested_components", {}), "reports": len(reports),
        "original_export_integrity_pass": sources.get(source.get("sha256"), {}).get("integrity_pass") if new else None,
        "source_timing_recovery": receipt.get("source_timing_recovery"),
        "raw_partial_derivation": partial,
        "uncertain_reports": sum(r.get("isUncertain") is True or r.get("labelID") == "uncertain" for r in reports),
        "report_labels": dict(Counter(r.get("labelID") for r in reports)), "code_fingerprint": receipt.get("code_fingerprint")})
    return receipt


def audit_features(audit, root, receipts):
    rows_path = root / "all_source_windows.jsonl.gz"
    if not rows_path.is_file() or not (root / "run.json").is_file():
        audit.pending.append("Combined research run/all-source feature export is not complete")
        return None
    run = load(root / "run.json")
    rows = list(read_rows(rows_path))
    dictionary = load(root / "feature_dictionary.json")
    families = dictionary["feature_families"]
    definitions = dictionary.get("feature_definitions", {})
    audit.check("combined:frozen_18_schema_preserved", set(FIXED_FEATURES) <= set(families))
    audit.check("combined:feature_dictionary_complete", set(families) == set(definitions))
    if FROZEN_SCHEMA is not None:
        audit.check("combined:registered_measurement_schema_only", set(families) == FROZEN_SCHEMA)
    keys = [(r["source_sha256"], *key(r)) for r in rows]
    recording_records = {x["source_sha256"]: x for x in run.get("recordings", [])}
    if AUDIO_RECOVERY_PROOF and AUDIO_RECOVERY_PROOF.get("valid"):
        failed_parent = Path(AUDIO_RECOVERY_PROOF["parent_receipt"]).resolve()
        exclusions = run.get("parent_dataset", {}).get("rejected_receipts", [])
        audit.check("audio_recovery:failed_parent_explicitly_excluded_not_canonical", any(
            Path(r.get("receipt", "/missing")).resolve() == failed_parent and bool(r.get("reason")) for r in exclusions)
            and RECOVERY_SOURCE in recording_records and Path(recording_records[RECOVERY_SOURCE]["parent_receipt"]).resolve() != failed_parent)
        exclusions_path = Path(root) / "input_exclusions.json"
        audit.check("audio_recovery:exclusion_receipt_preserved", exclusions_path.is_file() and load(exclusions_path) == exclusions)
    audit.check("combined:complete", run.get("status") == "complete")
    audit.check("combined:unique_window_keys", len(keys) == len(set(keys)))
    audit.check("combined:all_source_origin_grid", all(finite(r.get("start")) and finite(r.get("end")) and r["start"] >= 0 and abs(r["start"] % 5) < 1e-6 and abs(r["end"] - r["start"] - 5) < 1e-6 for r in rows))
    audit.check("combined:expected_people", {r.get("participant_id") for r in rows} == EXPECTED_PEOPLE)
    audit.check("combined:expected_sources", len(recording_records) == len(run.get("recordings", [])) == EXPECTED_SOURCE_COUNT)
    audit.check("combined:expected_interview_sources", sum(receipts.get(digest, {}).get("export_reference", {}).get("role") == "interview" for digest in recording_records) == EXPECTED_INTERVIEW_SOURCE_COUNT)
    audit.check("combined:window_sources_are_retained_recordings", {r["source_sha256"] for r in rows} <= set(recording_records))
    source_people = defaultdict(set)
    for r in rows:
        source_people[r["source_sha256"]].add(r.get("participant_id"))
    audit.check("combined:source_person_disjoint", all(len(p) == 1 for p in source_people.values()))
    audit.check("combined:target_unknown", all(r.get("target") is None for r in rows))
    issues = Counter()
    sample_issues = []
    stats = defaultdict(lambda: Counter())
    values = defaultdict(set)
    by_source = defaultdict(list)
    asr_masks = {digest: asr_uncertainty(parent.get("audio", {})) for digest, parent in receipts.items()}
    for r in rows:
        by_source[r["source_sha256"]].append(r)
        source = receipts.get(r["source_sha256"])
        if source is None:
            issues["missing_parent_source"] += 1
            continue
        reference = source.get("export_reference", source.get("response_context", {}))
        if any(r.get(name) != reference.get(name) for name in ("participant_id", "response_id", "question_id", "role")):
            issues["row_metadata_not_bound_to_parent_source"] += 1
        expected_fields = set(families)
        if any(set(r.get(name, {})) != expected_fields for name in ("features", "qualification", "valid_fraction")):
            issues["row_schema_differs_from_dictionary"] += 1
        audio = source.get("audio", {})
        valid_audio = exposure(audio.get("valid_intervals", []), r["start"], r["end"])/(r["end"]-r["start"])
        features = r.get("features", {})
        for field, value in features.items():
            s = stats[(r.get("participant_id"), field)]
            s["total"] += 1
            if r.get("role") == "interview":
                s["interview_total"] += 1
            q = r.get("qualification", {}).get(field)
            vf = r.get("valid_fraction", {}).get(field)
            problems = []
            if type(q) is not bool:
                problems.append("qualification_not_boolean")
            if q:
                s["qualified"] += 1
            if value is not None:
                s["observed"] += 1
                s["interview_observed"] += r.get("role") == "interview"
                if finite(value):
                    values[(r.get("participant_id"), field)].add(value)
                else:
                    problems.append("nonnumeric_or_nonfinite_predictor")
                if q is not True:
                    problems.append("numeric_without_qualification")
                if not finite(vf) or not -.000001 <= vf <= 1.000001:
                    problems.append("numeric_invalid_exposure")
                elif vf < .8 - 1e-6:
                    problems.append("numeric_below_declared_80percent_exposure")
                if field.startswith("research_speech.") and valid_audio < .8 - 1e-6:
                    problems.append("numeric_without_80percent_source_audio")
                if field.startswith("research_speech."):
                    name = field.split(".", 1)[1]
                    needs_asr = name not in ASR_FREE_SPEECH and not name.startswith(("f0_", "speech_rms_"))
                    mask = asr_masks[r["source_sha256"]]
                    if needs_asr and (mask["global_mask"] or exposure(mask["intervals"], r["start"], r["end"]) > 0):
                        problems.append("numeric_ASR_value_inside_independent_uncertainty_mask")
                if families.get(field) in BLOCKED_FAMILIES:
                    problems.append("blocked_family_has_numeric_value")
                if (field.endswith("_fraction") or field.endswith("_occupancy")) and not -1e-6 <= value <= 1.000001:
                    problems.append("fraction_outside_unit_interval")
                if field.endswith("_count") and (value < 0 or abs(value-round(value)) > 1e-6):
                    problems.append("event_count_not_nonnegative_integer")
            elif not r.get("missing_reasons", {}).get(field):
                problems.append("null_without_missing_reason")
            if q is False and not r.get("qualification_reasons", {}).get(field):
                problems.append("unqualified_without_reason")
            if r["source_sha256"] == RECOVERY_SOURCE and r["start"] < 5 and r["end"] > 0 and field.startswith("research_visual."):
                if value is not None or q is not False:
                    problems.append("visual_evidence_inside_source_timestamp_quarantine")
            if field not in families or field not in definitions:
                problems.append("missing_feature_definition_or_family")
            if not (field.startswith("research_visual.") or field.startswith("research_speech.") or field.startswith("research_activity.")):
                problems.append("unregistered_predictor_namespace")
            for problem in problems:
                issues[problem] += 1
                if len(sample_issues) < 30:
                    sample_issues.append({"problem": problem, "source_sha256": r["source_sha256"], "start": r["start"], "feature": field})
    audit.check("combined:numeric_cells_match_prerequisites", not issues, {"counts": dict(issues), "examples": sample_issues})
    audit.check("combined:recording_count", len(recording_records) == EXPECTED_SOURCE_COUNT)
    zero_grid = []
    timing_safe = []
    independently_audited = {r["source_sha256"]: r for r in audit.receipts}
    for digest, record in recording_records.items():
        rr = by_source.get(digest, [])
        receipt_path = Path(record.get("parent_receipt", "/missing"))
        audit.check(digest + ":research_parent_checksum", receipt_path.is_file() and sha(receipt_path) == record.get("parent_receipt_sha256"))
        audit.check(digest + ":research_declared_full_grid_count", record.get("full_five_second_windows") == len(rr))
        duration = independently_audited.get(digest, {}).get("duration_seconds")
        audit.check(digest + ":research_duration_matches_sealed_source", finite(duration) and record.get("duration_seconds") == duration)
        expected_windows = math.floor((duration+1e-9)/5) if finite(duration) and duration > 0 else -1
        audit.check(digest + ":research_exact_all_source_grid", [key(r) for r in rr] == [(float(i*5), float((i+1)*5)) for i in range(max(0, expected_windows))])
        if expected_windows == 0:
            zero_grid.append({"source_sha256": digest, "duration_seconds": duration,
                              "role": receipts.get(digest, {}).get("export_reference", {}).get("role"), "generated_windows": len(rr)})
            audit.check(digest + ":zero_grid_retained_without_fabricated_measurements", not rr and record.get("status") == "not_applicable_no_full_windows"
                        and record.get("empty_window_grid") is True and record.get("unmodeled_source_intervals") == [[0., duration]])
        parent = receipts.get(digest, {})
        timing_result = audit_timing_safe_research(audit, root, record, parent)
        if timing_result:
            timing_safe.append(timing_result)
        if parent.get("suite_steps_finished") is not True:
            statuses = parent.get("quality", {}).get("component_statuses", {})
            raw_partial = next((x["raw_partial_derivation"] for x in audit.receipts if x["source_sha256"] == digest), {}) or {}
            expected_admission = {"policy": raw_partial.get("policy"),
                "original_suite_steps_finished": False,
                "original_partial_components": sorted(k for k, v in statuses.items() if v == "partial"),
                "raw_engines_completed": True, "source_asr_status": parent.get("audio", {}).get("asr_status"),
                "original_flags_and_artifacts_unchanged": True}
            if raw_partial.get("policy") == "successful-raw-inference-with-selected-region-word-boundary-v1":
                expected_admission["selected_region_boundary_word_count"] = raw_partial.get("selected_region_boundary_word_count")
                expected_admission["selected_region_boundary_count_independently_recomputed"] = True
                expected_admission["full_source_research_was_complete"] = True
            if raw_partial.get("policy") == "successful-raw-inference-with-no-full-window-v1":
                proof = raw_partial.get("no_full_window_proof", {})
                expected_admission.update({"original_partial_components": sorted(k for k, v in statuses.items() if v not in GOOD),
                    "asr_executed": False, "sealed_duration_seconds": proof.get("duration_seconds"),
                    "detected_speech_seconds": proof.get("speech_union_seconds"), "empty_window_grid": True})
                audit.check(digest + ":short_source_derivation_remains_partial", record.get("derivation_status") == "partial")
            admission = record.get("partial_admission", {})
            audit.check(digest + ":partial_reuse_explicit_admission", run.get("partial_derivation_reuse_enabled") is True
                        and run.get("parent_dataset", {}).get("research_partial_derivation_reuse") is True
                        and record.get("parent_suite_steps_finished") is False and isinstance(admission, dict)
                        and all(admission.get(k) == v for k, v in expected_admission.items())
                        and bool(admission.get("measurement_policy")))
    family_status = []
    for person in sorted(EXPECTED_PEOPLE):
        for i in range(1, 19):
            family = f"FE{i:02d}"
            fields = [field for field, value in families.items() if value == family]
            seen = [stats[(person, field)] for field in fields]
            observed = [field for field in fields if stats[(person, field)]["interview_observed"]]
            variable = [field for field in fields if len(values[(person, field)]) > 1]
            family_status.append({"participant_id": person, "family_id": family,
                "status": "blocked_current_capture" if family in BLOCKED_FAMILIES else "partial_proxy_or_descriptor" if observed else "implemented_no_observed_interview_measurement",
                "schema_fields": len(fields), "observed_interview_fields": len(observed), "variable_all_source_fields": len(variable),
                "numeric_interview_cells": sum(x["interview_observed"] for x in seen),
                "direct_target_state_validation": False})
    core_stats = []
    for person in sorted(EXPECTED_PEOPLE):
        rr = [r for r in rows if r.get("participant_id") == person and r.get("role") == "interview"]
        fields = [{"feature": f, "observed": sum(finite(r["features"].get(f)) for r in rr), "total": len(rr),
                   "qualified": sum(r["qualification"].get(f) is True for r in rr)} for f in FIXED_FEATURES]
        core_stats.append({"participant_id": person, "interview_all_source_windows": len(rr),
            "frozen_18_joint_complete": sum(all(finite(r["features"].get(f)) for f in FIXED_FEATURES) for r in rr), "fields": fields})
    return {"run_file": str(root / "run.json"), "run_sha256": sha(root / "run.json"),
        "counts": {"all_source_windows": len(rows), "interview_all_source_windows": sum(r.get("role") == "interview" for r in rows),
                   "selected_interview_windows": sum(r.get("role") == "interview" and r.get("analysis_selected") is True for r in rows),
                   "participants": len({r.get("participant_id") for r in rows}), "sources": len(recording_records),
                   "sources_with_windows": len(by_source), "interview_sources": sum(receipts.get(d, {}).get("export_reference", {}).get("role") == "interview" for d in recording_records),
                   "interview_sources_with_windows": len({r["source_sha256"] for r in rows if r.get("role") == "interview"}), "features": len(families)},
        "zero_full_window_sources": zero_grid,
        "source_timing_visual_quarantine": timing_safe,
        "frozen_18_by_participant": core_stats, "family_status_by_participant": family_status,
        "feature_cell_issues": dict(issues)}


def audit_zero_window_model_rows(audit, model_root, zero_sources):
    """A retained short source may have metadata, never a fabricated ML cell."""
    root = Path(model_root)
    if not (root / "run.json").is_file():
        audit.pending.append("Requested zero-window model audit awaits completed model artifacts")
        return {"status": "pending"}
    forbidden = {r["source_sha256"] for r in zero_sources}
    paths = ("labels/temporal_all_source_windows.jsonl.gz", "labels/temporal_training_windows.jsonl.gz",
             "stage1/oof_probabilities.jsonl.gz", "stage1/final_model_probabilities.jsonl.gz")
    checked = {}
    for name in paths:
        path = root / name
        audit.check("zero_grid:model_file_present:" + name, path.is_file())
        rows = list(read_rows(path)) if path.is_file() else []
        bad = sum(row.get("source_sha256") in forbidden for row in rows)
        checked[name] = {"total_rows": len(rows), "forbidden_short_source_rows": bad}
        audit.check("zero_grid:no_target_or_prediction_rows:" + name, bad == 0)
        if name.startswith("labels/") and RECOVERY_PROOF and RECOVERY_PROOF.get("valid"):
            masked = [r for r in rows if r.get("source_sha256") == RECOVERY_SOURCE and r.get("start", 5) < 5 and r.get("end", 0) > 0]
            audit.check("timing_quarantine:no_numeric_visual_model_input:" + name, len(masked) == 1 and all(
                value is None for r in masked for field, value in r.get("features", {}).items() if field.startswith("research_visual.")))
    sources_path = root / "labels/sources_recordings.json"
    sequences_path = root / "recording_probability_sequences.jsonl.gz"
    audit.check("zero_grid:source_metadata_and_sequences_present", sources_path.is_file() and sequences_path.is_file())
    sources = load(sources_path) if sources_path.is_file() else []
    sequences = list(read_rows(sequences_path)) if sequences_path.is_file() else []
    for item in zero_sources:
        digest = item["source_sha256"]
        matched = [s for s in sources if s.get("source_sha256") == digest]
        trajectory = [r for r in sequences if r.get("source_sha256") == digest]
        audit.check(digest + ":short_source_metadata_retained", len(matched) == 1)
        audit.check(digest + ":short_source_sequence_empty", all(r.get("windows") == [] for r in trajectory)
                    and (len(trajectory) == 1 if item.get("role") == "interview" else len(trajectory) <= 1))
    nested_path = root / "stage2_nested_stage1_inputs.json"
    if nested_path.is_file():
        nested = load(nested_path)
        audit.check("zero_grid:nested_short_source_sequences_empty", all(
            r.get("windows") == [] for recordings in nested.values() for r in recordings if r.get("source_sha256") in forbidden))
    return {"status": "checked", "zero_window_source_count": len(forbidden), "row_artifacts": checked,
            "timing_quarantine_model_inputs_checked": bool(RECOVERY_PROOF and RECOVERY_PROOF.get("valid")),
            "policy": "Source reference metadata retained; no synthetic window, target, probability, or short tail extension"}


def main():
    global EXPECTED_PEOPLE, EXPECTED_SOURCE_COUNT, EXPECTED_INTERVIEW_SOURCE_COUNT, FROZEN_SCHEMA, RECOVERY_PROOF, AUDIO_RECOVERY_PROOF
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=WORKSPACE / ".local-data/results/cohort-seven-person-features-2026-12-07")
    parser.add_argument("--new-root", type=Path, default=WORKSPACE / ".local-data/results/new-cohort-2026-12-07")
    parser.add_argument("--old-research-root", type=Path, default=WORKSPACE / ".local-data/results/literature-features-2026-12-07")
    parser.add_argument("--model-root", type=Path, help="Additionally ensure zero-window sources have no target/prediction rows")
    parser.add_argument("--verify-derived", action="store_true", help="Rehash all sealed derived artifacts, never original media")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--out", type=Path, default=BASE / "combined-independent-QA.json")
    args = parser.parse_args()
    audit = Audit()
    inventory = load(BASE / "inventory.json")
    EXPECTED_PEOPLE = {x["participant_id"] for x in inventory["participant_groups"]}
    EXPECTED_SOURCE_COUNT = inventory["counts"]["unique_latest_media_files"]
    EXPECTED_INTERVIEW_SOURCE_COUNT = inventory["counts"]["unique_latest_roles"]["interview"]
    audit.check("inventory:requested_seven_person_cohort_contract", EXPECTED_PEOPLE == REQUESTED_PEOPLE
                and EXPECTED_SOURCE_COUNT == 105 and EXPECTED_INTERVIEW_SOURCE_COUNT == 84
                and inventory["counts"]["conditions_by_unique_participant"] == {"unassisted": 4, "assisted": 3})
    FROZEN_SCHEMA = set(load(args.old_research_root / "feature_dictionary.json")["feature_families"])
    audit.check("inventory:no_duplicate_ID_or_declared_media", inventory["duplicate_checks"]["repeated_participant_uuid_groups"] == 0
                and not inventory["duplicate_checks"]["participant_code_reused_across_uuids"]
                and not inventory["duplicate_checks"]["declared_media_sha_reused_across_participant_uuids"])
    snapshot = load(BASE / "frozen-code/snapshot.json")
    module_errors = [name for name, expected in snapshot["module_sha256"].items() if sha(BASE / "frozen-code/pilot_features" / name) != expected]
    audit.check("frozen_snapshot_module_hashes", not module_errors, module_errors)
    RECOVERY_PROOF = audit_recovery_proofs(audit, args.new_root)
    AUDIO_RECOVERY_PROOF = audit_audio_recovery_proofs(audit, args.new_root)
    sources = source_audits(args.new_root)
    audit.check("external_source_scopes_verified_with_original_failure_preserved", bool(sources) and all(x["admissible_source_scope"] is True and x["verified"] is True for x in sources.values()))
    expected_new_sources = EXPECTED_SOURCE_COUNT - len(load(args.old_research_root / "run.json").get("recordings", []))
    if len(sources) != expected_new_sources:
        audit.pending.append(f"Full-file source audits available for {len(sources)}/{expected_new_sources} new sources")
    combined_run = args.root / "run.json"
    if combined_run.is_file():
        listed = [Path(x["parent_receipt"]) for x in load(combined_run).get("recordings", [])]
    else:
        old_run = load(args.old_research_root / "run.json")
        listed = [Path(x["parent_receipt"]) for x in old_run.get("recordings", [])]
        listed += list(args.new_root.rglob("extraction.json"))
    canonical = {}
    for path in listed:
        try:
            data = load(path)
            digest = data["source"]["sha256"]
            old = canonical.get(digest)
            if old is None or data.get("completed_utc", "") > load(old).get("completed_utc", ""):
                canonical[digest] = path
        except Exception as exc:
            audit.check(str(path) + ":read_receipt", False, str(exc))
    anchor_path = BASE / "raw-receipt-anchors.json"
    if anchor_path.is_file():
        anchors = load(anchor_path).get("receipts", {})
    else:
        previous = BASE / "combined-progress-QA.json"
        anchors = {x["parent_receipt"]: x["parent_receipt_sha256"] for x in load(previous).get("receipts", [])} if previous.is_file() else {}
    for digest, path in canonical.items():
        name = str(path.resolve())
        current = sha(path)
        audit.check(digest + ":receipt_unchanged_since_first_independent_observation", name not in anchors or anchors[name] == current)
        anchors.setdefault(name, current)
    anchor_path.write_text(json.dumps({"policy": "Pin raw receipt SHA256 at first independent observation; never replace an existing anchor",
                                      "updated_utc": datetime.now(timezone.utc).isoformat(), "receipts": anchors}, indent=2) + "\n")
    receipts = {}
    for digest, path in sorted(canonical.items()):
        try:
            data = load(path)
            person = data.get("export_reference", data.get("response_context", {})).get("participant_id")
            receipts[digest] = audit_receipt(audit, path, args, sources, snapshot["code_fingerprint"], new=person != DEVELOPMENT_PERSON)
        except Exception as exc:
            audit.check(str(path) + ":audit_exception", False, type(exc).__name__ + ": " + str(exc))
    new_complete = sum(x["participant_id"] != DEVELOPMENT_PERSON for x in audit.receipts)
    if new_complete != expected_new_sources:
        audit.pending.append(f"Only {new_complete}/{expected_new_sources} newly extracted canonical sources complete")
    research = audit_features(audit, args.root, receipts)
    zero_window_models = audit_zero_window_model_rows(audit, args.model_root, research["zero_full_window_sources"]) if research and args.model_root else None
    people = {r["participant_id"] for r in audit.receipts}
    roles = Counter(r["role"] for r in audit.receipts)
    if new_complete == expected_new_sources:
        audit.check("cohort_expected_unique_export_people", people == EXPECTED_PEOPLE)
        audit.check("cohort_expected_source_roles", len(audit.receipts) == EXPECTED_SOURCE_COUNT and roles["interview"] == EXPECTED_INTERVIEW_SOURCE_COUNT)
    failed = [x for x in audit.checks if not x["passed"]]
    result = {"status": "FAIL" if failed else "pending" if audit.pending else "pass", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Saved sealed artifacts, source-audit binding and independent field qualification checks; no neural inference, source media rehash or media decode",
        "full_derived_hash_verification": args.verify_derived, "script_sha256": sha(__file__),
        "frozen_extraction_code_fingerprint": snapshot["code_fingerprint"], "checks_total": len(audit.checks),
        "source_timing_recovery_independent_proof": RECOVERY_PROOF,
        "source_audio_recovery_independent_proof": AUDIO_RECOVERY_PROOF,
        "independent_raw_receipt_anchors_file": str(anchor_path), "independent_raw_receipt_anchors_sha256": sha(anchor_path),
        "checks_passed": len(audit.checks)-len(failed), "failed_checks": failed, "pending": audit.pending,
        "canonical_sources_checked": len(audit.receipts), "new_sources_completed": new_complete,
        "participant_count": len(people), "source_roles": dict(roles), "assigned_conditions": dict(Counter(r["assigned_condition"] for r in audit.receipts)),
        "receipts": audit.receipts, "research_features": research,
        "zero_window_model_rows": zero_window_models,
        "label_semantics": {"multiple_simultaneous_labels_retained": True, "gaps": "unknown", "uncertain_only": "excluded from substantive-known denominator",
            "nonreported_label_zero": "conditional occupancy within substantive reported time, not psychological absence",
            "fixed_label_support": inventory.get("interview_label_support"),
            "custom_label_support": inventory.get("custom_interview_label_support"),
            "stage2_condition_support": inventory["counts"]["conditions_by_unique_participant"],
            "assignment_not_inferred_from_labels": True,
            "custom_labels_not_predictors": True},
        "limitations": ["Export UUID uniqueness does not by itself verify biological-person independence.",
            "Measurement execution and qualification do not establish detector accuracy or psychological ground truth.",
            "Old development participant is not an untouched test; participant-held-out model validation is audited separately by audit_ml.py.",
            "Default mode rehashes sealed JSON only and checks other derived file sizes; --verify-derived rehashes all sealed derived artifacts."]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "checks_total", "checks_passed", "canonical_sources_checked", "new_sources_completed", "participant_count", "source_roles", "pending", "failed_checks")}, indent=2))
    raise SystemExit(1 if failed or (args.require_complete and audit.pending) else 0)


if __name__ == "__main__":
    main()
