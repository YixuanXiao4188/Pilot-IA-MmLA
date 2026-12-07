"""Resumable extraction with isolated recording workers and parent-owned receipts."""
from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import hashlib
import json
from pathlib import Path
import re
from uuid import uuid4

from .common import code_fingerprint, read_jsonl, seal_artifacts, sha256, verify_artifacts, write_json, write_jsonl
from .exports import ExportSource, audit_export
from .pipeline import extract_clip
from .intervals import normalize_regions

MEDIA_SUFFIXES = {".mov", ".mp4", ".m4v", ".mkv", ".avi", ".webm", ".wav", ".aiff", ".m4a", ".mp3"}


def discover(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Input must not be a symbolic link")
    if path.is_file():
        if path.suffix.lower() not in MEDIA_SUFFIXES | {".zip"}:
            raise ValueError("Input is not a supported recording or study export")
        return [path.resolve()]
    if not path.is_dir():
        raise FileNotFoundError(path)
    if (path / "manifest.json").is_file():
        return [path.resolve()]
    roots = sorted({item.parent.resolve() for item in path.rglob("manifest.json") if not item.is_symlink() and not item.parent.is_symlink()})
    sources = list(roots)
    for item in sorted(path.rglob("*")):
        if item.is_symlink() or not item.is_file() or any(part.startswith(".") for part in item.relative_to(path).parts):
            continue
        resolved = item.resolve()
        if any(root == resolved or root in resolved.parents for root in roots):
            continue
        if item.suffix.lower() in MEDIA_SUFFIXES | {".zip"}:
            sources.append(resolved)
    return sorted(set(sources))


def _cached(path, digest, profile, *, whisper_model="small.en", context=None, regions=None, reviewed=False):
    if not path.is_file():
        return None
    try:
        receipt = json.loads(path.read_text())
        if not isinstance(receipt, dict):
            return None
        if (receipt.get("suite_version") != "interview-video-suite-v2" or receipt.get("profile") != profile
                or receipt.get("source", {}).get("sha256") != digest or not receipt.get("suite_steps_finished")):
            return None
        if profile == "research" and receipt.get("scope") != "full_clip":
            return None
        if receipt.get("code_fingerprint") != code_fingerprint():
            return None
        config = receipt.get("configuration", {})
        expected = {"profile": profile, "whisper_model": whisper_model, "asr": True, "max_seconds": None, "visual_stride": 1,
                    "explicit_regions": normalize_regions(regions) if regions is not None else None,
                    "regions_reviewed": reviewed, "context": context or {}}
        if config != expected:
            return None
        expanded = receipt.get("expanded", {})
        if not isinstance(expanded, dict) or not (path.parent / "windows.jsonl.gz").is_file():
            return None
        if not all(expanded.get(key) and Path(expanded[key]).is_file() for key in ("windows_file", "csv_file", "events_file")):
            return None
        if not verify_artifacts(path.parent):
            return None
        return receipt
    except (ValueError, OSError, AttributeError, TypeError):
        return None


def _latest_cache(directory, digest, profile, **kwargs):
    candidates = sorted(Path(directory).rglob("extraction.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True) if Path(directory).is_dir() else []
    for path in candidates:
        receipt = _cached(path, digest, profile, **kwargs)
        if receipt is not None:
            return path, receipt
    return None, None


def _extract_recording(job):
    """Picklable isolated worker; never writes the shared batch/dataset files."""
    destination = Path(job["destination"])
    reference, region = job["reference"], job["region"]
    print(f"Starting recording {reference['response_id']} ({reference['role']})", flush=True)
    with ExportSource(job["source_path"]) as source:
        with source.media_path(job["name"], Path(job["output_dir"]) / ".media-cache") as media:
            result = extract_clip(media, destination, job["model_dir"], profile=job["profile"],
                                  regions=region.get("regions"), reviewed=region.get("reviewed") is True,
                                  context=job["context"], whisper_model=job["whisper_model"])
            if result["source"]["sha256"] != job["expected"]:
                raise ValueError("Extracted media differs from verified manifest")
            result["export_reference"] = reference
            result["participant_reports"] = job["response"].get("annotations", [])
            result["source"]["path"] = job["name"]
            write_json(destination / "extraction.json", result)
            quality = result.get("quality", {})
            quality["source"] = result["source"]
            quality["export_reference"] = reference
            write_json(destination / "qa" / "quality_report.json", quality)
            catalog_path = destination / "expanded" / "catalog.json"
            if catalog_path.is_file():
                inventory = json.loads(catalog_path.read_text())
                for family in inventory.get("families", []):
                    if family.get("component") == "study":
                        family["runtime_status"] = "complete"
                write_json(catalog_path, inventory)
            seal_artifacts(destination)
    print(f"Finished recording {reference['response_id']}: {result.get('suite_steps_finished')}", flush=True)
    return {"response_id": reference["response_id"], "receipt": str((destination / "extraction.json").resolve()),
            "role": reference.get("role"), "resumed": False, "extractors_completed": result["extractors_completed"],
            "suite_steps_finished": result.get("suite_steps_finished"), "window_count": result["window_count"]}


def process_export(source_path, output_dir, model_dir, *, profile="full", roles="all", resume=False,
                   whisper_model="small.en", regions=None, include_unreferenced=True, workers=1):
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 4:
        raise ValueError("workers must be an integer from 1 to 4")
    source_path, output_dir = Path(source_path), Path(output_dir)
    audit = audit_export(source_path, output_dir, decode=True)
    write_json(output_dir / "audit.json", audit)
    if not audit["integrity_pass"]:
        raise ValueError("Export integrity/media checks failed; see audit.json. Other source exports can still be processed.")
    records = regions or {}
    results, failures, jobs = [], [], []
    with ExportSource(source_path) as source:
        session = source.json("session.json")
        manifest = source.json("manifest.json")
        questions = {q.get("id"): q for q in session.get("bank", {}).get("questions", [])}
        annotations = []
        for response in session.get("responses", []):
            for annotation in response.get("annotations", []):
                annotations.append({**annotation, "participant_id": audit["participant_id"], "response_id": response.get("id"),
                                    "role": response.get("role"), "relative_file": response.get("relativeFile"),
                                    "evidence_kind": "participant_retrospective_report"})
        write_jsonl(output_dir / "participant_reports.jsonl.gz", annotations)
        write_json(output_dir / "study_context.json", {"participant_id": audit["participant_id"], "assignment": session.get("assignment"),
                                                       "bank": session.get("bank"), "annotation_protocol": session.get("annotationProtocolVersion"),
                                                       "predictor_policy": "Study context and participant reports are reference metadata, never automatic predictors."})
        entries = [dict(row) for row in session.get("responses", []) if roles == "all" or row.get("role") == "interview"]
        completed = {row.get("relativeFile") for row in session.get("responses", [])}
        if include_unreferenced and roles == "all":
            interrupted = {row.get("relativeFile") for row in session.get("interruptedRecordings", [])}
            if session.get("activeRecording"):
                interrupted.add(session["activeRecording"].get("relativeFile"))
            for name in sorted(source.names - completed):
                if Path(name).suffix.lower() in MEDIA_SUFFIXES:
                    entries.append({"id": "unreferenced-" + hashlib.sha256(name.encode()).hexdigest()[:16], "relativeFile": name,
                                    "role": "interrupted" if name in interrupted else "unreferenced", "questionID": None})
        for response in entries:
            identifier = str(response.get("id", ""))
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", identifier):
                failures.append({"response_id": identifier, "error": "Invalid response identifier"})
                continue
            name, destination = response["relativeFile"], output_dir / "clips" / identifier
            reference = {"archive": str(source_path.resolve()), "relative_file": name,
                         "participant_id": audit["participant_id"], "response_id": identifier,
                         "question_id": response.get("questionID"), "role": response.get("role"),
                         "eligible_main_interview": response.get("role") == "interview"}
            expected = manifest["files"][name]["sha256"]
            question = questions.get(response.get("questionID"), {})
            context = {**reference, "prompt": question.get("prompt", ""), "follow_up": question.get("followUp"),
                       "annotation_count": len(response.get("annotations", [])), "participant_annotations_are_predictors": False,
                       "participant_reports_sha256": hashlib.sha256(json.dumps(response.get("annotations", []), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
                       "assigned_condition": session.get("assignment", {}).get("condition"),
                       "assignment_source": session.get("assignment", {}).get("source")}
            region = records.get(identifier, {})
            cached_path, cached = _latest_cache(destination, expected, profile, whisper_model=whisper_model, context=context,
                                               regions=region.get("regions"), reviewed=region.get("reviewed") is True) if resume else (None, None)
            if cached:
                results.append({"response_id": identifier, "receipt": str(cached_path.resolve()), "resumed": True,
                                "role": response.get("role"), "extractors_completed": cached["extractors_completed"], "suite_steps_finished": True})
                continue
            if (destination / "extraction.json").exists():
                if resume:
                    destination = destination / "attempts" / uuid4().hex
                else:
                    failures.append({"response_id": identifier, "error": "Existing receipt is preserved. Use --resume for a separate versioned retry."})
                    continue
            jobs.append({"source_path": str(source_path.resolve()), "output_dir": str(output_dir.resolve()),
                         "destination": str(destination.resolve()), "model_dir": str(Path(model_dir).resolve()),
                         "name": name, "reference": reference, "response": response, "expected": expected,
                         "context": context, "region": region, "profile": profile, "whisper_model": whisper_model})
    # Each process owns one clip directory and its temporary media. Only this
    # parent writes batch progress, so retries and shared archives cannot race.
    def accept(job, completed=None, error=None):
        if error is None:
            results.append(completed)
        else:
            failures.append({"response_id": job["reference"]["response_id"], "relative_file": job["name"],
                             "error": f"{type(error).__name__}: {error}"})
        write_json(output_dir / "batch.progress.json", {"participant_id": audit["participant_id"], "workers": workers,
                                                        "clips": results, "failures": failures})
    jobs.sort(key=lambda job: -(job["response"].get("duration") or 0))
    if workers == 1:
        for job in jobs:
            try:
                accept(job, _extract_recording(job))
            except Exception as exc:
                accept(job, error=exc)
    elif jobs:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(_extract_recording, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    accept(job, future.result())
                except Exception as exc:
                    accept(job, error=exc)
    completed = bool(results) and not failures and all(r.get("extractors_completed") and r.get("suite_steps_finished") for r in results)
    result = {"status": "complete" if completed else "partial", "participant_id": audit["participant_id"],
              "source": str(source_path.resolve()), "profile": profile, "roles": roles, "workers": workers, "clips": results, "failures": failures,
              "measurement_accuracy_verified": False}
    write_json(output_dir / "batch.json", result)
    return result


def collect_dataset(output_roots, destination, *, research_reuse=False):
    """Collect primary and expanded tables; labels remain unknown until supplied."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows, events, seen, seen_events, duplicates = [], [], set(), set(), []
    receipts = sorted({p.resolve() for root in output_roots for p in Path(root).rglob("extraction.json")})
    by_source, duplicate_receipts, rejected_receipts = {}, [], []
    for receipt in receipts:
        try:
            result = json.loads(receipt.read_text())
        except (ValueError, OSError) as exc:
            rejected_receipts.append({"receipt": str(receipt), "reason": f"Malformed receipt: {type(exc).__name__}"})
            continue
        if not isinstance(result, dict) or result.get("suite_version") != "interview-video-suite-v2":
            rejected_receipts.append({"receipt": str(receipt), "reason": "Unsupported or malformed receipt"})
            continue
        digest = result.get("source", {}).get("sha256")
        if not digest:
            rejected_receipts.append({"receipt": str(receipt), "reason": "Missing source digest"})
            continue
        expanded = result.get("expanded", {})
        required = ("windows_file", "csv_file", "events_file")
        if (not (receipt.parent / "windows.jsonl.gz").is_file() or not isinstance(expanded, dict)
                or not all(expanded.get(key) and Path(expanded[key]).is_file() for key in required)
                or not verify_artifacts(receipt.parent)):
            rejected_receipts.append({"receipt": str(receipt), "reason": "Missing or changed derived artifacts; excluded before canonical selection"})
            continue
        if research_reuse:
            from .research_pipeline import validate_saved_receipt
            try:
                validate_saved_receipt(receipt, verify_seal=False, allow_partial_derivations=True)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                rejected_receipts.append({"receipt": str(receipt), "reason": "Research reuse rejected: " + str(exc)})
                continue
        rank = (result.get("code_fingerprint") == code_fingerprint(), {"full": 2, "research": 1, "core": 0}.get(result.get("profile"), -1),
                bool(result.get("suite_steps_finished")), result.get("completed_utc", ""), receipt.stat().st_mtime_ns, str(receipt))
        candidate = (rank, receipt, result)
        if digest not in by_source or rank > by_source[digest][0]:
            if digest in by_source:
                duplicate_receipts.append(by_source[digest])
            by_source[digest] = candidate
        else:
            duplicate_receipts.append(candidate)
    for _, receipt, result in duplicate_receipts:
        primary = receipt.parent / "windows.jsonl.gz"
        if primary.is_file():
            for window in read_jsonl(primary):
                duplicates.append({"source_sha256": result["source"]["sha256"], "start": window["start"], "end": window["end"],
                                   "receipt": str(receipt), "reason": "superseded_whole_source_receipt_not_blended"})
    for _, receipt, result in sorted(by_source.values(), key=lambda item: str(item[1])):
        primary = receipt.parent / "windows.jsonl.gz"
        if not primary.is_file():
            continue
        reference = result.get("export_reference", result.get("response_context", {}))
        digest = result["source"]["sha256"]
        expanded_path = result.get("expanded", {}).get("windows_file")
        expanded = {(round(r["start"], 6), round(r["end"], 6)): r for r in read_jsonl(expanded_path)} if expanded_path and Path(expanded_path).is_file() else {}
        for window in read_jsonl(primary):
            key = (digest, round(window["start"], 6), round(window["end"], 6))
            if key in seen:
                duplicates.append({"source_sha256": digest, "start": window["start"], "end": window["end"], "receipt": str(receipt)})
                continue
            seen.add(key)
            complete = expanded.get(key[1:], {})
            rows.append({"participant_id": reference.get("participant_id"), "response_id": reference.get("response_id"),
                         "question_id": reference.get("question_id"), "role": reference.get("role", "standalone"),
                         "assigned_condition": result.get("response_context", {}).get("assigned_condition"),
                         "assignment_source": result.get("response_context", {}).get("assignment_source"),
                         "source_sha256": digest, "start": window["start"], "end": window["end"],
                         "extraction_complete": bool(result.get("extractors_completed") and result.get("suite_steps_finished")),
                         "features": window["features"], "expanded_features": complete.get("features", {}),
                         "contexts": complete.get("contexts", {}),
                         "participant_reports": [{"label_id": label.get("labelID"), "label_text": label.get("labelText"),
                                                   "is_uncertain": label.get("isUncertain"),
                                                   "overlap_seconds": max(0.0, min(window["end"], label["end"]) - max(window["start"], label["start"]))}
                                                  for label in result.get("participant_reports", [])
                                                  if min(window["end"], label["end"]) > max(window["start"], label["start"])],
                         "valid_fraction": complete.get("valid_fraction", window.get("valid_fraction", {})),
                         "missing_reasons": complete.get("missing_reasons", window.get("missing_reasons", {})),
                         "target": None, "assessable": False, "target_source": None,
                         "receipt": str(receipt)})
        path = result.get("expanded", {}).get("events_file")
        if path and Path(path).is_file():
            for event in read_jsonl(path):
                event_key = (digest, json.dumps(event, sort_keys=True, separators=(",", ":")))
                if event_key in seen_events:
                    continue
                seen_events.add(event_key)
                events.append({**event, "participant_id": reference.get("participant_id"), "response_id": reference.get("response_id"),
                               "role": reference.get("role", "standalone"), "source_sha256": digest})
    write_jsonl(destination / "dataset.jsonl.gz", rows)
    write_jsonl(destination / "events.jsonl.gz", events)
    fields = sorted({name for row in rows for name in row["expanded_features"]})
    from .expanded import flatten_contexts
    context_fields = sorted({name for row in rows for name in flatten_contexts(row["contexts"])})
    metadata_fields = ["participant_id", "response_id", "question_id", "role", "assigned_condition", "assignment_source", "source_sha256", "start", "end"]
    with (destination / "all_features.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_fields + context_fields + fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row[key] for key in metadata_fields}, **flatten_contexts(row["contexts"]), **row["expanded_features"]})
    result = {"status": "complete", "receipts": len(receipts), "canonical_source_receipts": len(by_source),
              "canonical_receipts": [str(path) for _, path, _result in sorted(by_source.values(), key=lambda item: str(item[1]))],
              "duplicate_receipts": [{"receipt": str(path), "source_sha256": result["source"]["sha256"]} for _, path, result in duplicate_receipts],
              "rejected_receipts": rejected_receipts,
              "research_partial_derivation_reuse": research_reuse,
              "canonical_selection": "Prefer current code, then full > research > core profile, completed engines and latest completion; use one entire receipt per source hash, never combine incompatible masks or event estimates.",
              "window_rows": len(rows), "expanded_numeric_columns": len(fields),
              "events": len(events), "duplicate_source_windows_excluded": duplicates,
              "dataset_file": str((destination / "dataset.jsonl.gz").resolve()), "csv_file": str((destination / "all_features.csv").resolve()),
              "label_policy": "Unknown targets stay unknown; reports, model scores and rule candidates are not silently promoted to independent labels.",
              "main_training_policy": "Filter role=interview, preserve participant groups, and use features (the primary whitelist), not all expanded columns."}
    write_json(destination / "dataset_manifest.json", result)
    return result


def run_sources(source_path, output_dir, model_dir, *, profile="full", roles="all", resume=False, whisper_model="small.en", workers=1):
    sources, output_dir = discover(source_path), Path(output_dir).resolve()
    source_path = Path(source_path).resolve()
    if source_path.is_dir() and (source_path == output_dir or source_path in output_dir.parents):
        raise ValueError("Run outputs must be outside the input collection")
    output_dir.mkdir(parents=True, exist_ok=True)
    results, failures, roots = [], [], []
    for source in sources:
        key = re.sub(r"[^A-Za-z0-9_-]", "_", source.stem)[:70] + "-" + hashlib.sha256(str(source).encode()).hexdigest()[:10]
        destination = output_dir / "sources" / key
        try:
            if source.is_dir() or source.suffix.lower() == ".zip":
                result = process_export(source, destination, model_dir, profile=profile, roles=roles, resume=resume, whisper_model=whisper_model, workers=workers)
            else:
                digest = sha256(source)
                cached_path, cached = _latest_cache(destination, digest, profile, whisper_model=whisper_model) if resume else (None, None)
                if cached:
                    result = cached
                else:
                    if (destination / "extraction.json").exists() and resume:
                        destination = destination / "attempts" / uuid4().hex
                    result = extract_clip(source, destination, model_dir, profile=profile, whisper_model=whisper_model)
            operation_status = result.get("status", "complete" if result.get("extractors_completed") and result.get("suite_steps_finished") else "partial")
            results.append({"source": str(source), "output": str(destination), "status": operation_status,
                            "failures": result.get("failures", [])})
            roots.append(destination)
        except Exception as exc:
            failures.append({"source": str(source), "error": f"{type(exc).__name__}: {exc}"})
        write_json(output_dir / "run.progress.json", {"sources": results, "failures": failures})
    dataset = collect_dataset(roots, output_dir / "dataset")
    result = {"status": "complete" if results and not failures and all(not row["failures"] and row["status"] == "complete" for row in results) else "partial",
              "source_count": len(sources), "sources": results, "failures": failures, "dataset": dataset,
              "profile": profile, "measurement_accuracy_verified": False}
    write_json(output_dir / "run.json", result)
    return result
