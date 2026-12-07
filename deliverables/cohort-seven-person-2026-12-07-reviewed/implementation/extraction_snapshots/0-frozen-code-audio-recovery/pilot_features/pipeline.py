"""Compose extractors; keep execution success distinct from scientific validity."""
from __future__ import annotations

import math
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from .common import code_fingerprint, seal_artifacts, sha256, versions, write_json, write_jsonl, verify_artifacts
from .media import probe_media, exact_pts_recovery, audio_timestamp_recovery
from .intervals import normalize_regions


def _run_component(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception as exc:
        return {"status": "failed", "samples_file": None,
                "metadata": {"error_type": type(exc).__name__, "error": str(exc)},
                "warnings": [f"Component failed: {type(exc).__name__}: {exc}"]}


def _reuse_known_visual_models(prior_path,output_dir,source_sha):
    prior_path=Path(prior_path).resolve();parent=prior_path.parent
    prior=json.loads(prior_path.read_text())
    if (source_sha!='f9de768c55008be3a9c16483044c6e2c62b2b6cc70700a7ab8731ed90c8b2ad2'
            or prior.get('source',{}).get('sha256')!=source_sha
            or prior.get('code_fingerprint')!='73b4282e8fe8680afbfc6d3d896087ea93538889802cf6c06044533888ee94ec'
            or not verify_artifacts(parent)):
        raise ValueError('Visual reuse requires the sealed, exact known source recovery parent')
    if prior['visual']['status']!='complete' or prior['openface']['status'] not in {'ok','complete'}:
        raise ValueError('No successful visual/OpenFace parent inference to reuse')
    def rebase(value):
        if isinstance(value,str) and value.startswith(str(parent)+'/'):return str(output_dir)+value[len(str(parent)):]
        if isinstance(value,dict):return {k:rebase(v) for k,v in value.items()}
        if isinstance(value,list):return [rebase(v) for v in value]
        return value
    files=[];components={}
    for name in ('visual','openface'):
        source_dir=parent/name;target=output_dir/name
        if target.exists():raise ValueError('Visual reuse destination must be new')
        for file in source_dir.rglob('*'):
            if file.is_symlink():raise ValueError('No linked raw visual artifacts may be reused')
        shutil.copytree(source_dir,target)
        for source in sorted(source_dir.rglob('*')):
            if source.is_file():
                relative=source.relative_to(parent);destination=output_dir/relative
                if sha256(source)!=sha256(destination):raise ValueError('Reused visual raw bytes differ')
                files.append({'relative_file':relative.as_posix(),'source_sha256':sha256(source),'copied_sha256':sha256(destination),'bytes':source.stat().st_size})
        components[name]=rebase(prior[name])
    shutil.copyfile(prior_path,output_dir/'reused_visual_parent_receipt.json')
    ledger={'policy':'sealed-exact-source-visual-copy-audio-only-recovery-v1','source_sha256':source_sha,
            'parent_receipt':str(prior_path),'parent_receipt_sha256':sha256(prior_path),
            'parent_manifest_sha256':sha256(parent/'derived_manifest.json'),
            'parent_code_fingerprint':prior['code_fingerprint'],'parent_original_suite_steps_finished':prior.get('suite_steps_finished'),
            'parent_original_audio_status':prior.get('audio',{}).get('status'),'visual_and_openface_nn_rerun':False,
            'copied_raw_files':files,'path_rebinding':'Component artifact pointers rebased into this attempt; raw file bytes and all model outputs preserved.'}
    write_json(output_dir/'raw_visual_reuse.json',ledger)
    return components,ledger


def extract_clip(media_path, output_dir, model_dir, *, regions=None, reviewed=False,
                 asr=True, whisper_model="small.en", max_seconds=None, visual_stride=1,
                 profile="full", context=None, make_contact_sheet=True,reuse_visual_receipt=None):
    from .audio import extract_audio
    from .visual import extract_visual
    from .openface import extract_openface
    from .features import build_windows
    if profile not in {"full", "research", "core"}:
        raise ValueError("profile must be full, research or core")
    if profile == "research" and (max_seconds is not None or type(visual_stride) is not int or visual_stride != 1 or asr is not True):
        raise ValueError("Research profile requires the whole source, every frame (visual_stride=1), and ASR; previews/no-ASR are not research-profile runs")
    media_path = Path(media_path)
    if media_path.is_symlink() or not media_path.is_file():
        raise ValueError("Expected a regular media file")
    media_path, output_dir, model_dir = media_path.resolve(), Path(output_dir).resolve(), Path(model_dir).resolve()
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "extraction.json").exists():
        raise FileExistsError("Output already contains an extraction receipt; choose a new output directory")
    started = time.monotonic()
    source_stat = media_path.stat()
    media = probe_media(media_path, full_decode=max_seconds is None)
    recovery = exact_pts_recovery(media_path,media) if profile == 'research' and max_seconds is None and visual_stride == 1 else None
    if recovery:
        media['processing_admissible'] = True
        media['source_timing_recovery'] = recovery
    write_json(output_dir / "media.json", media)
    missing_track_only = all(issue.startswith("Expected exactly one") and issue.endswith("found 0") for issue in media["issues"])
    if media["status"] != "pass" and not (media.get("streams") and missing_track_only) and not recovery:
        raise ValueError(f"Source media audit failed: {media['issues']}")
    clip_duration = media.get("container_duration_seconds")
    if max_seconds is not None:
        clip_duration = min(clip_duration, max_seconds) if clip_duration else max_seconds
    if not clip_duration or not math.isfinite(clip_duration) or clip_duration <= 0:
        raise ValueError("Source media has no finite duration")
    explicit_regions = regions is not None
    if regions is None:
        regions, reviewed = [[0.0, clip_duration]], False
    if not regions:
        raise ValueError("At least one positive-duration response region is required")
    for a, b in regions:
        if not all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b)) or a < 0 or b <= a or b > clip_duration + 1e-6:
            raise ValueError("Reviewed response regions must lie inside the processed source timeline")
    # The feature builder merges overlaps while preserving explicitly supplied
    # touching response boundaries. Do not union those boundaries away here.
    regions = normalize_regions(regions)
    implementation_hash = code_fingerprint()
    result = {
        "schema_version": 2, "suite_version": "interview-video-suite-v2", "profile": profile,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "code_fingerprint": implementation_hash,
        "configuration": {"profile": profile, "whisper_model": whisper_model, "asr": bool(asr), "max_seconds": max_seconds,
                          "visual_stride": visual_stride, "explicit_regions": regions if explicit_regions else None,
                          "regions_reviewed": bool(reviewed), "context": context or {}},
        "source": {"path": str(media_path), "sha256": sha256(media_path),
                                         "size_bytes": media_path.stat().st_size},
        "scope": "preview" if max_seconds is not None or visual_stride != 1 else "full_clip",
        "regions": regions, "regions_reviewed": bool(reviewed),
        "response_context": context or {}, "source_media_issues": media["issues"],
        "software": versions(["interview-pilot-features", "av", "numpy", "mediapipe", "onnxruntime", "praat-parselmouth", "faster-whisper", "openface-test", "torch", "torchvision", "timm"]),
        "measurement_accuracy_verified": False,
        "limitations": ["Inference execution does not establish measurement accuracy on participant footage.",
                        "Review prompts/background speech, clipping, head-angle signs, gaze errors, transcript errors, and event boundaries.",
                        "No exact application gaze, tool-use telemetry, private cognition, or automatic contact labels are inferred."],
    }
    if recovery:
        result['source_timing_recovery'] = recovery
        result['processing_admissible'] = True
        write_json(output_dir/'source_timing_recovery.json',recovery)
    reused=None
    if reuse_visual_receipt is not None:
        if not recovery or profile!='research':raise ValueError('Visual reuse is only allowed for the known recovery source')
        reused,ledger=_reuse_known_visual_models(reuse_visual_receipt,output_dir,result['source']['sha256'])
        result['raw_visual_reuse']=ledger
    write_json(output_dir / "extraction.started.json", result)
    if profile == "research":
        result["skipped_components"] = {name: "not_requested_by_research_profile" for name in ("gesture_tracks", "gestures", "ez")}
        result["profile_scope"] = "Complete literature-feature extraction from full-frame visual/OpenFace/audio and deterministic derivatives; unrelated gesture recognition and EZ engines are not requested."
    print("Reusing sealed visual landmarks..." if reused else "Extracting visual landmarks...", flush=True)
    result["visual"] = reused['visual'] if reused else _run_component(extract_visual, media_path, output_dir / "visual", model_dir / "mediapipe", max_seconds=max_seconds, stride=visual_stride)
    write_json(output_dir / "visual_result.json", result["visual"])
    print("Reusing sealed gaze and action-unit scores..." if reused else "Extracting gaze and action-unit scores...", flush=True)
    result["openface"] = reused['openface'] if reused else _run_component(extract_openface, media_path, output_dir / "openface", model_dir, max_seconds=max_seconds)
    write_json(output_dir / "openface_result.json", result["openface"])
    print("Extracting speech, pitch, amplitude, and draft transcript...", flush=True)
    result["audio"] = _run_component(extract_audio, media_path, output_dir / "audio", model_dir, asr=asr, whisper_model=whisper_model, max_seconds=max_seconds)
    if reused:
        block=audio_timestamp_recovery(media_path)
        result['audio_timestamp_recovery']=block
        result['audio']['metadata']['audio_timestamp_recovery']=block
        write_json(output_dir/'audio_timestamp_recovery.json',block)
    write_json(output_dir / "audio_result.json", result["audio"])
    if not explicit_regions:
        from .admission import select_regions
        result["admission"] = select_regions(result["audio"], clip_duration, context)
        regions = result["admission"]["regions"]
        result["regions"] = regions
        write_json(output_dir / "response_regions.json", result["admission"])
    else:
        result["admission"] = {"status": "complete", "selection": "supplied_source_time_regions", "regions": regions,
                               "independent_review": bool(reviewed), "automated": False}
    rows, feature_metadata = build_windows(result["visual"], result["audio"], result["openface"], regions,
                                           reviewed=reviewed, window_seconds=5.0)
    result["features"] = feature_metadata
    result["window_count"] = len(rows)
    feature_names = list(feature_metadata.get("primary_features", [])) + list(feature_metadata.get("coordination_features", []))
    if not feature_names and rows:
        feature_names = list(rows[0]["features"])
    result["feature_availability"] = {
        name: {"observed_windows": sum(r["features"].get(name) is not None for r in rows), "total_windows": len(rows)}
        for name in feature_names}
    write_jsonl(output_dir / "windows.jsonl.gz", rows)
    write_json(output_dir / "feature_dictionary.json", feature_metadata)
    components = {"primary": {"status": "complete", "windows_file": str((output_dir / "windows.jsonl.gz").resolve())}}
    if profile in {"full", "research"}:
        from .visual_events import derive_visual
        from .openface import derive_openface
        from .acoustic_features import derive_acoustics
        from .language_features import derive_language
        from .transcript_review import prepare_review
        print("Deriving eye, head, posture and hand events...", flush=True)
        result["visual_events"] = _run_component(derive_visual, result["visual"], result["openface"], output_dir / "visual_events", regions)
        if profile == "full":
            from .gestures import extract_gestures, summarize_gestures
            print("Recognizing hand gestures...", flush=True)
            result["gesture_tracks"] = _run_component(extract_gestures, media_path, output_dir / "gesture_tracks", model_dir, max_seconds=max_seconds)
            result["gestures"] = _run_component(summarize_gestures, result["gesture_tracks"], output_dir / "gestures", regions)
        result["openface_summaries"] = _run_component(derive_openface, result["openface"], output_dir / "openface_summaries", regions)
        print("Deriving extended acoustics and speech/language events...", flush=True)
        result["acoustics"] = _run_component(derive_acoustics, media_path, result["audio"], output_dir / "acoustics", regions, max_seconds=max_seconds)
        result["language"] = _run_component(derive_language, result["audio"], output_dir / "language", regions)
        if profile == "full":
            from .ez_mmla import extract_ez
            print("Extracting objects, colors, markers, pulse candidates and speech-model scores...", flush=True)
            result["ez"] = _run_component(extract_ez, media_path, output_dir / "ez", model_dir, max_seconds=max_seconds,
                                          visual_result=result["visual"], audio_result=result["audio"])
        result["transcript_review"] = _run_component(prepare_review, result["audio"], output_dir / "transcript_review")
        # Admission selects modeling windows, not which source behavior is
        # preserved. Retain native events/tracks during prompt and excluded time.
        native_regions = [[0.0, clip_duration]]
        derived_names = (("visual_events", "gestures", "openface_summaries", "acoustics", "language") if profile == "full"
                         else ("visual_events", "openface_summaries", "acoustics", "language"))
        if regions == native_regions:
            result["all_content"] = {name: result[name] for name in derived_names}
        else:
            print("Preserving whole-recording event and descriptive tracks...", flush=True)
            result["all_content"] = {
                "visual_events": _run_component(derive_visual, result["visual"], result["openface"], output_dir / "all_content" / "visual_events", native_regions),
                "openface_summaries": _run_component(derive_openface, result["openface"], output_dir / "all_content" / "openface", native_regions),
                "acoustics": _run_component(derive_acoustics, media_path, result["audio"], output_dir / "all_content" / "acoustics", native_regions, max_seconds=max_seconds),
                "language": _run_component(derive_language, result["audio"], output_dir / "all_content" / "language", native_regions),
            }
            if profile == "full":
                result["all_content"]["gestures"] = _run_component(summarize_gestures, result["gesture_tracks"], output_dir / "all_content" / "gestures", native_regions)
        result["all_content_scope"] = "Whole recording retained; response admission restricts modeling windows only."
        write_json(output_dir / "all_content_result.json", result["all_content"])
        component_names = (("visual_events", "gesture_tracks", "gestures", "openface_summaries", "acoustics", "language", "ez", "transcript_review") if profile == "full"
                           else ("visual_events", "openface_summaries", "acoustics", "language", "transcript_review"))
        for name in component_names:
            write_json(output_dir / f"{name}_result.json", result[name])
        descriptive_names = ("visual_events", "gestures", "acoustics", "language", "ez") if profile == "full" else ("visual_events", "acoustics", "language")
        components.update({name: result[name] for name in descriptive_names})
        components["openface"] = result["openface_summaries"]
        event_names = ("visual_events", "gestures", "acoustics", "language") if profile == "full" else ("visual_events", "acoustics", "language")
        for name in event_names:
            components[name] = {**components[name], "events_file": result["all_content"][name].get("events_file")}
    if profile in {"full", "research"}:
        from .research_pipeline import derive_research_features
        from .intervals import windows as source_windows
        print("Deriving literature-backed observational features and qualification masks...", flush=True)
        research_grid = [{"start": a, "end": b} for a, b in source_windows([[0.0, clip_duration]])]
        result["research"] = _run_component(derive_research_features, result, output_dir / "research",
                                            windows=research_grid, regions=[[0.0, clip_duration]])
        for name, component in result["research"].get("components", {}).items():
            components[name] = component
    from .expanded import assemble
    result["expanded"] = assemble(rows, components, output_dir / "expanded", source_id=result["source"]["sha256"][:16],
                                   source_sha256=result["source"]["sha256"], metadata=context, selected_regions=regions)
    result["extractors_completed"] = (result["visual"].get("status") == "complete" and
                                       result["openface"].get("status") in {"ok", "complete"} and
                                       result["audio"].get("status") == "complete")
    final_stat = media_path.stat()
    result["source_unchanged_during_extraction"] = (source_stat.st_size, source_stat.st_mtime_ns) == (final_stat.st_size, final_stat.st_mtime_ns)
    if not result["source_unchanged_during_extraction"]:
        result["extractors_completed"] = False
        result["limitations"].append("Source changed during processing. Discard this extraction and verify a stable export.")
    result["automatic_benchmark_inputs_reviewed"] = bool(reviewed) and bool(rows) and result["scope"] == "full_clip"
    from .quality import quality_report, contact_sheet
    result["quality"] = quality_report(result, output_dir / "qa")
    if result.get('audio_timestamp_recovery'):
        result['quality']['audio_timestamp_recovery']=result['audio_timestamp_recovery']
        result['quality']['raw_visual_reuse']=result['raw_visual_reuse']
    if recovery:
        result['quality']['source_timing_recovery'] = recovery
        result['quality']['processing_admissible'] = True
        result['quality']['original_media_status'] = media['status']
        result['quality']['original_media_issues'] = media['issues']
        write_json(output_dir/'qa'/'quality_report.json',result['quality'])
    if make_contact_sheet and any(s["type"] == "video" for s in media.get("streams", [])):
        result["contact_sheet"] = _run_component(contact_sheet, media_path, output_dir / "qa", clip_duration,
                                                 event_files=[value.get("events_file") for value in components.values()])
    result["attempts_finished"] = True
    requested_statuses = [result["visual"].get("status"), result["openface"].get("status"), result["audio"].get("status")]
    if profile in {"full", "research"}:
        requested_names = (("visual_events", "gesture_tracks", "gestures", "openface_summaries", "acoustics", "language", "ez") if profile == "full"
                           else ("visual_events", "openface_summaries", "acoustics", "language"))
        requested_statuses += [result[name].get("status") for name in requested_names]
        requested_statuses += [value.get("status") for value in result.get("all_content", {}).values()]
        requested_statuses.append(result["research"].get("status"))
    result["suite_steps_finished"] = all(status in {"complete", "ok"} for status in requested_statuses)
    result["implementation_unchanged_during_run"] = code_fingerprint() == implementation_hash
    if not result["implementation_unchanged_during_run"]:
        result["suite_steps_finished"] = False
        result["limitations"].append("Implementation changed during this run; regenerate with a stable code revision.")
    from .registry import catalog
    catalog_results = {**components, "visual": result["visual"], "audio": result["audio"], "openface": result["openface"],
                       "admission": result["admission"], "review": result.get("transcript_review", {}), "quality": result["quality"]}
    write_json(output_dir / "expanded" / "catalog.json", catalog(catalog_results))
    result["elapsed_seconds"] = time.monotonic() - started
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    result["derived_manifest_file"] = str((output_dir / "derived_manifest.json").resolve())
    seal_artifacts(output_dir)
    write_json(output_dir / "extraction.json", result)
    return result
