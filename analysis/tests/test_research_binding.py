"""Regression controls for saved-source reuse and the research integration join."""
import csv
import json
from pathlib import Path

import pytest

from pilot_features.common import read_jsonl, seal_artifacts, sha256, verify_artifacts, write_json, write_jsonl
from pilot_features.research_pipeline import (
    build_research_dataset, coverage_table, derive_research_features,
    select_ml_features, validate_saved_receipt,
)


def saved_clip(root, selected=((5, 10),), *, seconds=15):
    parent=root/"clip"
    parent.mkdir(parents=True)
    reference={"participant_id":"person-not-a-predictor","response_id":"response-context",
               "question_id":"question-context","role":"interview"}
    receipt={"suite_version":"interview-video-suite-v2","profile":"full","scope":"full_clip",
             "source":{"sha256":"a"*64,"path":"recordings/source.mov","size_bytes":123},
             "regions":[[a,b] for a,b in selected],"export_reference":reference,
             "response_context":{**reference,"assigned_condition":"not-a-predictor"},
             "extractors_completed":True,"suite_steps_finished":True,
             "implementation_unchanged_during_run":True,"source_unchanged_during_extraction":True,
             "participant_reports":[{"labelID":"report-not-a-target","labelText":"private report",
                                     "isUncertain":False,"start":0,"end":seconds}]}
    write_jsonl(parent/"windows.jsonl.gz",[{"start":a,"end":b,"features":{"old":1}} for a,b in selected])
    write_jsonl(parent/"expanded/windows.jsonl.gz",[{"start":a,"end":b,"features":{},"contexts":{}} for a,b in selected])
    write_jsonl(parent/"expanded/events.jsonl.gz",[])
    (parent/"expanded/features.csv").write_text("start,end\n")
    receipt["expanded"]={"windows_file":str((parent/"expanded/windows.jsonl.gz").resolve()),
                         "events_file":str((parent/"expanded/events.jsonl.gz").resolve()),
                         "csv_file":str((parent/"expanded/features.csv").resolve())}
    write_json(parent/"media.json",{"container_duration_seconds":seconds})
    write_json(parent/"response_regions.json",{"regions":receipt["regions"]})
    write_jsonl(parent/"raw/words.jsonl.gz",[{"start":1,"end":1.2,"word":"hello","probability":.9}])
    write_jsonl(parent/"raw/tracks.jsonl.gz",[])
    components={
        "visual":{"status":"complete","samples_file":str((parent/"raw/tracks.jsonl.gz").resolve())},
        "openface":{"status":"ok","gaze_tracks_file":str((parent/"raw/tracks.jsonl.gz").resolve())},
        "audio":{"status":"complete","words_file":str((parent/"raw/words.jsonl.gz").resolve())},
        "visual_events":{"status":"complete","tracks_file":str((parent/"raw/tracks.jsonl.gz").resolve())},
        "acoustics":{"status":"complete","tracks_file":str((parent/"raw/tracks.jsonl.gz").resolve())},
        "language":{"status":"complete","tracks_file":str((parent/"raw/tracks.jsonl.gz").resolve())},
    }
    components["all_content"]={"acoustics":components["acoustics"],"language":components["language"],
                               "visual_events":components["visual_events"]}
    receipt.update(components)
    for key,value in components.items():write_json(parent/(key+"_result.json"),value)
    write_json(parent/"qa/quality_report.json",{"source":receipt["source"],"export_reference":reference})
    seal_artifacts(parent)
    path=parent/"extraction.json";write_json(path,receipt)
    return path,receipt


def fake_components(monkeypatch, *, partial=None, unqualified_numeric=False, omit_window=False):
    """Only heavy component calls are mocked; real joins/seals/exports are used."""
    def method(name):
        def derive(receipt,out,*,windows,regions):
            out=Path(out);out.mkdir(parents=True,exist_ok=True)
            feature="measurement"
            rows=[{"start":w["start"],"end":w["end"],"features":{feature:w["start"]+1},
                   "valid_fraction":{feature:0 if unqualified_numeric else 1},
                   "qualification":{feature:not unqualified_numeric},
                   "qualification_reasons":{feature:"no_capture"} if unqualified_numeric else {}}
                  for w in windows]
            write_jsonl(out/"windows.jsonl.gz",rows[:-1] if omit_window else rows)
            write_jsonl(out/"events.jsonl.gz",[{"type":"observed_control","start":0,"end":1}])
            return {"status":"partial" if partial==name else "complete",
                    "windows_file":str(out/"windows.jsonl.gz"),"events_file":str(out/"events.jsonl.gz"),
                    "metadata":{"feature_families":{feature:"FE01"},
                                "feature_definitions":{feature:{"unit":"control","definition":"control"}}}}
        return derive
    for name in ("visual","speech","activity"):
        monkeypatch.setattr("pilot_features.research_"+name+".derive_research_"+name,method(name))


def test_valid_saved_parent_is_source_bound_and_sealed(tmp_path):
    path,r=saved_clip(tmp_path/"input")
    assert validate_saved_receipt(path)==r
    assert verify_artifacts(path.parent)


def test_full_clip_research_profile_can_reuse_the_same_sealed_measurement_inputs(tmp_path):
    path, receipt = saved_clip(tmp_path / "input")
    receipt["profile"] = "research"
    write_json(path, receipt)
    assert validate_saved_receipt(path) == receipt


def partial_asr_clip(root):
    path, receipt = saved_clip(root)
    parent = path.parent
    receipt.update(profile="research", suite_steps_finished=False)
    receipt["configuration"] = {"max_seconds": None, "visual_stride": 1, "asr": True}
    receipt["audio"].update(asr_status="complete_with_untimed_words",
                            untimed_words_file=str((parent/"raw/untimed.jsonl.gz").resolve()),
                            transcript_segments_file=str((parent/"raw/segments.jsonl.gz").resolve()))
    write_jsonl(parent/"raw/untimed.jsonl.gz", [{"start": 6, "end": 6, "word": "and"}])
    write_jsonl(parent/"raw/segments.jsonl.gz", [{"start": 6, "end": 7, "text": "and"}])
    receipt["language"].update(status="partial", metadata={"source_asr_status": "complete_with_untimed_words"})
    receipt["openface_summaries"] = {"status": "ok"}
    receipt["all_content"]["openface_summaries"] = receipt["openface_summaries"]
    receipt["research"] = {"status": "partial", "components": {
        "research_visual": {"status": "complete"}, "research_speech": {"status": "partial"},
        "research_activity": {"status": "complete"}}}
    components = {name: receipt[name] for name in ("visual", "openface", "audio", "visual_events",
                   "openface_summaries", "acoustics", "language", "research")}
    components.update({"all_content."+name: item for name, item in receipt["all_content"].items()})
    receipt["quality"] = {"source": receipt["source"], "component_statuses": {
        name: item["status"] for name, item in components.items()}}
    write_json(parent/"qa/quality_report.json", {**receipt["quality"], "export_reference": receipt["export_reference"]})
    for name in ("audio", "language", "all_content", "openface_summaries"):
        write_json(parent/(name+"_result.json"), receipt[name])
    write_json(parent/"research/research_result.json", receipt["research"])
    seal_artifacts(parent); write_json(path, receipt)
    return path, receipt


def test_explicit_partial_reuse_preserves_raw_flags_and_requires_successful_engines(tmp_path, monkeypatch):
    path, receipt = partial_asr_clip(tmp_path/"input")
    before = sha256(path)
    with pytest.raises(ValueError, match="completion and source/code stability"):
        validate_saved_receipt(path)
    assert validate_saved_receipt(path, allow_partial_derivations=True) == receipt
    fake_components(monkeypatch)
    run = build_research_dataset([path.parent], tmp_path/"research", allow_partial_derivations=True)
    assert run["status"] == "complete"
    assert run["recordings"][0]["partial_admission"]["raw_engines_completed"] is True
    assert run["recordings"][0]["parent_suite_steps_finished"] is False
    assert run["parent_dataset"]["research_partial_derivation_reuse"] is True
    assert sha256(path) == before and json.loads(path.read_text())["suite_steps_finished"] is False


@pytest.mark.parametrize("change", ["asr_failed", "visual_failed", "preview", "unrelated_partial", "unstable"])
def test_partial_reuse_never_admits_failed_raw_or_unrelated_incomplete_work(tmp_path, change):
    path, receipt = partial_asr_clip(tmp_path/"input")
    if change == "asr_failed": receipt["audio"]["asr_status"] = "failed"
    elif change == "visual_failed": receipt["visual"]["status"] = "failed"
    elif change == "preview": receipt["configuration"]["visual_stride"] = 2
    elif change == "unrelated_partial": receipt["research"]["components"]["research_visual"]["status"] = "partial"
    else: receipt["implementation_unchanged_during_run"] = False
    write_json(path, receipt)
    with pytest.raises(ValueError): validate_saved_receipt(path, allow_partial_derivations=True)


def test_partial_reuse_binds_research_metadata_and_alignment_artifacts_to_seal(tmp_path):
    path, receipt = partial_asr_clip(tmp_path/"input")
    receipt["research"]["components"]["research_speech"]["status"] = "complete"
    write_json(path, receipt)
    with pytest.raises(ValueError, match="component differs from sealed"):
        validate_saved_receipt(path, allow_partial_derivations=True)


def selected_boundary_clip(root):
    path, receipt = partial_asr_clip(root)
    parent = path.parent
    receipt["audio"].update(asr_status="complete", valid_intervals=[[0, 15]])
    write_jsonl(parent/"raw/words.jsonl.gz", [{"start": 4.8, "end": 5.6, "word": "uh"}])
    write_jsonl(parent/"raw/untimed.jsonl.gz", [])
    receipt["language"]["metadata"].update(source_asr_status="complete", boundary_ambiguous_word_count=1,
                                            response_regions=receipt["regions"])
    full = json.loads(json.dumps(receipt["language"]))
    full["status"] = "complete"
    full["metadata"].update(boundary_ambiguous_word_count=0, response_regions=[[0, 15]])
    receipt["all_content"]["language"] = full
    receipt["research"]["status"] = "complete"
    for component in receipt["research"]["components"].values(): component["status"] = "complete"
    receipt["quality"]["component_statuses"].update(research="complete", **{"all_content.language": "complete"})
    for name in ("audio", "language", "all_content"):
        write_json(parent/(name+"_result.json"), receipt[name])
    write_json(parent/"research/research_result.json", receipt["research"])
    write_json(parent/"qa/quality_report.json", {**receipt["quality"], "export_reference": receipt["export_reference"]})
    seal_artifacts(parent); write_json(path, receipt)
    return path, receipt


def test_selected_word_boundary_reuse_is_independent_of_full_source_research(tmp_path, monkeypatch):
    path, receipt = selected_boundary_clip(tmp_path/"input")
    before = sha256(path)
    assert validate_saved_receipt(path, allow_partial_derivations=True) == receipt
    fake_components(monkeypatch)
    run = build_research_dataset([path.parent], tmp_path/"research", allow_partial_derivations=True)
    policy = run["recordings"][0]["partial_admission"]
    assert policy["policy"] == "successful-raw-inference-with-selected-region-word-boundary-v1"
    assert policy["selected_region_boundary_word_count"] == 1
    assert policy["original_partial_components"] == ["language"]
    assert policy["source_asr_status"] == "complete"
    assert run["status"] == "complete" and sha256(path) == before


@pytest.mark.parametrize("change", ["wrong_count", "no_boundary", "research_partial", "native_partial"])
def test_selected_boundary_admission_rejects_unsupported_explanations(tmp_path, change):
    path, receipt = selected_boundary_clip(tmp_path/"input")
    parent = path.parent
    if change == "wrong_count": receipt["language"]["metadata"]["boundary_ambiguous_word_count"] = 2
    elif change == "no_boundary":
        write_jsonl(parent/"raw/words.jsonl.gz", [{"start": 6, "end": 6.4, "word": "uh"}])
    elif change == "research_partial":
        receipt["research"]["status"] = "partial"
        receipt["quality"]["component_statuses"]["research"] = "partial"
    else:
        receipt["all_content"]["language"]["status"] = "partial"
        receipt["quality"]["component_statuses"]["all_content.language"] = "partial"
    for name in ("language", "all_content"): write_json(parent/(name+"_result.json"), receipt[name])
    write_json(parent/"research/research_result.json", receipt["research"])
    write_json(parent/"qa/quality_report.json", {**receipt["quality"], "export_reference": receipt["export_reference"]})
    seal_artifacts(parent); write_json(path, receipt)
    with pytest.raises(ValueError): validate_saved_receipt(path, allow_partial_derivations=True)


def short_insufficient_speech_clip(root):
    path, receipt = partial_asr_clip(root)
    parent = path.parent
    receipt["regions"] = [[0, 2.9]]
    receipt["participant_reports"][0]["end"] = 2.9
    receipt["audio"].update(asr_status="insufficient_speech", vad_status="complete", pitch_status="complete",
                            valid_intervals=[[0, 2.9]], speech_intervals=[[2, 2.4]])
    for name in ("words", "untimed", "segments"): write_jsonl(parent/f"raw/{name}.jsonl.gz", [])
    for value in (receipt["language"], receipt["all_content"]["language"]): value["status"] = "unavailable"
    receipt["research"].update(window_count=0, windows_file=str((parent/"research/windows.jsonl.gz").resolve()))
    write_jsonl(parent/"research/windows.jsonl.gz", [])
    receipt["quality"]["component_statuses"].update(language="unavailable", **{"all_content.language": "unavailable"})
    for name in ("audio", "language", "all_content"): write_json(parent/(name+"_result.json"), receipt[name])
    write_json(parent/"research/research_result.json", receipt["research"])
    write_json(parent/"qa/quality_report.json", {**receipt["quality"], "export_reference": receipt["export_reference"]})
    write_json(parent/"media.json", {"container_duration_seconds": 2.9})
    write_json(parent/"response_regions.json", {"regions": receipt["regions"]})
    write_jsonl(parent/"windows.jsonl.gz", [])
    write_jsonl(parent/"expanded/windows.jsonl.gz", [])
    seal_artifacts(parent); write_json(path, receipt)
    return path, receipt


def test_short_skipped_asr_source_retains_original_status_and_has_no_invented_ml_window(tmp_path, monkeypatch):
    path, receipt = short_insufficient_speech_clip(tmp_path/"input")
    before = sha256(path)
    assert validate_saved_receipt(path, allow_partial_derivations=True) == receipt
    fake_components(monkeypatch, partial="speech")
    run = build_research_dataset([path.parent], tmp_path/"research", allow_partial_derivations=True)
    source = run["recordings"][0]
    assert run["status"] == "complete"
    assert source["status"] == "not_applicable_no_full_windows" and source["derivation_status"] == "partial"
    assert source["empty_window_grid"] and source["unmodeled_source_intervals"] == [[0, 2.9]]
    assert source["partial_admission"]["asr_executed"] is False
    assert source["partial_admission"]["source_asr_status"] == "insufficient_speech"
    assert run["counts"]["clips"] == 1 and run["counts"]["all_source_windows"] == 0
    assert run["counts"]["participants"] == 1
    assert list(read_jsonl(tmp_path/"research/all_source_windows.jsonl.gz")) == []
    assert sha256(path) == before


@pytest.mark.parametrize("change", ["longer_source", "enough_speech", "invented_words", "nonempty_grid", "failed_pitch"])
def test_no_full_window_admission_does_not_accept_other_skipped_or_failed_asr(tmp_path, change):
    path, receipt = short_insufficient_speech_clip(tmp_path/"input")
    parent = path.parent
    if change == "longer_source": write_json(parent/"media.json", {"container_duration_seconds": 6})
    elif change == "enough_speech": receipt["audio"]["speech_intervals"] = [[0, 1]]
    elif change == "invented_words": write_jsonl(parent/"raw/words.jsonl.gz", [{"start": 1, "end": 1.2, "word": "hello"}])
    elif change == "nonempty_grid": write_jsonl(parent/"research/windows.jsonl.gz", [{"start": 0, "end": 5}])
    else: receipt["audio"]["pitch_status"] = "failed"
    write_json(parent/"audio_result.json", receipt["audio"])
    seal_artifacts(parent); write_json(path, receipt)
    with pytest.raises(ValueError): validate_saved_receipt(path, allow_partial_derivations=True)


def timing_quarantine_clip(root):
    from pilot_features.research_pipeline import TIMING_QUARANTINE_SOURCE
    path, receipt = saved_clip(root)
    parent = path.parent
    receipt["source"]["sha256"] = TIMING_QUARANTINE_SOURCE
    receipt["visual"]["metadata"] = {"frames_processed": 3990}
    recovery = {"policy":"exact-duplicate-video-PTS-quarantine-v1","source_sha256":TIMING_QUARANTINE_SOURCE,
                "decoded_video_frames":3991,"presented_video_frames":3990,
                "discarded_zero_exposure_frame_indices":[31],"retained_duplicate_frame_index":32,
                "duplicate_pts_seconds":1.09986,"masked_visual_windows":[[0,5]],"original_media_status":"fail",
                "original_media_issues":["Nonmonotonic video PTS"],"no_source_bytes_changed":True,"no_clock_shift":True}
    receipt["source_timing_recovery"] = recovery
    write_json(parent/"visual_result.json", receipt["visual"])
    write_json(parent/"source_timing_recovery.json", recovery)
    write_json(parent/"media.json", {"container_duration_seconds":133.02416,"status":"fail",
                                    "issues":["Nonmonotonic video PTS"],"streams":[{"index":0,"type":"video"}],
                                    "decoded":{"0":{"frames":3991,"nonmonotonic":1}}})
    write_json(parent/"qa/quality_report.json", {"source":receipt["source"],"export_reference":receipt["export_reference"],
                                               "source_timing_recovery":recovery})
    seal_artifacts(parent); write_json(path, receipt)
    return path, receipt


def test_clock_exception_keeps_failed_original_audit_and_sealed_explicit_quarantine(tmp_path):
    path, receipt = timing_quarantine_clip(tmp_path/"input")
    assert validate_saved_receipt(path) == receipt
    assert json.loads((path.parent/"media.json").read_text())["status"] == "fail"
    receipt["source_timing_recovery"]["masked_visual_windows"] = [[0,10]]
    write_json(path, receipt)
    with pytest.raises(ValueError, match="independently observed"):
        validate_saved_receipt(path)


@pytest.mark.parametrize("change", ["missing_proof", "unaccounted_frame", "cleared_original_failure", "other_source"])
def test_timing_quarantine_cannot_hide_other_data_or_timing_failures(tmp_path, change):
    path, receipt = timing_quarantine_clip(tmp_path/"input")
    parent = path.parent
    if change == "missing_proof": (parent/"source_timing_recovery.json").unlink()
    elif change == "unaccounted_frame":
        receipt["visual"]["metadata"]["frames_processed"] = 3989
        write_json(parent/"visual_result.json", receipt["visual"])
    elif change == "cleared_original_failure":
        media=json.loads((parent/"media.json").read_text());media.update(status="pass",issues=[]);write_json(parent/"media.json",media)
    else:
        receipt["source"]["sha256"] = "a"*64
        quality=json.loads((parent/"qa/quality_report.json").read_text());quality["source"]=receipt["source"]
        write_json(parent/"qa/quality_report.json",quality)
    seal_artifacts(parent);write_json(path,receipt)
    with pytest.raises(ValueError):validate_saved_receipt(path)


@pytest.mark.parametrize("change,match",[
    ("source","source differs"),("reference","export reference differs"),
    ("regions","response regions differ"),("component","component differs"),
])
def test_unsealed_receipt_cannot_rebind_source_or_components(tmp_path,change,match):
    path,r=saved_clip(tmp_path/"input")
    if change=="source":r["source"]["sha256"]="b"*64
    elif change=="reference":r["export_reference"]["participant_id"]="different-person"
    elif change=="regions":r["regions"]=[[0,15]]
    else:r["audio"]["words_file"]=str(tmp_path/"other-source-words.gz")
    write_json(path,r)
    # extraction.json is intentionally excluded from the seal; metadata binding
    # must still reject a change even though its existing artifact seal passes.
    assert verify_artifacts(path.parent)
    with pytest.raises(ValueError,match=match):validate_saved_receipt(path)


def test_matching_component_metadata_cannot_point_outside_sealed_parent(tmp_path):
    path,r=saved_clip(tmp_path/"input")
    outside=tmp_path/"other-source.jsonl.gz";write_jsonl(outside,[])
    r["audio"]["words_file"]=str(outside.resolve())
    write_json(path.parent/"audio_result.json",r["audio"])
    seal_artifacts(path.parent);write_json(path,r)
    with pytest.raises(ValueError,match="outside its sealed source"):validate_saved_receipt(path)


def test_changed_sealed_raw_artifact_is_rejected(tmp_path):
    path,_=saved_clip(tmp_path/"input")
    write_jsonl(path.parent/"raw/words.jsonl.gz",[{"start":2,"end":3,"word":"changed"}])
    with pytest.raises(ValueError,match="seal failed"):validate_saved_receipt(path)


@pytest.mark.parametrize("flag",["extractors_completed","suite_steps_finished",
                                  "implementation_unchanged_during_run","source_unchanged_during_extraction"])
def test_incomplete_or_unstable_parents_do_not_qualify_for_reuse(tmp_path,flag):
    path,r=saved_clip(tmp_path/"input");r[flag]=False;write_json(path,r)
    with pytest.raises(ValueError,match="completion and source/code stability"):validate_saved_receipt(path)


def test_partial_component_propagates_to_research_and_run(tmp_path,monkeypatch):
    fake_components(monkeypatch,partial="speech")
    direct=derive_research_features({"regions":[[0,5]]},tmp_path/"direct")
    assert direct["status"]=="partial"
    path,_=saved_clip(tmp_path/"input")
    run=build_research_dataset([path.parent],tmp_path/"dataset")
    assert run["status"]=="partial"
    assert run["recordings"][0]["status"]=="partial"


def test_unqualified_numeric_values_are_not_admitted_to_join(tmp_path,monkeypatch):
    fake_components(monkeypatch,unqualified_numeric=True)
    with pytest.raises(ValueError,match="Unqualified predictor"):
        derive_research_features({"regions":[[0,5]]},tmp_path/"direct")


def test_missing_component_window_is_not_silently_joined_or_broadcast(tmp_path,monkeypatch):
    fake_components(monkeypatch,omit_window=True)
    with pytest.raises(ValueError,match="grid does not exactly match"):
        derive_research_features({"regions":[[0,10]]},tmp_path/"direct")


def test_empty_feature_core_is_not_a_complete_zero_column_matrix():
    rows=[{"features":{"x":None},"qualification":{"x":False},
           "missing_reasons":{"x":"no_capture"},"qualification_reasons":{"x":"no_capture"}} for _ in range(10)]
    selected=select_ml_features(rows,coverage_table(rows,{"x":"FE01"}))
    assert selected["core"]==[] and selected["available"]==[] and selected["complete_indices"]==[]


def test_no_selected_windows_does_not_drop_whole_source_recording(tmp_path,monkeypatch):
    path,_=saved_clip(tmp_path/"input",selected=(),seconds=12)
    fake_components(monkeypatch)
    result=build_research_dataset([path.parent],tmp_path/"dataset")
    assert result["counts"]["clips"]==1
    assert result["counts"]["all_source_windows"]==2
    assert result["counts"]["analysis_windows"]==0
    assert result["ml_joint_complete_fraction"] is None
    assert list(read_jsonl(tmp_path/"dataset/events.jsonl.gz"))


def test_exact_selected_join_and_predictor_metadata_separation(tmp_path,monkeypatch):
    path,_=saved_clip(tmp_path/"input",selected=((5,10),(10,15)))
    original_hash=sha256(path)
    fake_components(monkeypatch)
    result=build_research_dataset([path.parent],tmp_path/"dataset")
    full=list(read_jsonl(tmp_path/"dataset/all_source_windows.jsonl.gz"))
    selected=list(read_jsonl(tmp_path/"dataset/analysis_windows.jsonl.gz"))
    assert [(r["start"],r["end"]) for r in full]==[(0,5),(5,10),(10,15)]
    assert [(r["start"],r["end"]) for r in selected]==[(5,10),(10,15)]
    assert all(r["target"] is None for r in selected)
    assert all(r["participant_reports"] for r in selected)
    with (tmp_path/"dataset/ml/X_core.csv").open() as f:
        names=next(csv.reader(f))
    assert names and all(name.startswith("research_") for name in names)
    assert not {"participant_id","question_id","response_id","assigned_condition","target","start","end"}&set(names)
    assert "within each training fold" in result["feature_selection_scope"]
    assert sha256(path)==original_hash and verify_artifacts(path.parent)


def test_destination_guard_preserves_canonical_and_preexisting_files(tmp_path):
    path,_=saved_clip(tmp_path/"input")
    before=sha256(path.parent/"derived_manifest.json")
    with pytest.raises(ValueError,match="disjoint"):
        build_research_dataset([path.parent],path.parent/"new-output")
    with pytest.raises(ValueError,match="disjoint"):
        build_research_dataset([path.parent],path.parent)
    out=tmp_path/"existing";out.mkdir();sentinel=out/"keep.txt";sentinel.write_text("unchanged")
    with pytest.raises(FileExistsError,match="new or empty"):
        build_research_dataset([path.parent],out)
    assert sentinel.read_text()=="unchanged"
    assert sha256(path.parent/"derived_manifest.json")==before and verify_artifacts(path.parent)
