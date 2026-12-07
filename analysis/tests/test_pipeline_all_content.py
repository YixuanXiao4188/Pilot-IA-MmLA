"""Orchestration controls only: every inference engine is replaced by a stub.

These test retention/admission boundaries and never run models or actual data.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from pilot_features.common import read_jsonl,write_jsonl
from pilot_features.intervals import duration,intersect,windows
from pilot_features.pipeline import extract_clip


def stub_suite(monkeypatch,tmp_path,*,admitted=True,fail_native_language=False,fail_research=False):
    calls=[]
    raw_events=[{"type":"prefix_candidate","start":1.0,"end":2.0,"status":"computed_candidate"},
                {"type":"answer_candidate","start":7.0,"end":8.0,"status":"computed_candidate"}]
    def derive(name,out_dir,regions,status="complete",with_events=True):
        calls.append((name,str(out_dir),deepcopy(regions)))
        if fail_native_language and name=="language" and "all_content" in Path(out_dir).parts:
            raise RuntimeError("control: native language derivation failed")
        out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
        events=[event for event in raw_events if duration(intersect([[event["start"],event["end"]]],regions))>0]
        rows=[{"start":a,"end":b,"features":{name+"_event_count":sum(a<=event["start"]<b for event in events)},
               "valid_fraction":{name+"_event_count":1.0},"missing_reasons":{}} for a,b in windows(regions)]
        window_path=out_dir/"windows.jsonl.gz";write_jsonl(window_path,rows)
        result={"status":status,"windows_file":str(window_path.resolve()),"metadata":{"window_features":[name+"_event_count"]}}
        if with_events:
            event_path=out_dir/"events.jsonl.gz";write_jsonl(event_path,events)
            result["events_file"]=str(event_path.resolve())
        return result
    monkeypatch.setattr("pilot_features.pipeline.probe_media",lambda *args,**kwargs:{"status":"pass","issues":[],"container_duration_seconds":10.0,
                        "streams":[{"type":"video"},{"type":"audio"}]})
    monkeypatch.setattr("pilot_features.visual.extract_visual",lambda *args,**kwargs:{"status":"complete","samples_file":None})
    monkeypatch.setattr("pilot_features.openface.extract_openface",lambda *args,**kwargs:{"status":"ok","samples_file":None})
    monkeypatch.setattr("pilot_features.audio.extract_audio",lambda *args,**kwargs:{"status":"complete","asr_status":"complete","valid_intervals":[[0,10]]})
    def primary(_visual,_audio,_openface,regions,**kwargs):
        return ([{"start":a,"end":b,"features":{"speech_fraction":.75},"valid_fraction":{"speech_fraction":1.0},"missing_reasons":{}}
                 for a,b in windows(regions)],{"primary_features":["speech_fraction"],"coordination_features":[],"modeling_ready":False})
    monkeypatch.setattr("pilot_features.features.build_windows",primary)
    selected=[[5.0,10.0]] if admitted else [[0.0,10.0]]
    monkeypatch.setattr("pilot_features.admission.select_regions",lambda *args,**kwargs:{"status":"complete","regions":deepcopy(selected),
                        "selection":"after_automatically_matched_initial_prompt" if admitted else "full_recording",
                        "excluded_intervals":[[0,5]] if admitted else [],"independent_review":False})
    monkeypatch.setattr("pilot_features.visual_events.derive_visual",lambda v,o,out,regions:derive("visual_events",out,regions))
    monkeypatch.setattr("pilot_features.gestures.extract_gestures",lambda *args,**kwargs:{"status":"complete","samples_file":None})
    monkeypatch.setattr("pilot_features.gestures.summarize_gestures",lambda tracks,out,regions:derive("gestures",out,regions))
    monkeypatch.setattr("pilot_features.openface.derive_openface",lambda source,out,regions:derive("openface_summaries",out,regions,"ok",False))
    monkeypatch.setattr("pilot_features.acoustic_features.derive_acoustics",lambda media,audio,out,regions,**kwargs:derive("acoustics",out,regions))
    monkeypatch.setattr("pilot_features.language_features.derive_language",lambda audio,out,regions,**kwargs:derive("language",out,regions))
    monkeypatch.setattr("pilot_features.ez_mmla.extract_ez",lambda media,out,*args,**kwargs:derive("ez",out,[[0,10]]))
    monkeypatch.setattr("pilot_features.transcript_review.prepare_review",lambda *args,**kwargs:{"status":"prepared","reference_supplied":False})
    def research(receipt,out,*,windows,regions):
        if fail_research:
            raise RuntimeError("control: research derivation failed")
        assert [(r["start"],r["end"]) for r in windows]==list(tuple(x) for x in __import__("pilot_features.intervals",fromlist=["windows"]).windows(regions))
        return {"status":"complete","components":{"research_control":derive("research_control",out,regions,with_events=False)}}
    monkeypatch.setattr("pilot_features.research_pipeline.derive_research_features",research)
    source=tmp_path/"source.mov";source.write_bytes(b"software-control: probe and inference are mocked; no actual recording")
    result=extract_clip(source,tmp_path/"out",tmp_path/"models",profile="full",make_contact_sheet=False)
    return result,calls


def test_prompt_admission_limits_summary_windows_while_whole_source_events_survive(monkeypatch,tmp_path):
    result,calls=stub_suite(monkeypatch,tmp_path,admitted=True)
    assert result["regions"]==[[5,10]]
    primary=list(read_jsonl(tmp_path/"out"/"windows.jsonl.gz"))
    expanded=list(read_jsonl(result["expanded"]["windows_file"]))
    assert [(row["start"],row["end"]) for row in primary]==[(5,10)]
    assert [(row["start"],row["end"]) for row in expanded]==[(5,10)]
    for name in ("visual_events","gestures","acoustics","language"):
        selected=list(read_jsonl(result[name]["events_file"]))
        native=list(read_jsonl(result["all_content"][name]["events_file"]))
        assert [event["type"] for event in selected]==["answer_candidate"]
        assert {event["type"] for event in native}=={"prefix_candidate","answer_candidate"}
    combined=list(read_jsonl(result["expanded"]["events_file"]))
    assert {event["component"] for event in combined}=={"visual_events","gestures","acoustics","language","ez"}
    for name in {event["component"] for event in combined}:
        source_events=[event for event in combined if event["component"]==name]
        assert {(event["type"],event["response_admission"]) for event in source_events}=={
            ("prefix_candidate","outside"),("answer_candidate","inside")}
    assert result["suite_steps_finished"] is True


def test_full_recording_admission_reuses_native_derivations_instead_of_repeating_engines(monkeypatch,tmp_path):
    result,calls=stub_suite(monkeypatch,tmp_path,admitted=False)
    counts=Counter(name for name,_path,_regions in calls)
    for name in ("visual_events","gestures","openface_summaries","acoustics","language"):
        assert counts[name]==1
        assert result["all_content"][name]==result[name]
    assert len(list(read_jsonl(result["expanded"]["windows_file"])))==2
    assert result["suite_steps_finished"] is True


def test_failed_whole_source_derivation_marks_suite_incomplete_even_when_admitted_summary_succeeded(monkeypatch,tmp_path):
    result,calls=stub_suite(monkeypatch,tmp_path,admitted=True,fail_native_language=True)
    assert result["language"]["status"]=="complete"
    assert result["all_content"]["language"]["status"]=="failed"
    assert result["suite_steps_finished"] is False
    assert "native language derivation failed" in result["all_content"]["language"]["warnings"][0]


def test_failed_research_derivation_is_not_hidden_by_successful_legacy_components(monkeypatch,tmp_path):
    result,_calls=stub_suite(monkeypatch,tmp_path,fail_research=True)
    assert result["extractors_completed"] is True
    assert result["research"]["status"]=="failed"
    assert result["suite_steps_finished"] is False
