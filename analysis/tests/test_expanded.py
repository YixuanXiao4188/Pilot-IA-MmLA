import csv
import json

import pytest

from pilot_features.common import read_jsonl,sha256,write_jsonl
from pilot_features.expanded import assemble


def window(start,end,value,*,name="signal",reason="sensor_unavailable"):
    return {"start":start,"end":end,"features":{name:value},"valid_fraction":{name:1 if value is not None else 0},
            "missing_reasons":{name:reason} if value is None else {}}


def component(tmp_path,name,rows,*,status="complete",events=()):
    path=tmp_path/f"{name}.windows.jsonl.gz";write_jsonl(path,rows)
    event_path=tmp_path/f"{name}.events.jsonl.gz";write_jsonl(event_path,events)
    return {"status":status,"windows_file":str(path),"events_file":str(event_path)}


def test_exact_source_time_join_never_broadcasts_long_or_shifted_windows(tmp_path):
    primary=[window(0,5,1),window(5,10,2)]
    coarse=component(tmp_path,"coarse",[window(0,10,123,name="broad_measure")])
    shifted=component(tmp_path,"shifted",[window(1,6,456,name="shifted_measure")])
    aligned=component(tmp_path,"aligned",[window(0,5,0,name="event_count"),window(5,10,None,name="event_count")])
    result=assemble(primary,{"coarse":coarse,"shifted":shifted,"aligned":aligned},tmp_path/"output",source_id="clip-a",source_sha256="a"*64)
    rows=list(read_jsonl(result["windows_file"]))
    assert rows[0]["features"]["aligned.event_count"]==0
    assert rows[1]["features"]["aligned.event_count"] is None
    assert rows[1]["missing_reasons"]["aligned.event_count"]=="sensor_unavailable"
    assert all(row["features"]["coarse.broad_measure"] is None for row in rows)
    assert all(row["features"]["shifted.shifted_measure"] is None for row in rows)
    assert rows[0]["missing_reasons"]["coarse.broad_measure"]=="no_exact_source_time_window"
    assert {note["component"] for note in result["join_notes"]}=={"coarse","shifted"}
    assert result["feature_availability"]["aligned.event_count"]["observed_windows"]==1


def test_csv_keeps_metadata_separate_and_preserves_null_zero_and_event_evidence(tmp_path):
    events=[{"type":"closure_candidate","start":2,"end":2.2,"status":"computed_candidate",
             "quality":{"valid":True},"evidence":"raw timestamps and checked visibility"}]
    derived=component(tmp_path,"derived",[window(0,5,0),window(5,10,None)],events=events)
    metadata={"assignment":"assisted","question_id":"q1","participant_id":"example"}
    result=assemble([window(0,5,1),window(5,10,2)],{"derived":derived},tmp_path/"output",
                    source_id="clip-a",source_sha256="b"*64,metadata=metadata)
    with open(result["csv_file"],newline="") as stream:
        rows=list(csv.DictReader(stream))
    assert rows[0]["derived.signal"]=="0"
    assert rows[1]["derived.signal"]==""
    assert rows[0]["source_id"]=="clip-a"
    assert not any(key in rows[0] for key in metadata)
    assert result["source_metadata"]==metadata
    assert all(not any(key in row["features"] for key in metadata) for row in read_jsonl(result["windows_file"]))
    with open(tmp_path/"output"/"complete_events.csv",newline="") as stream:
        event_row=next(csv.DictReader(stream))
    evidence=json.loads(event_row["evidence_json"])
    assert evidence["quality"]=={"valid":True}
    assert evidence["status"]=="computed_candidate"
    assert evidence["start"]==2 and evidence["end"]==2.2
    assert evidence["source_id"]=="clip-a"


@pytest.mark.parametrize("duplicate_primary",[True,False])
def test_duplicate_source_time_windows_are_rejected_in_every_component(tmp_path,duplicate_primary):
    primary=[window(0,5,1)]
    components={}
    if duplicate_primary:primary.append(window(0,5,2))
    else:components["duplicated"]=component(tmp_path,"duplicated",[window(0,5,1),window(0,5,2)])
    with pytest.raises(ValueError,match="[Dd]uplicate"):
        assemble(primary,components,tmp_path/"output",source_id="clip",source_sha256="x")


def test_failed_component_cannot_export_stale_values_as_observed(tmp_path):
    stale=component(tmp_path,"failed",[window(0,5,999)],status="failed")
    result=assemble([window(0,5,0)],{"failed":stale},tmp_path/"output",source_id="clip",source_sha256="x")
    rows=list(read_jsonl(result["windows_file"]))
    assert all(row["features"].get("failed.signal") is None for row in rows)
    assert result["component_statuses"]["failed"]=="failed"


def test_failed_component_cannot_export_stale_events_as_current_evidence(tmp_path):
    stale=component(tmp_path,"failed",[window(0,5,999)],status="failed",
                    events=[{"type":"stale_candidate","start":1,"end":1.2,"status":"computed_candidate"}])
    result=assemble([window(0,5,0)],{"failed":stale},tmp_path/"output",source_id="clip",source_sha256="x")
    assert list(read_jsonl(result["events_file"]))==[]
    assert result["event_count"]==0


@pytest.mark.parametrize("bad_value",[float("nan"),float("inf"),True,"1.5"])
def test_predictors_must_be_finite_numbers_or_null(tmp_path,bad_value):
    with pytest.raises(ValueError,match="finite numeric"):
        assemble([window(0,5,bad_value)],{},tmp_path/"output",source_id="clip",source_sha256="x")


def test_corrupt_component_artifact_is_not_treated_as_successful_missing_measurement(tmp_path):
    path=tmp_path/"broken.jsonl";path.write_text("not JSON\n")
    with pytest.raises((ValueError,json.JSONDecodeError)):
        assemble([window(0,5,1)],{"broken":{"status":"complete","windows_file":str(path)}},tmp_path/"output",source_id="clip",source_sha256="x")


def native_physiology_component(tmp_path):
    native={"start":15,"end":20,
            "features":{"rppg_pulse_candidate_bpm":72.0,"rppg_pos_peak_bpm":71.0,
                        "rppg_chrom_peak_bpm":73.0,"rppg_lighting_cv":.02,"rppg_motion_p95":.01,
                        "color_red_area_fraction":.25},
            "valid_fraction":{name:1.0 for name in ("rppg_pulse_candidate_bpm","rppg_pos_peak_bpm","rppg_chrom_peak_bpm",
                                                      "rppg_lighting_cv","rppg_motion_p95","color_red_area_fraction")},
            "missing_reasons":{},"contexts":{"rppg":{"start":0.0,"end":20.0,"method":"POS/CHROM"}}}
    return component(tmp_path,"ez",[native]),native


def test_broader_native_context_is_preserved_as_metadata_without_time_broadcast(tmp_path):
    ez,native=native_physiology_component(tmp_path)
    before=sha256(ez["windows_file"])
    result=assemble([window(0,5,0),window(15,20,1)],{"ez":ez},tmp_path/"output",
                    source_id="clip",source_sha256="x",selected_regions=None)
    rows=list(read_jsonl(result["windows_file"]))
    assert [(row["start"],row["end"]) for row in rows]==[(0,5),(15,20)]
    assert rows[0]["features"]["ez.rppg_pulse_candidate_bpm"] is None
    assert not rows[0].get("contexts",{}).get("ez",{}).get("rppg")
    assert rows[1]["features"]["ez.rppg_pulse_candidate_bpm"]==72
    assert rows[1]["contexts"]["ez"]["rppg"]==native["contexts"]["rppg"]
    assert not any(name.startswith("context.") for name in rows[1]["features"])
    with open(result["csv_file"],newline="") as stream:
        csv_rows=list(csv.DictReader(stream))
    assert csv_rows[0]["context.ez.rppg.start"]==""
    assert float(csv_rows[1]["context.ez.rppg.start"])==0
    assert float(csv_rows[1]["context.ez.rppg.end"])==20
    assert sha256(ez["windows_file"])==before


@pytest.mark.parametrize("regions",[[[10,20]],[[0,8],[10,20]],[[0,9.9999],[10,20]]])
def test_physiology_context_crossing_excluded_source_is_masked_without_rewriting_raw(tmp_path,regions):
    ez,native=native_physiology_component(tmp_path)
    before=sha256(ez["windows_file"])
    result=assemble([window(15,20,1)],{"ez":ez},tmp_path/"output",
                    source_id="clip",source_sha256="x",selected_regions=regions)
    joined=next(read_jsonl(result["windows_file"]))
    for name in native["features"]:
        if name.startswith("rppg_"):
            assert joined["features"]["ez."+name] is None
            assert joined["missing_reasons"]["ez."+name]=="context_crosses_excluded_source_region"
    assert joined["features"]["ez.color_red_area_fraction"]==.25
    assert joined["contexts"]["ez"]["rppg"]==native["contexts"]["rppg"]
    assert sha256(ez["windows_file"])==before
    original=next(read_jsonl(ez["windows_file"]))
    assert original["features"]["rppg_pulse_candidate_bpm"]==72
    assert original["missing_reasons"]=={}


def test_wholly_selected_broader_physiology_context_does_not_trigger_false_exclusion(tmp_path):
    ez,native=native_physiology_component(tmp_path)
    result=assemble([window(15,20,1)],{"ez":ez},tmp_path/"output",source_id="clip",source_sha256="x",selected_regions=[[0,20]])
    joined=next(read_jsonl(result["windows_file"]))
    assert joined["features"]["ez.rppg_pulse_candidate_bpm"]==72
    assert "ez.rppg_pulse_candidate_bpm" not in joined["missing_reasons"]
    assert joined["contexts"]["ez"]["rppg"]==native["contexts"]["rppg"]


def test_whole_source_events_are_retained_and_tagged_inside_outside_partial_and_across_break(tmp_path):
    events=[{"type":"prefix","start":1,"end":2},
            {"type":"crosses_prefix_boundary","start":4,"end":6},
            {"type":"answer","start":6,"end":7},
            {"type":"crosses_response_gap","start":9,"end":13},
            {"type":"entirely_in_gap","start":10,"end":12}]
    native=component(tmp_path,"native",[window(5,10,1)],events=events)
    before=sha256(native["events_file"])
    result=assemble([window(5,10,1)],{"native":native},tmp_path/"output",source_id="clip",source_sha256="x",selected_regions=[[5,10],[12,15]])
    joined={event["type"]:event for event in read_jsonl(result["events_file"])}
    assert set(joined)=={event["type"] for event in events}
    expected={"prefix":("outside",0),"crosses_prefix_boundary":("partial",1),"answer":("inside",1),
              "crosses_response_gap":("partial",2),"entirely_in_gap":("outside",0)}
    for kind,(admission,overlap) in expected.items():
        assert joined[kind]["response_admission"]==admission
        assert joined[kind]["selected_response_overlap_seconds"]==pytest.approx(overlap)
    with open(tmp_path/"output"/"complete_events.csv",newline="") as stream:
        evidence={row["type"]:json.loads(row["evidence_json"]) for row in csv.DictReader(stream)}
    assert evidence["prefix"]["response_admission"]=="outside"
    assert evidence["crosses_response_gap"]["selected_response_overlap_seconds"]==2
    assert sha256(native["events_file"])==before


def test_zero_duration_source_onsets_receive_half_open_point_admission_tags(tmp_path):
    events=[{"type":"prefix_onset","start":2,"end":2},{"type":"answer_onset","start":7,"end":7},
            {"type":"response_start_onset","start":5,"end":5},{"type":"response_end_onset","start":10,"end":10}]
    native=component(tmp_path,"native",[window(5,10,1)],events=events)
    result=assemble([window(5,10,1)],{"native":native},tmp_path/"output",source_id="clip",source_sha256="x",selected_regions=[[5,10]])
    joined={event["type"]:event for event in read_jsonl(result["events_file"])}
    for kind,expected in (("prefix_onset","outside"),("answer_onset","inside"),("response_start_onset","inside"),("response_end_onset","outside")):
        assert joined[kind]["response_admission"]==expected
        assert joined[kind]["selected_response_overlap_seconds"]==0
