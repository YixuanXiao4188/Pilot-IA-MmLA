import json

import pytest

from pilot_features.common import write_jsonl
from pilot_features.quality import contact_sheet,quality_report
from test_media import make_media


def test_quality_separates_execution_missingness_and_scientific_validation(tmp_path):
    extraction={"profile":"full","source":{"sha256":"x"},"scope":"full_clip",
                **{name:{"status":"complete","warnings":[]} for name in ("visual","openface","audio","visual_events","gesture_tracks","gestures","openface_summaries","acoustics","language","ez")},
                "expanded":{"feature_availability":{"missing":{"observed_windows":0,"total_windows":2},
                                                       "partial":{"observed_windows":1,"total_windows":2},
                                                       "observed":{"observed_windows":2,"total_windows":2}}}}
    extraction["ez"]={"status":"partial","warnings":["one model unavailable"]}
    report=quality_report(extraction,tmp_path)
    assert report["all_requested_engines_executed"] is False
    assert report["unavailable_features"]==["missing"]
    assert report["partly_available_features"]==["partial"]
    assert report["component_warnings"]["ez"]==["one model unavailable"]
    assert report["measurement_accuracy_verified"] is False
    assert json.loads((tmp_path/"quality_report.json").read_text())==report
    extraction["ez"]={"status":"complete","warnings":[]}
    assert quality_report(extraction,tmp_path/"all-complete")["all_requested_engines_executed"] is True


def test_core_profile_quality_does_not_require_unrequested_optional_engines(tmp_path):
    extraction={"profile":"core",**{name:{"status":"complete"} for name in ("visual","openface","audio")},
                "feature_availability":{"primary.signal":{"observed_windows":1,"total_windows":1}}}
    report=quality_report(extraction,tmp_path)
    assert report["all_requested_engines_executed"] is True
    assert report["measurement_accuracy_verified"] is False


def test_contact_sheet_uses_real_decoded_pts_and_keeps_event_sampling_provenance(tmp_path):
    source=tmp_path/"control.mov";make_media(source,seconds=2)
    events=tmp_path/"events.jsonl.gz"
    write_jsonl(events,[{"type":"checked_candidate","start":1.2,"end":1.3}])
    result=contact_sheet(source,tmp_path/"qa",2,event_files=[events],count=8)
    assert result["status"]=="complete",result
    assert any(record["requested_t"]==pytest.approx(1.25) for record in result["frames"])
    for record in result["frames"]:
        assert record["status"]=="decoded"
        assert record["decoded_t"]*10==pytest.approx(round(record["decoded_t"]*10),abs=1e-6)
        assert record["decoded_t"]>=record["requested_t"]-.04-1e-6
        assert record["decoded_t"]<=record["requested_t"]+.101
        assert 0<=record["mean_luminance_0_255"]<=255
    assert (tmp_path/"qa"/"contact_sheet.jpg").stat().st_size>0
    assert json.loads((tmp_path/"qa"/"contact_sheet.json").read_text())["frames"]==result["frames"]


def test_contact_sheet_decode_failure_remains_partial_with_explicit_frame_errors(tmp_path):
    source=tmp_path/"bad.mov";source.write_bytes(b"not media")
    result=contact_sheet(source,tmp_path/"qa",2,count=3)
    assert result["status"]=="partial"
    assert len(result["frames"])==3
    assert all(record["status"]=="failed" and record["error"] for record in result["frames"])


@pytest.mark.parametrize("bad_count",[0,-1,True,1.5])
def test_contact_sheet_rejects_empty_or_noninteger_requested_frame_count(tmp_path,bad_count):
    with pytest.raises(ValueError,match="count"):
        contact_sheet(tmp_path/"unused.mov",tmp_path/"qa",2,count=bad_count)


@pytest.mark.parametrize("bad_duration",[0,-1,float("nan"),float("inf"),True])
def test_contact_sheet_rejects_invalid_duration(tmp_path,bad_duration):
    with pytest.raises(ValueError,match="duration"):
        contact_sheet(tmp_path/"unused.mov",tmp_path/"qa",bad_duration,count=3)
