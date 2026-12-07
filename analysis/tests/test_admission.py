import pytest

from pilot_features.admission import select_regions
from pilot_features.common import sha256,write_jsonl

PROMPT="alpha beta gamma delta epsilon zeta eta theta iota kappa"


def audio_words(tmp_path,text,*,start=1,asr_status="complete"):
    path=tmp_path/"words.jsonl.gz"
    records=[{"start":start+index*.4,"end":start+index*.4+.3,"word":" "+word,"probability":.9}
             for index,word in enumerate(text.split())]
    write_jsonl(path,records)
    return {"asr_status":asr_status,"words_file":str(path)},records,path


def test_strong_initial_known_prompt_match_excludes_only_prefix_and_preserves_raw_words(tmp_path):
    audio,records,path=audio_words(tmp_path,PROMPT+" my answer begins here")
    before=sha256(path)
    result=select_regions(audio,30,{"prompt":PROMPT})
    expected_end=records[9]["end"]+.15
    assert result["selection"]=="after_automatically_matched_initial_prompt"
    assert result["regions"]==[[expected_end,30.0]]
    assert result["excluded_intervals"]==[[0.0,expected_end]]
    assert result["prompt_match"]["prompt_token_fraction"]==1
    assert result["automated"] is True
    assert result["independent_review"] is False
    assert sha256(path)==before


def test_no_known_prompt_or_unusable_asr_preserves_full_recording(tmp_path):
    audio,_records,path=audio_words(tmp_path,PROMPT)
    before=sha256(path)
    for context,status in (({},"complete"),({"prompt":"only five words in prompt"},"complete"),({"prompt":PROMPT},"complete_with_untimed_words")):
        result=select_regions({**audio,"asr_status":status},30,context)
        assert result["regions"]==[[0.0,30.0]]
        assert result["excluded_intervals"]==[]
    assert sha256(path)==before


def test_coverage_gate_keeps_seven_of_ten_but_admits_eight_of_ten(tmp_path):
    tokens=PROMPT.split()
    audio,_records,_path=audio_words(tmp_path," ".join(tokens[:7])+" unrelated response")
    result=select_regions(audio,30,{"prompt":PROMPT})
    assert result["regions"]==[[0.0,30.0]]
    assert result["prompt_match"]["prompt_token_fraction"]==pytest.approx(.7)
    audio,records,_path=audio_words(tmp_path," ".join(tokens[:8])+" unrelated response")
    result=select_regions(audio,30,{"prompt":PROMPT})
    assert result["prompt_match"]["prompt_token_fraction"]==pytest.approx(.8)
    assert result["regions"][0][0]==pytest.approx(records[7]["end"]+.15)


def test_scattered_prompt_words_fail_density_gate_even_with_full_token_coverage(tmp_path):
    scattered=" ".join(word+" noise irrelevant" for word in PROMPT.split())
    audio,_records,_path=audio_words(tmp_path,scattered)
    result=select_regions(audio,30,{"prompt":PROMPT})
    assert result["prompt_match"]["prompt_token_fraction"]==1
    assert result["prompt_match"]["source_token_density"]<.65
    assert result["regions"]==[[0.0,30.0]]


def test_late_prompt_quotation_is_not_used_as_initial_prompt_exclusion(tmp_path):
    audio,_records,_path=audio_words(tmp_path,PROMPT,start=16)
    result=select_regions(audio,30,{"prompt":PROMPT})
    assert result["regions"]==[[0.0,30.0]]
    assert result["prompt_match"]["start"]==16


@pytest.mark.parametrize("bad_duration",[0,-1,float("inf"),float("nan"),True,"30"])
def test_invalid_source_duration_is_rejected_without_guessing(bad_duration):
    with pytest.raises(ValueError,match="duration"):
        select_regions({},bad_duration,{})
