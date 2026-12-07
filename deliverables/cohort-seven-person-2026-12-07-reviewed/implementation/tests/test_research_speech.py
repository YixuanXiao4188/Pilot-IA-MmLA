"""Controls for observable candidates, denominators, gaps and abstention."""
import math
from pathlib import Path

import pytest

from pilot_features.common import read_jsonl, write_jsonl
from pilot_features.research_speech import FEATURE_DEFINITIONS, derive_research_speech


def fixture(tmp_path, words=(), speech=((0, 10),), valid=((0, 10),), *, seconds=10, pitch=100):
    words_file=tmp_path/"raw"/"words.jsonl.gz"
    tracks_file=tmp_path/"raw"/"acoustics.jsonl.gz"
    write_jsonl(words_file,[{"start":a,"end":b,"word":text,"probability":.9} for a,b,text in words])
    tracks=[]
    for i in range(round(seconds*100)):
        a,b=i/100,(i+1)/100
        if not any(s<=a and b<=e+1e-7 for s,e in valid):continue
        voiced=any(s<=a and b<=e+1e-7 for s,e in speech)
        f0=pitch(a) if callable(pitch) else pitch
        tracks.append({"t":a,"end":b,"f0_hz":f0 if voiced else None,
                       "speech_voiced":bool(voiced and f0),"rms":.1})
    write_jsonl(tracks_file,tracks)
    return {"regions":[[0,seconds]],"source":{"sha256":"a"*64},
            "audio":{"asr_status":"complete","vad_status":"complete","words_file":str(words_file),
                     "valid_intervals":list(valid),"speech_intervals":list(speech),"metadata":{"asr":{"language":"en"}}},
            "all_content":{"acoustics":{"status":"complete","tracks_file":str(tracks_file)}}}


def run(tmp_path, receipt, **kwargs):
    result=derive_research_speech(receipt,tmp_path/"derived",**kwargs)
    return result,list(read_jsonl(result["windows_file"])),list(read_jsonl(result["events_file"]))


def test_distinct_events_have_context_and_do_not_assert_thought(tmp_path):
    r=fixture(tmp_path,[(.1,.3,"Well,"),(.4,.6,"uh"),(1.1,1.3,"I"),(1.4,1.6,"I"),
                        (1.7,1.9,"mean"),(2.1,2.3,"I"),(2.4,2.6,"want"),(2.7,2.9,"um"),
                        (3,3.2,"I"),(3.3,3.5,"need"),(3.6,3.8,"maybe"),(4,4.2,"if"),
                        (4.3,4.5,"definitely"),(6,6.2,"let"),(6.3,6.5,"me"),(6.6,6.8,"think")],
              speech=((0,.6),(1,4.6),(6,10)))
    result,rows,events=run(tmp_path,r)
    types={e["type"] for e in events}
    assert {"silent_pause","filled_pause_candidate","immediate_repetition_candidate",
            "repair_cue_candidate","restart_candidate","tentative_phrase_candidate",
            "conditional_phrase_candidate","committed_phrase_candidate","metadiscursive_phrase_candidate"}<=types
    assert next(e for e in events if e["type"]=="repair_cue_candidate")["context_after"]
    assert all(e["status"].startswith(("draft","computed")) for e in events)
    assert result["metadata"]["measurement_accuracy_verified"] is False
    assert rows[0]["features"]["self_directed_talk_count"] is None
    assert rows[0]["features"]["substantive_answer_onset_s"] is None


def test_no_event_is_valid_zero_but_no_event_duration_is_not_zero(tmp_path):
    result,rows,_=run(tmp_path,fixture(tmp_path,[(1,1.2,"hello"),(2,2.2,"world.")]))
    row=rows[0]
    assert row["features"]["filled_pause_count"]==0
    assert row["qualification"]["filled_pause_count"]
    assert row["features"]["filled_pause_duration_median_s"] is None
    assert not row["qualification"]["filled_pause_duration_median_s"]
    assert row["qualification_reasons"]["filled_pause_duration_median_s"]=="no_event_opportunity"
    assert row["features"]["filled_pause_per_100_tokens"] is None
    for row in rows:
        assert set(row["features"])==set(FEATURE_DEFINITIONS)==set(row["qualification"])==set(row["valid_fraction"])
        for name,value in row["features"].items():
            if value is not None:
                assert row["qualification"][name] and row["valid_fraction"][name]>0 and math.isfinite(value)
            else:assert name in row["missing_reasons"]
    assert result["metadata"]["feature_coverage"]["filled_pause_count"]["numeric_fraction_of_qualifying"]==1


def test_missing_ASR_does_not_turn_into_zero_lexical_events(tmp_path):
    r=fixture(tmp_path,[(1,1.3,"um")],speech=((0,1),(2,10)))
    r["audio"]["asr_status"]="unavailable"
    _,rows,_=run(tmp_path,r)
    assert rows[0]["features"]["filled_pause_count"] is None
    assert rows[0]["features"]["silent_pause_count"]==1
    assert not rows[0]["qualification"]["repair_cue_candidate_count"]


def test_no_pause_or_sequence_across_unknown_audio_gap(tmp_path):
    r=fixture(tmp_path,[(1.3,1.6,"I"),(3.1,3.4,"I")],speech=((0,1),(4,5)),valid=((0,2),(3,5)),seconds=5)
    _,rows,events=run(tmp_path,r)
    assert not any(e["type"] in {"silent_pause","immediate_repetition_candidate"} for e in events)
    assert rows[0]["features"]["silent_pause_count"]==0  #80% valid source, complete observed gaps only


def test_pause_full_duration_onset_assignment_and_overlap_are_distinct(tmp_path):
    _,rows,events=run(tmp_path,fixture(tmp_path,speech=((0,4.8),(5.8,10))))
    pause=next(e for e in events if e["type"]=="silent_pause")
    assert pause["duration_s"]==pytest.approx(1)
    assert rows[0]["features"]["silent_pause_duration_median_s"]==pytest.approx(1)
    assert rows[0]["features"]["silent_pause_fraction"]==pytest.approx(.2/5)
    assert rows[1]["features"]["silent_pause_fraction"]==pytest.approx(.8/5)
    assert rows[1]["features"]["silent_pause_count"]==0
    assert rows[1]["features"]["silent_pause_duration_median_s"] is None


def test_pitch_slope_never_bridges_unvoiced_runs(tmp_path):
    r=fixture(tmp_path,[(.1,.8,"hello")],speech=((0,1),(2,5)),seconds=5,pitch=lambda t:100 if t<1 else 200)
    _,rows,events=run(tmp_path,r)
    assert rows[0]["features"]["f0_contiguous_slope_median_st_per_s"]==pytest.approx(0,abs=1e-8)
    assert rows[0]["features"]["f0_speech_range_semitones"]==pytest.approx(12)
    candidates=[e for e in events if e["type"]=="prolongation_acoustic_candidate"]
    assert candidates and "no independent phone segmentation" in candidates[0]["interpretation"]


def test_unvoiced_is_missing_pitch_and_can_have_speech_level(tmp_path):
    _,rows,_=run(tmp_path,fixture(tmp_path,[(1,1.5,"hello")],pitch=None))
    assert rows[0]["features"]["f0_speech_median_hz"] is None
    assert not rows[0]["qualification"]["f0_speech_median_hz"]
    assert rows[0]["features"]["speech_rms_dbfs_median"]==pytest.approx(-20)


def test_prompt_latency_skips_ongoing_prompt_VAD_run(tmp_path):
    r=fixture(tmp_path,[(.5,1,"Question?"),(4,4.3,"Answer")],speech=((0,2.2),(4,6)))
    r["admission"]={"selection":"after_automatically_matched_initial_prompt","prompt_match":{"end":2}}
    _,rows,events=run(tmp_path,r)
    e=next(e for e in events if e["type"]=="matched_prompt_to_vocalization")
    assert e["latency_s"]==2
    assert rows[0]["features"]["matched_prompt_to_vocalization_s"]==2
    assert "no diarization" in e["evidence"]


def test_initial_missing_audio_censors_region_latency_but_not_later_prompt_interval(tmp_path):
    r=fixture(tmp_path,[(1,1.3,"Question?"),(4,4.3,"Answer")],speech=((1,2),(4,6)),valid=((.5,10),))
    r["admission"]={"selection":"after_automatically_matched_initial_prompt","prompt_match":{"end":2}}
    _,rows,_=run(tmp_path,r)
    assert rows[0]["features"]["first_vocalization_from_region_start_s"] is None
    assert rows[0]["features"]["matched_prompt_to_vocalization_s"]==2


def test_partial_word_restart_distinct_from_uninterrupted_repetition(tmp_path):
    _,_,events=run(tmp_path,fixture(tmp_path,[(1,1.2,"th-"),(1.3,1.5,"the"),(2,2.2,"very"),(2.3,2.5,"very")]))
    restarts=[e for e in events if e["type"]=="restart_candidate"]
    assert len(restarts)==1 and restarts[0]["restart_rule"]=="rendered_cutoff_prefix_continuation"
    assert len([e for e in events if e["type"]=="immediate_repetition_candidate"])==1


def test_exact_windows_and_no_partial_final_window(tmp_path):
    r=fixture(tmp_path,seconds=11)
    result,rows,_=run(tmp_path,r,windows=[{"start":5,"end":10}])
    assert [(x["start"],x["end"]) for x in rows]==[(5,10)]
    assert result["metadata"]["window_count"]==1
    r2=fixture(tmp_path/"other",seconds=11)
    _,rows2,_=run(tmp_path/"other",r2)
    assert [(x["start"],x["end"]) for x in rows2]==[(0,5),(5,10)]


def test_window_and_output_guard(tmp_path):
    r=fixture(tmp_path)
    with pytest.raises(ValueError,match="outside"):
        derive_research_speech(r,tmp_path/"bad",windows=[[5,11]])
    with pytest.raises(ValueError,match="Duplicate"):
        derive_research_speech(r,tmp_path/"bad",windows=[[0,5],[0,5]])
    with pytest.raises(ValueError,match="raw input"):
        derive_research_speech(r,tmp_path/"raw")
    assert not (tmp_path/"bad").exists()


def test_nonenglish_does_not_fabricate_English_lexical_absence(tmp_path):
    r=fixture(tmp_path,[(1,1.3,"maybe")]);r["audio"]["metadata"]["asr"]["language"]="fr"
    _,rows,events=run(tmp_path,r)
    assert rows[0]["features"]["tentative_phrase_candidate_count"] is None
    assert not any(e["type"]=="tentative_phrase_candidate" for e in events)


def test_missing_language_is_not_assumed_to_be_English(tmp_path):
    r=fixture(tmp_path,[(1,1.3,"maybe")]);r["audio"]["metadata"]={}
    _,rows,_=run(tmp_path,r)
    assert rows[0]["features"]["tentative_phrase_candidate_count"] is None


def test_pause_boundary_rate_uses_same_boundary_anchor_as_denominator(tmp_path):
    words=[(4.5,4.9,"Done."),(6.1,6.3,"Next"),(6.4,6.6,"one"),(6.7,6.9,"two"),(7,7.2,"three")]
    r=fixture(tmp_path,words,speech=((0,5.1),(6,10)))
    _,rows,_=run(tmp_path,r)
    assert rows[0]["features"]["silent_pause_count"]==0  # onset5.1 belongs to second window
    assert rows[1]["features"]["silent_pause_count"]==1
    assert rows[0]["features"]["pause_per_100_asr_sentence_boundaries"]==100
    assert rows[1]["features"]["pause_per_100_asr_sentence_boundaries"] is None


def test_multi_token_ASR_record_has_one_punctuation_boundary(tmp_path):
    r=fixture(tmp_path,[(1,1.4,"all done."),(2.1,2.5,"Next")],speech=((0,1.5),(2,10)))
    _,rows,_=run(tmp_path,r)
    assert rows[0]["opportunities"]["asr_sentence_boundaries"]==1
    assert rows[0]["features"]["pause_per_100_asr_sentence_boundaries"]==100


def test_missing_acoustic_track_does_not_invalidate_lexical_channel(tmp_path):
    r=fixture(tmp_path,[(1,1.3,"um")]);r["all_content"]["acoustics"]["tracks_file"]=str(tmp_path/"absent.gz")
    result,rows,_=run(tmp_path,r)
    assert result["status"]=="partial"
    assert rows[0]["features"]["filled_pause_count"]==1
    assert rows[0]["features"]["f0_speech_median_hz"] is None


def uncertain_asr(tmp_path, receipt, *, unresolved=None, segments=((6,7),)):
    unresolved = [{"start":6.4,"end":6.4,"word":" And","probability":.8}] if unresolved is None else unresolved
    path=tmp_path/"raw"/"untimed.jsonl.gz"
    segment_path=tmp_path/"raw"/"segments.jsonl.gz"
    write_jsonl(path,unresolved)
    write_jsonl(segment_path,[{"start":a,"end":b,"text":"draft segment"} for a,b in segments])
    receipt['audio'].update(asr_status='complete_with_untimed_words',untimed_words_file=str(path),
                            transcript_segments_file=str(segment_path))
    receipt['audio']['metadata']['untimed_word_count']=len(unresolved)
    return receipt


def test_untimed_word_masks_only_its_segment_windows_preserves_physical_channels(tmp_path):
    r=fixture(tmp_path,[(1,1.2,'um'),(5.2,5.4,'maybe'),(8,8.2,'if'),(11,11.2,'um')],seconds=15,speech=((0,15),),valid=((0,15),))
    r=uncertain_asr(tmp_path,r)
    result,rows,events=run(tmp_path,r)
    assert result['status']=='complete'
    assert [x['features']['filled_pause_count'] for x in rows]==[1,None,1]
    assert [x['qualification']['filled_pause_count'] for x in rows]==[True,False,True]
    assert rows[1]['qualification_reasons']['filled_pause_count']=='ASR_timing_uncertainty_in_containing_segment'
    assert all(x['features']['f0_speech_median_hz']==100 for x in rows)
    assert all(x['features']['silent_pause_count']==0 for x in rows)
    assert all(x['qualification']['f0_speech_median_hz'] for x in rows)
    meta=result['metadata']['asr_uncertainty']
    assert meta['uncertain_segment_intervals']==[[6,7]]
    assert meta['untimed_word_count']==meta['localized_word_count']==1
    assert meta['ASR_masked_requested_windows']==meta['uncertain_overlap_requested_windows']==1
    assert meta['source_execution_completed'] and not meta['timing_imputed']
    saved=list(read_jsonl(result['asr_uncertainty_file']))
    assert saved[0]['raw_untimed_word']=={'start':6.4,'end':6.4,'word':' And','probability':.8}
    assert saved[0]['word_timing_imputed'] is False
    assert result['metadata']['input_provenance']['untimed_words']['sha256']
    assert result['metadata']['input_provenance']['transcript_segments']['sha256']


def test_uncertainty_splits_lexical_repetitions_repairs_and_prompt_latencies(tmp_path):
    r=fixture(tmp_path,[(5.1,5.2,'I'),(5.3,5.5,'mean'),(5.7,5.9,'I'),(7.1,7.3,'I'),(11,11.2,'safe')],
              seconds=15,speech=((0,6),(7,15)),valid=((0,15),))
    r=uncertain_asr(tmp_path,r)
    r['admission']={'selection':'after_automatically_matched_initial_prompt','prompt_match':{'end':6.1}}
    _,rows,events=run(tmp_path,r)
    assert not any(e['type']=='immediate_repetition_candidate' for e in events)
    # The repair resumes before uncertainty, but must not borrow context after it.
    repair=next(e for e in events if e['type']=='repair_cue_candidate')
    assert repair['resumption_start']==5.7
    assert repair['context_after']=='i'
    assert not any(e['type']=='matched_prompt_to_first_token' for e in events)
    # This is a physical VAD onset against the saved prompt boundary, independently observed.
    assert any(e['type']=='matched_prompt_to_vocalization' for e in events)


def test_repair_resumption_never_crosses_uncertain_segment(tmp_path):
    r=uncertain_asr(tmp_path,fixture(tmp_path,[(5.2,5.4,'I'),(5.5,5.8,'mean'),(7.1,7.3,'answer')]))
    _,_,events=run(tmp_path,r)
    repair=next(e for e in events if e['type']=='repair_cue_candidate')
    assert repair['resumption_start'] is None and repair['resumption_gap_s'] is None


@pytest.mark.parametrize('unresolved,segments',[
    ([{'start':None,'end':None,'word':'unknown'}],((6,7),)),
    ([{'start':8.,'end':8.,'word':'outside'}],((6,7),)),
    ([{'start':6.5,'end':6.4,'word':'reversed'}],((6,7),)),
    ([{'start':6.4,'end':6.4,'word':'missing segment'}],()),
])
def test_unlocalizable_untimed_words_globally_abstain_asr_without_discarding_source(tmp_path,unresolved,segments):
    r=uncertain_asr(tmp_path,fixture(tmp_path,[(1,1.3,'um'),(8,8.3,'maybe')]),unresolved=unresolved,segments=segments)
    result,rows,events=run(tmp_path,r)
    assert result['status']=='complete'
    assert result['metadata']['asr_uncertainty']['global_mask']
    assert all(x['features']['filled_pause_count'] is None for x in rows)
    assert all(x['qualification_reasons']['filled_pause_count']=='ASR_timing_uncertainty_global' for x in rows)
    assert all(x['features']['f0_speech_median_hz']==100 for x in rows)
    assert not any(e['type'] in {'filled_pause_candidate','tentative_phrase_candidate'} for e in events)


def test_source_reports_unresolved_words_but_file_missing_or_empty_masks_globally(tmp_path):
    r=fixture(tmp_path,[(1,1.3,'um')])
    r['audio']['asr_status']='complete_with_untimed_words'
    result,rows,_=run(tmp_path,r)
    assert result['metadata']['asr_uncertainty']['global_mask']
    assert all(x['features']['filled_pause_count'] is None for x in rows)
    assert result['status']=='complete'


def test_uncertain_anchor_on_shared_boundary_masks_both_containing_segments(tmp_path):
    r=uncertain_asr(tmp_path,fixture(tmp_path,[(1,1.3,'um'),(8,8.3,'maybe')]),
                    unresolved=[{'start':5.,'end':5.,'word':'boundary'}],segments=((4,5),(5,6)))
    result,rows,_=run(tmp_path,r)
    assert result['metadata']['asr_uncertainty']['uncertain_segment_intervals']==[[4,6]]
    assert all(x['features']['filled_pause_count'] is None for x in rows)


def test_failed_asr_never_emits_lexical_events_despite_existing_timed_file(tmp_path):
    r=fixture(tmp_path,[(1,1.3,'um'),(2,2.3,'maybe')]);r['audio']['asr_status']='failed'
    result,rows,events=run(tmp_path,r)
    assert result['status']=='partial'
    assert all(x['features']['filled_pause_count'] is None for x in rows)
    assert not any(e['type'] in {'filled_pause_candidate','tentative_phrase_candidate','prolongation_acoustic_candidate'} for e in events)


def test_pause_asr_context_after_local_uncertainty_uses_new_contiguous_span(tmp_path):
    r=uncertain_asr(tmp_path,fixture(tmp_path,[(10.4,10.8,'Done.'),(11.6,11.8,'Next')],
                                    seconds=15,speech=((0,11),(11.5,15)),valid=((0,15),)))
    _,rows,events=run(tmp_path,r)
    pause=next(e for e in events if e['type']=='silent_pause')
    assert pause['position_candidate']=='asr_sentence_boundary_candidate'
    assert rows[2]['features']['pause_per_100_asr_sentence_boundaries']==100
