from pathlib import Path
import copy
import json

import pytest

from pilot_features.common import read_jsonl, write_jsonl
from pilot_features.research_activity import derive_research_activity, FEATURE_NAMES


def receipt(tmp_path):
    samples = tmp_path/'frames.jsonl.gz'
    write_jsonl(samples,[{'t':float(t),'end':float(t+1),'face_valid':False} for t in range(10)])
    return {'source':{'sha256':'a'*64}, 'regions':[[0,10]],
        'response_context':{'role':'reading','question_id':'reading-comparison'},
        'audio':{'status':'complete','vad_status':'complete','valid_intervals':[[0,10]],'speech_intervals':[[1,3],[4.6,5.9],[7,8]]},
        'visual':{'status':'complete','samples_file':str(samples)},
        'admission':{'status':'complete','excluded_intervals':[[0,1]],'independent_review':False,
                     'prompt_match':{'start':.2,'end':.8}}}


def reference(r, events, valid=None):
    r['research_activity_reference']={'status':'complete','independent_reference':True,'reviewed':True,
        'timebase':'clip_source_seconds','source_sha256':r['source']['sha256'],
        'valid_intervals':[[0,10]] if valid is None else valid,'events':events}
    return r


def event(a,b,kind='typing',evidence='direct_visual'):
    return {'type':kind,'start':a,'end':b,'evidence':evidence,'verified':True,'reference_id':f'e-{a}-{b}'}


def run(r,tmp_path,windows=None,**kwargs):
    out=derive_research_activity(r,tmp_path/'result',windows=windows or [{'start':0,'end':5},{'start':5,'end':10}],**kwargs)
    return out,list(read_jsonl(out['windows_file'])),list(read_jsonl(out['events_file']))


def test_assigned_reading_and_self_reports_never_become_activity(tmp_path):
    r=receipt(tmp_path)
    r['participant_reports']=[{'labelText':'Reading','start':0,'end':10,'isUncertain':False}]
    r['objects']=[{'label':'book','start':0,'end':10}]
    out,rows,events=run(r,tmp_path)
    assert out['status']=='complete' and events==[]
    assert rows[0]['context']['assigned_reading_task'] is True
    assert rows[0]['context']['source_speech_fraction']==pytest.approx(2.4/5)
    for row in rows:
        assert set(row['features'])==set(FEATURE_NAMES)
        assert all(v is None for v in row['features'].values())
        assert not any(row['qualification'].values())
        assert set(row['missing_reasons'].values())=={'direct_material_activity_not_observed'}
    assert out['metadata']['participant_reports_used'] is False
    assert out['metadata']['context_fields_are_predictors'] is False
    assert out['metadata']['measurement_accuracy_verified'] is False
    assert all(out['metadata']['family_blocked_reasons'][x] for x in ['FE13','FE14','FE15'])


def test_observed_absence_is_zero_but_overlap_has_no_opportunity(tmp_path):
    r=reference(receipt(tmp_path),[])
    _,rows,_=run(r,tmp_path)
    assert rows[0]['features']['material_activity_fraction']==0
    assert rows[0]['qualification']['material_activity_fraction']
    assert rows[0]['features']['material_speech_overlap_fraction'] is None
    assert rows[0]['qualification_reasons']['material_speech_overlap_fraction']=='no_material_activity_opportunity'


def test_direct_activity_union_not_double_counted(tmp_path):
    r=reference(receipt(tmp_path),[event(0,4),event(2,5,'writing')])
    _,rows,_=run(r,tmp_path)
    assert rows[0]['features']['material_activity_fraction']==1
    assert rows[0]['features']['material_speech_overlap_fraction']==pytest.approx(2.4/5)
    assert rows[0]['features']['material_speech_suspensions_per_minute']==0


def test_audio_missing_opportunity_not_silent_activity(tmp_path):
    r=reference(receipt(tmp_path),[event(0,5)])
    r['audio']['valid_intervals']=[[0,4]]
    r['audio']['speech_intervals']=[[0,4]]
    _,rows,_=run(r,tmp_path)
    assert rows[0]['features']['material_speech_overlap_fraction']==1  # denominator known4s, not unknown5s
    assert rows[0]['valid_fraction']['material_speech_overlap_fraction']==.8
    r['audio']['valid_intervals']=[[0,3.9]]
    _,rows,_=run(r,tmp_path)
    assert rows[0]['features']['material_speech_overlap_fraction'] is None
    assert rows[0]['features']['material_activity_fraction']==1


def test_whole_source_gap_survives_window_edge_and_tagging(tmp_path):
    r=reference(receipt(tmp_path),[event(0,4.5),event(6.2,10)])
    _,rows,events=run(r,tmp_path,regions=[[5,10]])
    assert rows[0]['features']['material_speech_suspensions_per_minute']==12
    assert rows[1]['features']['material_resumption_after_speech_lag_median_s']==pytest.approx(.3)
    assert rows[0]['features']['material_resumption_after_speech_lag_median_s'] is None
    gap=next(x for x in events if x['type']=='material_activity_gap_with_speech_candidate')
    assert gap['start']==4.5 and gap['end']==6.2
    assert gap['response_admission']=='partial'
    assert any(x['response_admission']=='outside' for x in events)
    assert rows[0]['context']['selected_response_overlap_fraction']==0


def test_no_gap_bridge_through_unobserved_reference(tmp_path):
    r=reference(receipt(tmp_path),[event(0,4.5),event(6.2,10)],[[0,4.5],[6.2,10]])
    _,_,events=run(r,tmp_path)
    assert not any(x['type']=='material_activity_gap_with_speech_candidate' for x in events)


def test_incomplete_vad_cannot_be_zero_overlap(tmp_path):
    r=reference(receipt(tmp_path),[event(0,10)])
    r['audio']['vad_status']='partial'
    _,rows,events=run(r,tmp_path)
    assert rows[0]['features']['material_speech_overlap_fraction'] is None
    assert rows[0]['context']['source_speech_fraction'] is None
    assert rows[0]['features']['material_activity_fraction']==1
    assert not any(x['type']=='material_activity_gap_with_speech_candidate' for x in events)


def test_failed_visual_stale_samples_not_channel_coverage(tmp_path):
    r=receipt(tmp_path);r['visual']['status']='failed'
    _,rows,_=run(r,tmp_path)
    assert rows[0]['context']['source_decoded_image_fraction'] is None
    assert rows[0]['context']['speech_and_decoded_image_overlap_fraction'] is None


def test_decoded_frame_not_face_or_material_visibility(tmp_path):
    _,rows,_=run(receipt(tmp_path),tmp_path)
    assert rows[0]['context']['source_decoded_image_fraction']==1
    assert rows[0]['features']['material_activity_fraction'] is None
    assert rows[0]['context']['speech_and_decoded_image_overlap_fraction']==pytest.approx(2.4/5)


def test_no_verified_reference_treats_complete_events_as_unknown(tmp_path):
    r=reference(receipt(tmp_path),[event(0,10)])
    r['research_activity_reference']['independent_reference']=False
    _,rows,events=run(r,tmp_path)
    assert all(x is None for x in rows[0]['features'].values()) and events==[]


@pytest.mark.parametrize('change', ['source','timebase','event_evidence','event_validity'])
def test_invalid_reference_contract_rejected(tmp_path,change):
    r=reference(receipt(tmp_path),[event(0,10)])
    if change=='source':r['research_activity_reference']['source_sha256']='b'*64
    elif change=='timebase':r['research_activity_reference']['timebase']='wall_clock'
    elif change=='event_evidence':r['research_activity_reference']['events'][0]['evidence']='participant_self_report'
    else:r['research_activity_reference']['valid_intervals']=[[1,10]]
    with pytest.raises(ValueError):run(r,tmp_path)


def test_duplicate_and_boolean_windows_rejected(tmp_path):
    r=receipt(tmp_path)
    with pytest.raises(ValueError):run(r,tmp_path,[{'start':0,'end':5},{'start':0,'end':5}])
    with pytest.raises(ValueError):run(r,tmp_path,[{'start':False,'end':5}])


def test_default_windows_loaded_and_receipt_path_supported(tmp_path):
    r=receipt(tmp_path);p=tmp_path/'primary.jsonl.gz'
    write_jsonl(p,[{'start':5,'end':10,'features':{'unrelated':99}}])
    r['expanded']={'windows_file':str(p)};rp=tmp_path/'extraction.json';rp.write_text(json.dumps(r))
    out=derive_research_activity(rp,tmp_path/'path-result')
    row=next(read_jsonl(out['windows_file']))
    assert row['start']==5 and row['end']==10
    assert 'unrelated' not in row['features']
    assert out['metadata']['input_receipt']==str(rp.resolve())


def test_nullable_prompt_match_is_unavailable_context_not_crash(tmp_path):
    r=receipt(tmp_path)
    r['admission']['prompt_match']=None
    _,rows,_=run(r,tmp_path)
    assert rows[0]['context']['recognized_prompt_match_overlap_fraction'] is None
    assert rows[0]['context']['known_prompt_exclusion_fraction']==.2
