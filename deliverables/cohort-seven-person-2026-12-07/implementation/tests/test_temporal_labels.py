import hashlib
import json
from pathlib import Path

import pytest

from pilot_features.common import read_jsonl, write_json, write_jsonl, sha256
from pilot_features.temporal_labels import prepare_temporal_labels, window_report_targets, DEFAULT_LABELS


def report(label, a, b, uncertain=False, id='r'):
    return {'id':id,'labelID':label,'labelText':DEFAULT_LABELS.get(label,label),'start':a,'end':b,'isUncertain':uncertain}


def test_overlaps_independent_not_softmax_or_double_counted():
    r=[report('a',0,4),report('a',1,3,id='duplicate-overlap'),report('b',2,5)]
    x=window_report_targets(0,5,r,['a','b','c'])
    assert x['target_fractions']=={'a':.8,'b':.6,'c':0}
    assert sum(x['target_fractions'].values())==pytest.approx(1.4)
    assert x['observed_label_sets']==[['a'],['a','b'],['b']]
    assert x['report_coverage']['substantive_known_seconds']==5


def test_unknown_gaps_and_uncertainty_not_negative_examples():
    for r in [[],[report('uncertain',0,5,True)],[report('a',0,3.99)]]:
        x=window_report_targets(0,5,r,['a','b'])
        assert x['target_fractions']=={'a':None,'b':None}
        assert not any(x['target_masks'].values())
    x=window_report_targets(0,5,[report('a',0,4),report('uncertain',4,5,True)],['a','b'])
    assert x['target_fractions']=={'a':1,'b':0}
    assert x['report_coverage']['uncertain_only_seconds']==1
    assert x['report_coverage']['unreported_unknown_seconds']==0


def test_half_open_boundary_no_double_assign_or_leading_window_label():
    reports=[report('a',5,10)]
    assert window_report_targets(0,5,reports,['a'])['target_fractions']['a'] is None
    assert window_report_targets(5,10,reports,['a'])['target_fractions']['a']==1


def test_report_segmentation_preserves_gaps_and_uncertainty_conflict():
    x=window_report_targets(0,5,[report('a',0,4),report('uncertain',3,5,True)],['a'])
    assert x['target_fractions']['a']==1
    assert x['report_coverage']['uncertain_only_seconds']==1
    assert x['report_coverage']['uncertain_and_substantive_seconds']==1
    assert x['report_segments'][-1]['knowledge_status']=='uncertain_only'


@pytest.mark.parametrize('bad',[
    {'labelID':'a','start':False,'end':5,'isUncertain':False},
    {'labelID':'a','start':0,'end':float('inf'),'isUncertain':False},
    {'labelID':'a','start':0,'end':5},
    {'labelID':'uncertain','start':0,'end':5,'isUncertain':False},
])
def test_invalid_report_rejected(bad):
    with pytest.raises(ValueError):window_report_targets(0,5,[bad],['a'])


def fixture_run(tmp_path, *, reports=None, role='interview'):
    root=tmp_path/'research';parent=tmp_path/'parent';parent.mkdir();root.mkdir()
    reports=[report('taking-in',0,5)] if reports is None else reports
    source={'sha256':'a'*64,'path':'recordings/source.mov','size_bytes':123}
    ref={'participant_id':'p1','response_id':'r1','question_id':'q1','role':role,'archive':'archive.zip','relative_file':'recordings/source.mov'}
    digest=hashlib.sha256(json.dumps(reports,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    context={**ref,'assigned_condition':'unassisted','assignment_source':'researcherAssigned','participant_reports_sha256':digest}
    receipt={'source':source,'export_reference':ref,'response_context':context,'participant_reports':reports}
    write_json(parent/'extraction.json',receipt)
    artifacts={'qa/quality_report.json':{'source':source,'export_reference':ref},
               'expanded/quality.json':{'source_metadata':context},'media.json':{'container_duration_seconds':10}}
    for name,value in artifacts.items():write_json(parent/name,value)
    manifest={'format':'interview-derived-artifacts-v1','files':{name:{'sha256':sha256(parent/name),'size':(parent/name).stat().st_size} for name in artifacts}}
    write_json(parent/'derived_manifest.json',manifest)
    write_json(root/'run.json',{'status':'complete','recordings':[{'parent_receipt':str(parent/'extraction.json'),
        'parent_receipt_sha256':sha256(parent/'extraction.json'),'source_sha256':source['sha256']}]})
    rows=[{**{k:ref[k] for k in ['participant_id','response_id','question_id','role']},'source_sha256':source['sha256'],
        'start':a,'end':a+5,'analysis_selected':a==5,'features':{'measurement':a+1},
        'participant_reports':[]} for a in [0,5]]
    write_jsonl(root/'all_source_windows.jsonl.gz',rows)
    return root,parent


def test_full_parent_reports_recover_unselected_windows_and_preserve_six_schema(tmp_path):
    root,parent=fixture_run(tmp_path)
    result=prepare_temporal_labels(root,tmp_path/'targets')
    rows=list(read_jsonl(result['rows_file']))
    assert rows[0]['analysis_selected'] is False
    assert rows[0]['target_fractions']['taking-in']==1
    assert rows[1]['target_fractions']['taking-in'] is None
    assert rows[0]['features']=={'measurement':1}
    assert rows[0]['assigned_condition']=='unassisted'
    assert rows[0]['groups']['response']=='r1'
    schema=json.loads(Path(result['labels_file']).read_text())
    assert len(schema['labels'])==6
    assert schema['observed_label_ids']==['taking-in']
    assert rows[0]['target_fractions']['following'] is None and rows[0]['target_masks']['following'] is False
    assert result['support']['following']['support_status']=='unsupported_no_positive_report_events'
    assert result['support']['taking-in']['report_events']==1
    assert result['support']['taking-in']['clips_with_reports']==1
    assert result['window_report_summaries_used'] is False


def test_noninterview_retained_for_inference_only(tmp_path):
    root,_=fixture_run(tmp_path,role='reading')
    result=prepare_temporal_labels(root,tmp_path/'targets')
    assert list(read_jsonl(result['rows_file']))==[]
    rows=list(read_jsonl(result['inference_rows_file']))
    assert len(rows)==2 and all(v is None for v in rows[0]['target_fractions'].values())
    assert rows[0]['target_mask_reason']=='noninterview_inference_only'


def test_unsealed_receipt_report_tamper_rejected_even_if_run_pointer_updated(tmp_path):
    root,parent=fixture_run(tmp_path)
    p=parent/'extraction.json';d=json.loads(p.read_text());d['participant_reports'][0]['end']=4;write_json(p,d)
    run=json.loads((root/'run.json').read_text());run['recordings'][0]['parent_receipt_sha256']=sha256(p);write_json(root/'run.json',run)
    with pytest.raises(ValueError,match='report.*digest'):prepare_temporal_labels(root,tmp_path/'targets')


def test_assignment_or_qa_source_tamper_rejected(tmp_path):
    root,parent=fixture_run(tmp_path)
    p=parent/'expanded/quality.json';d=json.loads(p.read_text());d['source_metadata']['assigned_condition']='assisted';write_json(p,d)
    with pytest.raises(ValueError,match='Sealed reference binding changed'):prepare_temporal_labels(root,tmp_path/'targets')


def test_identity_cannot_move_between_source_and_window(tmp_path):
    root,parent=fixture_run(tmp_path)
    p=root/'all_source_windows.jsonl.gz';rows=list(read_jsonl(p));rows[0]['participant_id']='wrong';write_jsonl(p,rows)
    with pytest.raises(ValueError,match='Window metadata'):prepare_temporal_labels(root,tmp_path/'targets')


def test_metadata_predictor_leak_and_duplicate_windows_rejected(tmp_path):
    root,_=fixture_run(tmp_path);p=root/'all_source_windows.jsonl.gz';rows=list(read_jsonl(p));rows[0]['features']['assigned_condition']=0;write_jsonl(p,rows)
    with pytest.raises(ValueError,match='metadata cannot be predictors'):prepare_temporal_labels(root,tmp_path/'targets')
    rows[0]['features'].pop('assigned_condition');write_jsonl(p,[rows[0],rows[0]])
    with pytest.raises(ValueError,match='Duplicate source-time'):prepare_temporal_labels(root,tmp_path/'targets')
