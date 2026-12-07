"""Rule-refresh copy/provenance controls; no neural models or media decode."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

from pilot_features.common import read_jsonl,seal_artifacts,sha256,verify_artifacts,write_json,write_jsonl

DRAFT=Path(__file__).resolve().parents[2]/'scripts/audit/refresh-draft.py'
spec=importlib.util.spec_from_file_location('interview_refresh_draft',DRAFT)
refresh=importlib.util.module_from_spec(spec);spec.loader.exec_module(refresh)


def component(root,name,regions,*,status='complete',events=True):
    folder=root/name;folder.mkdir(parents=True,exist_ok=True)
    window_path=folder/'windows.jsonl.gz'
    rows=[{'start':5,'end':10,'features':{name.replace('/','_')+'_measure':.1},
           'valid_fraction':{name.replace('/','_')+'_measure':1.},'missing_reasons':{}}]
    write_jsonl(window_path,rows)
    result={'status':status,'windows_file':str(window_path.resolve()),'metadata':{'nested':{'raw_file':str((root/'visual/raw.jsonl.gz').resolve())}}}
    if events:
        path=folder/'events.jsonl.gz'
        values=[{'type':'answer_candidate','start':7,'end':8}]
        if regions==[[0.,10.]]:values.insert(0,{'type':'prefix_candidate','start':1,'end':2})
        write_jsonl(path,values);result['events_file']=str(path.resolve())
    return result


@pytest.fixture
def setup_refresh(tmp_path,monkeypatch):
    frozen=tmp_path/'frozen';frozen.mkdir()
    for name in ('common.py','visual_events.py','runner.py','cli.py','features.py','audio.py'):
        (frozen/name).write_text('# frozen original '+name+'\n')
    current=tmp_path/'current';shutil.copytree(frozen,current)
    (current/'visual_events.py').write_text('# updated bookending rule\n')
    (current/'runner.py').write_text('# updated metadata fingerprint orchestration\n')
    (current/'refresh.py').write_text('# new rule refresh orchestration\n')
    monkeypatch.setattr(refresh,'CURRENT_PACKAGE_DIR',current)
    root=tmp_path/'parent';root.mkdir()
    for name in ('visual','openface','audio','gesture_tracks','ez'):
        write_jsonl(root/name/'raw.jsonl.gz',[{'t':0.,'end':.1,'opaque_reference':str(root/'original-path-kept-in-raw')}])
    primary={'start':5.,'end':10.,'features':{'speech_fraction':.5},'valid_fraction':{'speech_fraction':1.},'missing_reasons':{}}
    write_jsonl(root/'windows.jsonl.gz',[primary])
    write_json(root/'media.json',{'container_duration_seconds':10.})
    selected=[[5.,10.]]
    comps={name:component(root,name,selected,status='ok' if name=='openface_summaries' else 'complete',events=name!='openface_summaries')
           for name in ('visual_events','gestures','acoustics','language','openface_summaries','ez')}
    for name in ('visual','openface','audio','gesture_tracks'):
        comps[name]={'status':'ok' if name=='openface' else 'complete','samples_file':str((root/name/'raw.jsonl.gz').resolve())}
    native={name:component(root,'all_content/'+name,[[0.,10.]],events=name!='openface_summaries')
            for name in ('visual_events','gestures','acoustics','language','openface_summaries')}
    (root/'qa').mkdir()
    (root/'qa/contact_sheet.jpg').write_bytes(b'opaque inherited source-view image')
    contact={'status':'complete','image_file':str((root/'qa/contact_sheet.jpg').resolve()),'frames':[{'requested_t':1.,'decoded_t':1.}]}
    write_json(root/'qa/contact_sheet.json',contact)
    source={'sha256':'a'*64,'path':'recordings/source.mov'}
    reference={'participant_id':'source-person','response_id':'source-response','question_id':'q1','role':'interview'}
    quality={'status':'complete','source':source,'export_reference':reference,'all_requested_engines_executed':True,
             'component_statuses':{name:comps[name]['status'] for name in ('visual','openface','audio','visual_events','gesture_tracks','gestures','openface_summaries','acoustics','language','ez')}}
    write_json(root/'qa/quality_report.json',quality)
    record={'suite_version':'interview-video-suite-v2','profile':'full','scope':'full_clip','source':source,
            'code_fingerprint':refresh._package_snapshot(frozen)['code_fingerprint'],'extractors_completed':True,'suite_steps_finished':True,
            'implementation_unchanged_during_run':True,'source_unchanged_during_extraction':True,'measurement_accuracy_verified':False,
            'configuration':{'profile':'full','max_seconds':None,'visual_stride':1,'asr':True,'context':{'annotation_count':1}},
            'response_context':{'annotation_count':1},'regions':selected,'regions_reviewed':False,'all_content':native,
            'quality':quality,'contact_sheet':contact,'export_reference':reference,
            'participant_reports':[{'start':5.2,'end':6.2,'labelID':'working-out','labelText':'Working out','isUncertain':False}],
            'admission':{'status':'complete','regions':selected,'selection':'control_prompt_exclusion'},
            'transcript_review':{'status':'prepared'},'started_utc':'2026-12-06T20:00:00+00:00',
            'completed_utc':'2026-12-06T20:01:00+00:00','elapsed_seconds':60.,**comps}
    record['expanded']=component(root,'expanded',selected)
    record['expanded']['csv_file']=str((root/'expanded/old.csv').resolve());(root/'expanded/old.csv').write_text('old\n')
    write_json(root/'metadata-paths.json',{'nested':[str((root/'audio/raw.jsonl.gz').resolve())],
                                        'external':'/external/model-cache/weight.bin','sibling':str(root)+'-sibling/file'})
    for name in ('visual','openface','audio','gesture_tracks','ez'):write_json(root/(name+'_result.json'),record[name])
    seal_artifacts(root);write_json(root/'extraction.json',record)
    calls=[]
    def derive(visual,openface,out,regions):
        calls.append(deepcopy(regions))
        assert str(root) not in visual['samples_file'] or '/attempts/' in visual['samples_file']
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        write_jsonl(out/'windows.jsonl.gz',[{'start':5,'end':10,'features':{'new_blink_count':2.},'valid_fraction':{'new_blink_count':1.},'missing_reasons':{}}])
        values=[{'type':'new_blink_candidate','start':7.,'end':7.2}]
        if regions==[[0.,10.]]:values.insert(0,{'type':'new_prefix_blink_candidate','start':1.,'end':1.2})
        write_jsonl(out/'events.jsonl.gz',values)
        return {'status':'complete','windows_file':str((out/'windows.jsonl.gz').resolve()),'events_file':str((out/'events.jsonl.gz').resolve())}
    monkeypatch.setattr('pilot_features.visual_events.derive_visual',derive)
    return root,frozen,current,record,calls


def test_refresh_remaps_only_json_and_rebuilds_visual_summaries_without_changing_raw_or_parent(setup_refresh,tmp_path):
    parent,frozen,current,record,calls=setup_refresh
    before={path.relative_to(parent).as_posix():sha256(path) for path in parent.rglob('*') if path.is_file()}
    out=tmp_path/'refreshed'
    result=refresh.refresh_visual(parent/'extraction.json',out,frozen)
    assert calls==[[[5.,10.]],[[0.,10.]]]
    assert result['source']==record['source']
    assert result['code_fingerprint']==refresh._package_snapshot(current)['code_fingerprint']
    assert result['raw_generation_code_fingerprint']==record['code_fingerprint']
    assert result['refresh']['changed_modules']==['refresh.py','runner.py','visual_events.py']
    assert result['refresh']['parent_receipt_sha256']==before['extraction.json']
    assert result['refresh']['raw_artifacts_copied_bitwise'] is True
    assert result['refresh']['no_neural_models_rerun'] is True
    assert result['refresh']['raw_generation']['elapsed_seconds']==60
    assert result['elapsed_seconds']<60
    assert result['started_utc']!=record['started_utc']
    assert result['contact_sheet']['inherited_from_parent'] is True
    assert result['contact_sheet']['updated_visual_rules_validated'] is False
    assert result['quality']['export_reference']==record['export_reference']
    expected_fp=hashlib.sha256(json.dumps(record['participant_reports'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    assert result['response_context']['participant_reports_sha256']==expected_fp
    assert result['configuration']['context']['participant_reports_sha256']==expected_fp
    for relative,digest in result['refresh']['protected_artifact_sha256'].items():assert sha256(out/relative)==digest
    assert sha256(out/'windows.jsonl.gz')==before['windows.jsonl.gz']
    assert sha256(out/'visual/raw.jsonl.gz')==before['visual/raw.jsonl.gz']
    assert next(read_jsonl(out/'visual/raw.jsonl.gz'))['opaque_reference'].startswith(str(parent))
    metadata=json.loads((out/'metadata-paths.json').read_text())
    assert metadata['nested']==[str((out/'audio/raw.jsonl.gz').resolve())]
    assert metadata['external']=='/external/model-cache/weight.bin'
    assert metadata['sibling']==str(parent)+'-sibling/file'
    assert verify_artifacts(out) and verify_artifacts(parent)
    assert before=={path.relative_to(parent).as_posix():sha256(path) for path in parent.rglob('*') if path.is_file()}
    joined=next(read_jsonl(result['expanded']['windows_file']))
    assert joined['features']['primary.speech_fraction']==.5
    assert joined['features']['visual_events.new_blink_count']==2
    whole=list(read_jsonl(result['expanded']['events_file']))
    assert any(event['type']=='new_prefix_blink_candidate' and event['response_admission']=='outside' for event in whole)


def test_nested_attempt_prunes_old_attempts_and_cannot_recurse_into_its_new_output(setup_refresh):
    parent,frozen,_current,_record,_calls=setup_refresh
    excluded=parent/'attempts'/'unrelated';excluded.mkdir(parents=True);(excluded/'do-not-copy').write_text('older attempt')
    out=parent/'attempts'/'new-refresh'
    result=refresh.refresh_visual(parent/'extraction.json',out,frozen)
    assert result['suite_steps_finished'] is True
    assert not (out/'attempts').exists()
    assert (excluded/'do-not-copy').read_text()=='older attempt'
    assert verify_artifacts(parent) and verify_artifacts(out)


def test_current_raw_reuse_refuses_forbidden_measurement_module_change_before_any_output(setup_refresh,tmp_path):
    parent,frozen,current,_record,_calls=setup_refresh
    (current/'audio.py').write_text('# changed acoustic model extraction')
    out=tmp_path/'rejected'
    with pytest.raises(ValueError,match='Forbidden production module change'):
        refresh.refresh_visual(parent/'extraction.json',out,frozen)
    assert not out.exists()


def test_parent_raw_tamper_or_frozen_fingerprint_mismatch_fails_closed(setup_refresh,tmp_path):
    parent,frozen,_current,_record,_calls=setup_refresh
    original=(parent/'visual/raw.jsonl.gz').read_bytes();(parent/'visual/raw.jsonl.gz').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='seal verification'):
        refresh.refresh_visual(parent/'extraction.json',tmp_path/'bad-seal',frozen)
    (parent/'visual/raw.jsonl.gz').write_bytes(original)
    (frozen/'visual_events.py').write_text('# not the original frozen bytes')
    with pytest.raises(ValueError,match='fingerprint'):
        refresh.refresh_visual(parent/'extraction.json',tmp_path/'bad-frozen',frozen)


def test_new_unlisted_symlink_is_rejected_even_when_parent_seal_still_verifies(setup_refresh,tmp_path):
    parent,frozen,_current,_record,_calls=setup_refresh
    external=tmp_path/'outside';external.write_text('must not be copied')
    (parent/'unlisted-link').symlink_to(external)
    assert verify_artifacts(parent)
    out=tmp_path/'bad-link'
    with pytest.raises(ValueError,match='Symlink'):
        refresh.refresh_visual(parent/'extraction.json',out,frozen)
    assert not out.exists()


def test_unsealed_external_runtime_raw_pointer_is_rejected(setup_refresh,tmp_path):
    parent,frozen,_current,record,_calls=setup_refresh
    outside=tmp_path/'outside.jsonl.gz';write_jsonl(outside,[{'t':0,'end':1}])
    record['visual']['samples_file']=str(outside.resolve());write_json(parent/'extraction.json',record)
    with pytest.raises(ValueError,match='not protected by its own seal'):
        refresh.refresh_visual(parent/'extraction.json',tmp_path/'bad-pointer',frozen)


def test_derived_visual_rule_cannot_modify_copied_primary_or_raw_tracks(setup_refresh,tmp_path,monkeypatch):
    parent,frozen,_current,_record,_calls=setup_refresh
    original=__import__('pilot_features.visual_events',fromlist=['derive_visual']).derive_visual
    def corrupt(visual,openface,out,regions):
        result=original(visual,openface,out,regions)
        Path(visual['samples_file']).write_bytes(b'corrupted copied model outputs')
        return result
    monkeypatch.setattr('pilot_features.visual_events.derive_visual',corrupt)
    out=tmp_path/'corrupted-output'
    with pytest.raises(ValueError,match='raw/primary artifact changed'):
        refresh.refresh_visual(parent/'extraction.json',out,frozen)
    assert not (out/'extraction.json').exists()
    assert (out/'refresh.failed.json').is_file()
    assert verify_artifacts(parent)


def test_full_region_preserves_all_content_alias_and_only_derives_visual_once(setup_refresh,tmp_path):
    parent,frozen,_current,record,calls=setup_refresh
    record['regions']=[[0.,10.]]
    record['all_content']['visual_events']=record['visual_events']
    write_json(parent/'extraction.json',record)
    result=refresh.refresh_visual(parent/'extraction.json',tmp_path/'alias-output',frozen)
    assert calls==[[[0.,10.]]]
    assert result['all_content']['visual_events']==result['visual_events']


def test_existing_or_non_attempt_nested_output_is_never_overwritten(setup_refresh,tmp_path):
    parent,frozen,_current,_record,_calls=setup_refresh
    existing=tmp_path/'existing';existing.mkdir();(existing/'keep').write_text('keep')
    with pytest.raises(FileExistsError):refresh.refresh_visual(parent/'extraction.json',existing,frozen)
    with pytest.raises(ValueError,match='attempts subtree'):
        refresh.refresh_visual(parent/'extraction.json',parent/'not-an-attempt',frozen)
    assert (existing/'keep').read_text()=='keep'


def test_unsealed_receipt_source_tamper_is_rejected_despite_valid_derived_seal(setup_refresh,tmp_path):
    parent,frozen,_current,record,_calls=setup_refresh
    record['source']={**record['source'],'sha256':'b'*64}
    write_json(parent/'extraction.json',record)
    assert verify_artifacts(parent)
    with pytest.raises(ValueError,match='source differs from sealed source binding'):
        refresh.refresh_visual(parent/'extraction.json',tmp_path/'forged-source',frozen)
    assert not (tmp_path/'forged-source').exists()


def test_unsealed_receipt_raw_engine_metadata_tamper_is_rejected(setup_refresh,tmp_path):
    parent,frozen,_current,record,_calls=setup_refresh
    record['visual']={**record['visual'],'metadata':{'unverified_threshold':.01}}
    write_json(parent/'extraction.json',record)
    assert verify_artifacts(parent)
    with pytest.raises(ValueError,match='raw component metadata differs'):
        refresh.refresh_visual(parent/'extraction.json',tmp_path/'forged-raw-metadata',frozen)
    assert not (tmp_path/'forged-raw-metadata').exists()
