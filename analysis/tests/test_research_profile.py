"""Research-profile orchestration controls; all inference is stubbed."""
from copy import deepcopy

import pytest

from pilot_features.common import read_jsonl, verify_artifacts, write_jsonl
from pilot_features.intervals import duration, intersect, windows
from pilot_features.pipeline import extract_clip
from pilot_features.quality import quality_report
from pilot_features.runner import _cached


def run_research(monkeypatch,tmp_path,*,admitted=True,fail_native=False,fail_research=False):
    calls=[]
    source=tmp_path/'source.mov';source.write_bytes(b'research-profile software control; no participant data')
    monkeypatch.setattr('pilot_features.pipeline.code_fingerprint',lambda:'f'*64)
    monkeypatch.setattr('pilot_features.runner.code_fingerprint',lambda:'f'*64)
    def probe(*args,**kwargs):
        assert kwargs['full_decode'] is True
        calls.append('full_decode')
        return {'status':'pass','issues':[],'container_duration_seconds':10.,'streams':[{'type':'video'},{'type':'audio'}]}
    monkeypatch.setattr('pilot_features.pipeline.probe_media',probe)
    def visual(*args,**kwargs):
        assert kwargs['max_seconds'] is None and kwargs['stride']==1
        calls.append('visual_every_frame');return {'status':'complete','samples_file':None}
    def openface(*args,**kwargs):
        assert kwargs['max_seconds'] is None
        calls.append('openface');return {'status':'ok','samples_file':None}
    def audio(*args,**kwargs):
        assert kwargs['max_seconds'] is None and kwargs['asr'] is True
        calls.append('audio');return {'status':'complete','asr_status':'complete','valid_intervals':[[0.,10.]]}
    monkeypatch.setattr('pilot_features.visual.extract_visual',visual)
    monkeypatch.setattr('pilot_features.openface.extract_openface',openface)
    monkeypatch.setattr('pilot_features.audio.extract_audio',audio)
    def forbidden(*args,**kwargs):
        calls.append('FORBIDDEN_OPTIONAL_INFERENCE');raise AssertionError('Research must never call unrelated inference')
    monkeypatch.setattr('pilot_features.gestures.extract_gestures',forbidden)
    monkeypatch.setattr('pilot_features.gestures.summarize_gestures',forbidden)
    monkeypatch.setattr('pilot_features.ez_mmla.extract_ez',forbidden)
    selected=[[5.,10.]] if admitted else [[0.,10.]]
    monkeypatch.setattr('pilot_features.admission.select_regions',lambda *args,**kwargs:{'status':'complete','regions':deepcopy(selected),'independent_review':False})
    def primary(v,a,o,regions,**kwargs):
        return ([{'start':a,'end':b,'features':{'speech_fraction':.5},'valid_fraction':{'speech_fraction':1.},'missing_reasons':{}}
                 for a,b in windows(regions)],{'primary_features':['speech_fraction'],'coordination_features':[]})
    monkeypatch.setattr('pilot_features.features.build_windows',primary)
    def derive(name,out,regions):
        calls.append((name,tuple(tuple(x) for x in regions)))
        if fail_native and name=='language' and 'all_content' in str(out):raise RuntimeError('native control failure')
        out.mkdir(parents=True,exist_ok=True)
        feature=name+'_control'
        rows=[{'start':a,'end':b,'features':{feature:1.},'valid_fraction':{feature:1.},'missing_reasons':{}} for a,b in windows(regions)]
        events=[{'type':'prefix' if a==1 else 'answer','start':a,'end':a+1} for a in (1.,7.) if duration(intersect([[a,a+1]],regions))>0]
        wf=out/'windows.jsonl.gz';ef=out/'events.jsonl.gz';write_jsonl(wf,rows);write_jsonl(ef,events)
        return {'status':'complete','windows_file':str(wf),'events_file':str(ef),'metadata':{'window_features':[feature]}}
    monkeypatch.setattr('pilot_features.visual_events.derive_visual',lambda v,o,out,regions:derive('visual_events',out,regions))
    monkeypatch.setattr('pilot_features.openface.derive_openface',lambda v,out,regions:derive('openface_summaries',out,regions))
    monkeypatch.setattr('pilot_features.acoustic_features.derive_acoustics',lambda media,audio,out,regions,**kwargs:derive('acoustics',out,regions))
    monkeypatch.setattr('pilot_features.language_features.derive_language',lambda audio,out,regions:derive('language',out,regions))
    monkeypatch.setattr('pilot_features.transcript_review.prepare_review',lambda *args,**kwargs:{'status':'prepared'})
    def research(receipt,out,*,windows,regions):
        calls.append('research')
        assert receipt['profile']=='research'
        assert 'gesture_tracks' not in receipt and 'ez' not in receipt
        assert [(w['start'],w['end']) for w in windows]==[(0.,5.),(5.,10.)]
        assert regions==[[0.,10.]]
        if fail_research:raise RuntimeError('research control failure')
        return {'status':'complete','components':{'research_control':derive('research_control',out,regions)}}
    monkeypatch.setattr('pilot_features.research_pipeline.derive_research_features',research)
    return extract_clip(source,tmp_path/'out',tmp_path/'models',profile='research',make_contact_sheet=False),calls


def test_research_profile_runs_all_frames_and_dependencies_but_no_unrelated_engines(monkeypatch,tmp_path):
    result,calls=run_research(monkeypatch,tmp_path)
    assert calls[:4]==['full_decode','visual_every_frame','openface','audio']
    assert 'FORBIDDEN_OPTIONAL_INFERENCE' not in calls
    assert not any(name in result for name in ('gesture_tracks','gestures','ez'))
    assert set(result['skipped_components'])=={'gesture_tracks','gestures','ez'}
    assert result['scope']=='full_clip'
    assert result['suite_steps_finished'] is True
    assert result['quality']['all_requested_engines_executed'] is True
    assert 'research' in result['quality']['requested_components']
    assert not set(result['quality']['requested_components'])&{'gesture_tracks','gestures','ez'}
    assert verify_artifacts(tmp_path/'out')


def test_research_admission_preserves_native_prefix_events_and_exact_selected_windows(monkeypatch,tmp_path):
    result,_=run_research(monkeypatch,tmp_path)
    assert result['regions']==[[5.,10.]]
    assert [(r['start'],r['end']) for r in read_jsonl(result['expanded']['windows_file'])]==[(5.,10.)]
    for name in ('visual_events','acoustics','language'):
        assert [e['type'] for e in read_jsonl(result[name]['events_file'])]==['answer']
        assert [e['type'] for e in read_jsonl(result['all_content'][name]['events_file'])]==['prefix','answer']
    combined=list(read_jsonl(result['expanded']['events_file']))
    assert any(e['type']=='prefix' and e['response_admission']=='outside' for e in combined)


def test_research_full_admission_reuses_pure_derivations(monkeypatch,tmp_path):
    result,calls=run_research(monkeypatch,tmp_path,admitted=False)
    for name in ('visual_events','openface_summaries','acoustics','language'):
        assert sum(isinstance(c,tuple) and c[0]==name for c in calls)==1
        assert result['all_content'][name]==result[name]


@pytest.mark.parametrize('failed', ['native','research'])
def test_required_research_or_whole_source_failure_keeps_suite_and_qa_incomplete(monkeypatch,tmp_path,failed):
    result,_=run_research(monkeypatch,tmp_path,fail_native=failed=='native',fail_research=failed=='research')
    assert result['extractors_completed'] is True
    assert result['suite_steps_finished'] is False
    assert result['quality']['all_requested_engines_executed'] is False


@pytest.mark.parametrize('options',[{'max_seconds':1.},{'visual_stride':2},{'visual_stride':True},{'asr':False}])
def test_research_rejects_preview_or_missing_asr_before_creating_outputs(tmp_path,options):
    source=tmp_path/'s.mov';source.write_bytes(b'control')
    with pytest.raises(ValueError,match='Research profile requires'):
        extract_clip(source,tmp_path/'out',tmp_path/'models',profile='research',**options)
    assert not (tmp_path/'out').exists()


def test_profile_cache_is_exact_and_never_reuses_research_as_full(monkeypatch,tmp_path):
    result,_=run_research(monkeypatch,tmp_path)
    path=tmp_path/'out'/'extraction.json';digest=result['source']['sha256']
    assert _cached(path,digest,'research') is not None
    assert _cached(path,digest,'full') is None
    assert _cached(path,digest,'core') is None


def test_cli_accepts_research_for_all_extract_entrypoints():
    from pilot_features.cli import parser
    for command in ('extract','extract-export','run'):
        args=parser().parse_args([command,'source','--out','out','--profile','research'])
        assert args.profile=='research'
    assert parser().parse_args(['extract','source','--out','out']).profile=='full'


def test_research_qa_requires_native_and_research_components_even_without_nn_extras(tmp_path):
    names=('visual','openface','audio','visual_events','openface_summaries','acoustics','language','research')
    receipt={'profile':'research',**{name:{'status':'complete'} for name in names},
             'all_content':{name:{'status':'complete'} for name in ('visual_events','openface_summaries','acoustics','language')}}
    assert quality_report(receipt,tmp_path/'ok')['all_requested_engines_executed'] is True
    del receipt['all_content']['visual_events']
    qa=quality_report(receipt,tmp_path/'missing')
    assert qa['all_requested_engines_executed'] is False
    assert qa['component_statuses']['all_content.visual_events']=='not_run'
