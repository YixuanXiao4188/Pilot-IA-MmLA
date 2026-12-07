from pilot_features.two_stage import (_recordings, _stage2_recordings, DEFAULT_MODES, nested_stage1_recordings,
                                      predict_mode_file, stage1_feature_policy, stage2_mode_policy)


def source(person="p", digest="a" * 64):
    return {"participant_id": person, "response_id": person + "-clip", "source_sha256": digest,
            "eligible_interview_training": True, "assigned_condition": "unassisted"}


def test_recording_sequences_keep_soft_probabilities_and_honest_fold_provenance():
    info = source()
    prediction = {"source_sha256": info["source_sha256"], "start": 0., "end": 5., "fold": 0,
                  "probabilities": {"taking-in": .7, "working-out": .6, "wording": None},
                  "label_status": {"wording": "unsupported"}}
    fold = {"fold": 0, "training_participants": ["p"], "training_recordings": ["b" * 64],
            "held_out_participants": ["p"], "held_out_recordings": ["a" * 64]}
    result = _recordings([info], [prediction], [fold], ["taking-in", "working-out", "wording"], scope="within_person")
    window = result[0]["windows"][0]
    assert window["probabilities"]["taking-in"] == .7
    assert window["probabilities"]["working-out"] == .6  # overlapping marginal probabilities need not sum to one
    assert window["probabilities"]["wording"] is None
    assert window["prediction_provenance"]["training_participants"] == ["p"]
    assert window["prediction_provenance"]["evaluation_scope"] == "within_person"


def test_mode_prediction_preserves_existing_files(tmp_path):
    import pytest
    destination = tmp_path / "preserved.jsonl.gz"
    destination.write_bytes(b"original predictions")
    with pytest.raises(FileExistsError):
        predict_mode_file(tmp_path / "no-model.json", tmp_path / "no-source.jsonl.gz", destination)
    assert destination.read_bytes() == b"original predictions"


def test_nested_stage1_excludes_outer_test_person_from_every_inner_model():
    labels = ["taking-in", "working-out"]
    rows, sources = [], []
    for j in range(4):
        digest = str(j) * 64
        info = source("person" + str(j), digest)
        sources.append(info)
        for i in range(4):
            rows.append({**info, "row_id": len(rows), "start": float(i * 5), "end": float((i + 1) * 5),
                         "features": {"signal": float(i)},
                         "targets": {"taking-in": float(i < 2), "working-out": float(i >= 2)},
                         "assessable": True})
    nested = nested_stage1_recordings(rows, sources, ["signal"], labels)
    for outer_person, recordings in nested.items():
        assert len(recordings) == 4
        for recording in recordings:
            assert len(recording["windows"]) == 4
            for window in recording["windows"]:
                proof = window["prediction_provenance"]
                assert outer_person not in proof["training_participants"]
                assert recording["participant_id"] not in proof["training_participants"]
                assert recording["source_sha256"] not in proof["training_recordings"]


def test_stage1_predictors_are_fixed_original_development_inventory():
    import json
    from pathlib import Path
    policy=stage1_feature_policy()
    assert len(policy['names'])==len(set(policy['names']))==18
    assert policy['development_participant_id']=='P07'
    assert 'no new-cohort' in policy['selection'].lower()
    # Independent archived first run verifies exact original names/order.
    old=Path('.local-data/models/two-stage-2026-12-07/stage1/model.json')
    if old.is_file():
        assert policy['names']==json.loads(old.read_text())['feature_names']
    policy['names'].append('target')
    assert len(stage1_feature_policy()['names'])==18


def test_nested_three_people_crossfit_inner_on_other_person_only():
    from pilot_features.assistance_sequence import validate_stage1_provenance
    labels=['taking-in']
    rows,sources=[],[]
    for person in range(3):
        for clip in range(2):
            digest=str(person*2+clip)*64
            info={**source('p'+str(person),digest),'response_id':f'p{person}-r{clip}'}
            sources.append(info)
            for i in range(4):
                rows.append({**info,'row_id':len(rows),'start':i*5.,'end':(i+1)*5.,
                             'features':{'signal':float(i)},'targets':{'taking-in':float(i<2)},'assessable':True})
    outer=nested_stage1_recordings(rows,sources,['signal'],labels)
    for held,recordings in outer.items():
        test=[r for r in recordings if r['participant_id']==held]
        proof=validate_stage1_provenance(recordings,labels,forbidden_participants=[held],forbidden_recordings=test)
        assert proof['checked_probability_windows']==24
        for recording in recordings:
            for window in recording['windows']:
                expected=2 if recording['participant_id']==held else 1
                assert len(window['prediction_provenance']['training_participants'])==expected


def test_stage2_fixed18_excludes_seven_custom_channels_without_mutating_export():
    from copy import deepcopy
    from pilot_features.assistance_sequence import fit_assistance
    import hashlib
    labels=list(DEFAULT_MODES)+['custom-'+str(i) for i in range(7)]
    policy=stage2_mode_policy(labels)
    assert policy['modes']==list(DEFAULT_MODES)
    assert len(policy['features'])==policy['feature_count']==18
    assert policy['excluded_custom_labels']==labels[6:]
    assert not any('custom' in name for name in policy['features'])
    original=[]
    for person in range(4):
        original.append({'participant_id':f'p{person}','response_id':f'r{person}',
            'source_sha256':hashlib.sha256(str(person).encode()).hexdigest(),
            'assigned_condition':'assisted' if person>=2 else 'unassisted',
            'source_group':'private group'+str(person),'conditional_metadata':{'assigned':person>=2},
            'windows':[{'start':i*5.,'end':(i+1)*5.,
                'probabilities':{label:None if label=='mixed' else (person+i+1)/10 for label in labels},
                'label_status':{label:'supported' for label in labels},
                'prediction_provenance':{'out_of_fold':True,'training_participants':['external'],
                                         'training_recordings':['external-recording']}} for i in range(3)]})
    before=deepcopy(original)
    projected=_stage2_recordings(original,policy)
    assert original==before
    assert all(len(w['probabilities'])==13 for r in original for w in r['windows'])
    assert all(list(w['probabilities'])==list(DEFAULT_MODES) for r in projected for w in r['windows'])
    first=fit_assistance(projected,policy['modes'],features=policy['features'])
    assert first['model']['features']==policy['features']
    assert first['model']['labels']==list(DEFAULT_MODES)
    assert all(not any(x in name for x in ['custom','source_group','conditional_metadata','assigned_condition']) for name in first['model']['features'])
    for r in original:
        r['source_group']='arbitrary reassigned metadata'
        r['conditional_metadata']={'irrelevant':1e12}
        for w in r['windows']:
            for label in labels[6:]:w['probabilities'][label]=.999
    second=fit_assistance(_stage2_recordings(original,policy),policy['modes'],features=policy['features'])
    assert first['model']['coefficients']==second['model']['coefficients']
    assert first['model']['means']==second['model']['means']


def test_absent_configured_mode_remains_null_without_changing_fixed_inventory():
    policy=stage2_mode_policy(['taking-in','custom-only'])
    projected=_stage2_recordings([{'windows':[{'probabilities':{'taking-in':.4,'custom-only':.99}}]}],policy)
    assert len(policy['features'])==18
    assert len(policy['configured_modes_absent'])==5
    assert projected[0]['windows'][0]['probabilities']['wording'] is None
    assert 'custom-only' not in projected[0]['windows'][0]['probabilities']


def test_persisted_nested_models_replay_all13_channels_and_exact_source_rows(tmp_path):
    import hashlib,json
    from pilot_features.common import read_jsonl,sha256
    from pilot_features.temporal_modes import predict_modes
    labels=list(DEFAULT_MODES)+['custom-'+str(i) for i in range(7)]
    rows,sources=[],[]
    for person in range(3):
        for clip in range(2):
            digest=hashlib.sha256(f'{person}/{clip}'.encode()).hexdigest()
            info={**source('p'+str(person),digest),'response_id':f'p{person}-r{clip}'}
            sources.append(info)
            for i in range(4):
                # Nonconsecutive external row IDs must never replace input order.
                rows.append({**info,'row_id':len(rows)*3+5,'start':i*5.,'end':(i+1)*5.,
                    'features':{'signal':float(i)},
                    'targets':{label:float(i<2 and (label in DEFAULT_MODES or person==0)) for label in labels},
                    'assessable':{label:True for label in labels}})
    original=nested_stage1_recordings(rows,sources,['signal'],labels)
    folder=tmp_path/'generators'
    persisted=nested_stage1_recordings(rows,sources,['signal'],labels,model_output_dir=folder)
    assert original==persisted  # Persistence cannot change fitting or probabilities.
    index=json.loads((folder/'index.json').read_text())
    assert index['schema_version']=='nested-stage1-generators-v1'
    assert index['persistence_only'] and index['additional_fits']==0
    assert index['labels']==labels
    assert sha256(folder/index['row_mapping_file'])==index['row_mapping_sha256']
    mapping=list(read_jsonl(folder/index['row_mapping_file']))
    assert [x['input_row'] for x in mapping]==list(range(len(rows)))
    assert [x['row_id'] for x in mapping]==[x['row_id'] for x in rows]
    for reference,row in zip(mapping,rows):
        assert all(reference[k]==row[k] for k in ['participant_id','response_id','source_sha256','start','end'])
        assert reference['features_sha256']==hashlib.sha256(json.dumps(row['features'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    for held,recordings in persisted.items():
        entry=index['outer_folds'][held]
        generators={g['generator_id']:g for g in entry['generators']}
        for generator in generators.values():
            assert held not in generator['training_participants']
            assert not set(generator['training_recordings'])&set(entry['outer_heldout_recordings'])
            assert sha256(folder/generator['model_file'])==generator['model_sha256']
            fitted=json.loads((folder/generator['model_file']).read_text())
            ordered=[rows[i] for i in generator['training_input_rows']]
            assert fitted['training_recordings']==sorted({r['source_sha256'] for r in ordered})
            for label,model in fitted['models'].items():
                assert model['training_rows']==[i for i,r in enumerate(ordered) if r['assessable'][label] and r['targets'][label] is not None]
        for recording in recordings:
            generator=generators[entry['prediction_generator_by_participant'][recording['participant_id']]]
            fitted=json.loads((folder/generator['model_file']).read_text())
            assert fitted['labels']==labels
            for window in recording['windows']:
                matches=[rows[i] for i in generator['prediction_input_rows'] if rows[i]['source_sha256']==recording['source_sha256'] and rows[i]['start']==window['start'] and rows[i]['end']==window['end']]
                assert len(matches)==1
                prediction=predict_modes(fitted,matches)[0]
                assert prediction['probabilities']==window['probabilities']
            projected=_stage2_recordings([recording],stage2_mode_policy(labels))
            assert all(list(w['probabilities'])==list(DEFAULT_MODES) for w in projected[0]['windows'])


def test_nested_persistence_preserves_existing_generator_outputs(tmp_path):
    import pytest
    folder=tmp_path/'models';folder.mkdir();(folder/'index.json').write_text('keep')
    with pytest.raises(FileExistsError):
        nested_stage1_recordings([],[],['signal'],['taking-in'],model_output_dir=folder)
    assert (folder/'index.json').read_text()=='keep'


def test_full_two_stage_records_secondary_policy_before_fit_and_keeps_short_source(tmp_path,monkeypatch):
    import hashlib,json
    from pilot_features import two_stage as module
    from pilot_features.common import write_jsonl,sha256
    root=tmp_path/'research';root.mkdir();output=tmp_path/'models'
    labels=list(DEFAULT_MODES)+['custom-'+str(i) for i in range(7)]
    sources,rows,entries=[],[],[]
    for person in range(3):
        for clip in range(2):
            digest=hashlib.sha256(f'{person}/{clip}'.encode()).hexdigest()
            info={**source('p'+str(person),digest),'response_id':f'p{person}-r{clip}',
                  'role':'interview','assigned_condition':'assisted' if person==2 else 'unassisted'}
            sources.append(info);entries.append({'source_sha256':digest,'duration_seconds':10.})
            for i in range(2):
                rows.append({**info,'row_id':len(rows),'start':i*5.,'end':(i+1)*5.,
                    'features':{name:float(i+person*.1+clip*.02) for name in module.FROZEN_STAGE1_FEATURES},
                    'target_fractions':{label:float(i==0 and (label in DEFAULT_MODES or person==0)) for label in labels},
                    'target_masks':dict.fromkeys(labels,True)})
    short={**source('p0',hashlib.sha256(b'short').hexdigest()),'response_id':'p0-short','role':'interview'}
    sources.append(short);entries.append({'source_sha256':short['source_sha256'],'duration_seconds':2.935354})
    (root/'run.json').write_text(json.dumps({'recordings':entries}))
    write_jsonl(root/'all_source_windows.jsonl.gz',rows)
    labels_file=root/'labels.json';labels_file.write_text(json.dumps({'labels':[{'id':label} for label in labels]}))
    prepared={'status':'complete','labels_file':str(labels_file),'rows_file':str(root/'all_source_windows.jsonl.gz'),
              'inference_rows_file':str(root/'all_source_windows.jsonl.gz'),'sources_recordings':sources,
              'source_run_sha256':sha256(root/'run.json'),'source_windows_sha256':sha256(root/'all_source_windows.jsonl.gz')}
    monkeypatch.setattr(module,'prepare_temporal_labels',lambda *a:prepared)
    monkeypatch.setattr(module,'_timeline_example',lambda *a:None)
    original_evaluate=module.evaluate_modes
    def checked_evaluate(*args,**kwargs):
        assert (output/'recording-unit-policy.md').is_file()
        return original_evaluate(*args,**kwargs)
    monkeypatch.setattr(module,'evaluate_modes',checked_evaluate)
    result=module.run_two_stage(root,output)
    secondary=json.loads((output/'stage2_recording_unit/evaluation.json').read_text())
    assert len(secondary['recording_predictions'])==7
    assert secondary['coverage']['eligible_recordings']==6
    assert next(r for r in secondary['recording_predictions'] if r['response_id']=='p0-short')['probability'] is None
    assert result['stage2_recording_unit']['policy_sha256']==sha256(output/'recording-unit-policy.md')
    assert result['stage2_recording_unit']['existing_person_aggregate_baseline_unchanged']
    assert (output/'stage2_recording_unit/recording_predictions.csv').is_file()
    assert (output/'stage2_recording_unit/person_aggregate_predictions.csv').is_file()
    assert json.loads((output/'stage1/model.json').read_text())['labels']==labels
    assert json.loads((output/'stage2_mode_policy.json').read_text())['feature_count']==18
