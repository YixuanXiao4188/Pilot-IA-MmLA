"""Software controls for recording inputs and person-clustered evaluation."""
from copy import deepcopy
import hashlib
import json

import pytest

from pilot_features.recording_assistance import (FEATURES,MODES,fit_recording_assistance,
    evaluate_recording_assistance,predict_recording_assistance,recording_rows)


def source(person,clip,target,*,duration=10.,values=None):
    values=values if values is not None else [.15+target*.6+clip*.03,.25+target*.6+clip*.03]
    response=f'{person}-r{clip}'
    return {'participant_id':person,'response_id':response,'source_sha256':hashlib.sha256(response.encode()).hexdigest(),
            'assigned_condition':'assisted' if target else 'unassisted','target_source':'assigned_condition',
            'source_duration_seconds':duration,'source_group':'irrelevant-'+person,
            'windows':[] if duration<5 else [{'start':i*5.,'end':(i+1)*5.,
                'probabilities':{label:(p if label!='mixed' else None) for label in MODES},
                'prediction_provenance':{'out_of_fold':True,'training_participants':['external'],
                                         'training_recordings':['external-source']}}
                for i,p in enumerate(values)]}


def cohort(people=4):
    return [source('p'+str(person),clip,int(person>=2)) for person in range(people) for clip in range(2)]


def nested(rows):
    result={}
    people=sorted({r['participant_id'] for r in rows})
    for held in people:
        copies=deepcopy(rows)
        for r in copies:
            others=[x for x in rows if x['participant_id'] not in {held,r['participant_id']}]
            for w in r['windows']:
                w['prediction_provenance']={'out_of_fold':True,
                    'training_participants':sorted({x['participant_id'] for x in others}),
                    'training_recordings':[x['source_sha256'] for x in others]}
        result[held]=copies
    return result


def test_full_recording_lopo_preserves_distinct_units_and_serializable_models():
    rows=cohort();fit=fit_recording_assistance(rows);evaluation=evaluate_recording_assistance(rows,outer_folds=nested(rows))
    assert fit['status']=='fit_complete_no_validation_claim'
    assert fit['model']['features']==list(FEATURES) and len(FEATURES)==18
    assert evaluation['status']=='complete_nested_recording_evaluation'
    assert len(evaluation['recording_predictions'])==8
    assert len(evaluation['person_aggregate_predictions'])==4
    assert evaluation['recording_metrics']['independent_people']==4
    assert evaluation['recording_metrics']['recordings_or_people_scored']==8
    assert evaluation['person_aggregate_metrics']['recordings_or_people_scored']==4
    assert all(0<=r['probability']<=1 for r in evaluation['recording_predictions'])
    for fold in evaluation['folds']:
        assert fold['held_out_participant'] not in fold['model']['training_participants']
        assert len(fold['model']['training_recordings'])==6
    assert json.loads(json.dumps({'fit':fit,'evaluation':evaluation},allow_nan=False))


def test_training_person_weight_invariant_to_recording_density_and_metadata():
    rows=cohort();more=deepcopy(rows)
    for copy in range(4):
        for clip in range(2):
            r=source('p0',clip,0);r['response_id']+=f'-copy{copy}';r['source_sha256']=hashlib.sha256(r['response_id'].encode()).hexdigest()
            r['source_group']='target-looking metadata';r['assignment_metadata']={'target':1e20};more.append(r)
    a=fit_recording_assistance(rows)['model'];b=fit_recording_assistance(more)['model']
    assert a['means']==pytest.approx(b['means'],abs=1e-12)
    assert a['scales']==pytest.approx(b['scales'],abs=1e-12)
    assert a['coefficients']==pytest.approx(b['coefficients'],abs=1e-6)
    weights={p:0. for p in b['training_participants']}
    for identity,weight in zip(b['training_recordings'],b['training_recording_weights']):weights[identity[0]]+=weight
    assert all(w==pytest.approx(1) for w in weights.values())
    assert not any('metadata' in name or 'source_group' in name for name in b['features'])


def test_held_person_values_do_not_affect_fold_preprocessing_or_fit():
    rows=cohort();folds=nested(rows)
    first=evaluate_recording_assistance(rows,outer_folds=folds)
    for r in folds['p3']:
        if r['participant_id']=='p3':
            for w in r['windows']:
                for label in MODES:w['probabilities'][label]=.001
    second=evaluate_recording_assistance(rows,outer_folds=folds)
    a=next(f for f in first['folds'] if f['held_out_participant']=='p3')['model']
    b=next(f for f in second['folds'] if f['held_out_participant']=='p3')['model']
    assert a==b


def test_short_source_retained_null_ineligible_without_lowering_other_coverage():
    rows=cohort()+[source('p0',99,0,duration=2.935354)]
    evaluation=evaluate_recording_assistance(rows,outer_folds=nested(rows))
    assert len(evaluation['recording_predictions'])==9
    assert evaluation['coverage']['eligible_recordings']==8
    assert evaluation['coverage']['all_eligible_predicted']
    short=evaluation['recording_predictions'][-1]
    assert short['eligible'] is False and short['eligibility_reason']=='no_full_window'
    assert short['probability'] is None and short['prediction'] is None
    assert evaluation['recording_metrics']['recordings_or_people_scored']==8


def test_missing_eligible_recording_is_not_excluded_or_averaged_away():
    rows=cohort();folds=nested(rows)
    for r in folds['p0']:
        if r['response_id']=='p0-r0':
            for w in r['windows']:w['probabilities']=dict.fromkeys(MODES)
    evaluation=evaluate_recording_assistance(rows,outer_folds=folds)
    assert evaluation['coverage']['eligible_recordings']==8
    assert evaluation['coverage']['predicted_eligible_recordings']==7
    assert evaluation['recording_metrics'] is None and evaluation['person_aggregate_metrics'] is None
    person=next(r for r in evaluation['person_aggregate_predictions'] if r['participant_id']=='p0')
    assert person['probability'] is None
    assert person['abstention_reason']=='incomplete_eligible_recording_predictions'


def test_missing_entire_long_recording_grid_is_eligible_missing_not_short_source():
    rows=cohort();rows[0]['windows']=[]
    _,native=recording_rows(rows)
    assert native[0]['eligible'] and native[0]['eligibility_reason'] is None
    assert not native[0]['input_status']['source_grid_complete']
    assert all(x is None for x in native[0]['features'].values())
    result=evaluate_recording_assistance(rows,outer_folds=nested(rows))
    assert result['recording_metrics'] is None
    assert result['coverage']['eligible_recordings']==8


def test_single_class_fold_null_retained_and_no_successful_only_metrics():
    rows=cohort(3);result=evaluate_recording_assistance(rows,outer_folds=nested(rows))
    assert len(result['recording_predictions'])==6
    assert result['coverage']['predicted_eligible_recordings']==4
    assert result['recording_metrics'] is None and result['person_aggregate_metrics'] is None
    sole_positive=[r for r in result['recording_predictions'] if r['participant_id']=='p2']
    assert all(r['probability'] is None for r in sole_positive)
    assert all(r['training_prior_probability']==0 for r in sole_positive)


def test_original_assignment_source_and_nested_person_exclusions_enforced():
    rows=cohort();folds=nested(rows);folds['p0'][0]['assigned_condition']='assisted'
    with pytest.raises(ValueError):evaluate_recording_assistance(rows,outer_folds=folds)
    folds=nested(rows);folds['p0'][2]['windows'][0]['prediction_provenance']['training_participants'].append('p0')
    with pytest.raises(ValueError,match='Outer held-out'):evaluate_recording_assistance(rows,outer_folds=folds)
    rows[0]['source_duration_seconds']=None
    with pytest.raises(ValueError,match='source_duration_seconds'):fit_recording_assistance(rows)


def test_no_assisted_people_never_fabricates_recording_predictions():
    rows=cohort(2);fit=fit_recording_assistance(rows);result=evaluate_recording_assistance(rows)
    assert fit['model'] is None
    assert len(result['recording_predictions'])==4
    assert all(r['probability'] is None for r in result['recording_predictions'])
    assert result['recording_metrics'] is None


def test_metrics_are_person_balanced_and_independent_n_is_people():
    from pilot_features.recording_assistance import _metrics
    rows=[{'participant_id':'a','target':0,'probability':.1},
          {'participant_id':'a','target':0,'probability':.9},
          {'participant_id':'b','target':1,'probability':.9}]
    metrics=_metrics(rows)
    assert metrics['brier_score']==pytest.approx(.21)
    assert metrics['independent_people']==2
    assert metrics['accuracy']==pytest.approx(.75)


def test_secondary_evaluation_never_changes_existing_person_model_or_inputs():
    from pilot_features.assistance_sequence import fit_assistance
    rows=cohort();before=deepcopy(rows)
    original=fit_assistance(rows,MODES,features=list(FEATURES))['model']
    evaluate_recording_assistance(rows,outer_folds=nested(rows))
    fit_recording_assistance(rows)
    assert rows==before
    assert fit_assistance(rows,MODES,features=list(FEATURES))['model']==original


def test_consistent_but_changed_nested_person_assignment_is_rejected():
    rows=cohort();folds=nested(rows)
    for row in folds['p0']:
        if row['participant_id']=='p0':row['assigned_condition']='assisted'
    with pytest.raises(ValueError,match='assignments'):
        evaluate_recording_assistance(rows,outer_folds=folds)


def test_serialized_recording_model_predicts_new_people_without_labels():
    model=json.loads(json.dumps(fit_recording_assistance(cohort())['model'],allow_nan=False))
    low=source('new-low',0,0,values=[.1,.2]);high=source('new-high',0,1,values=[.8,.9])
    for row in [low,high]:row.pop('assigned_condition');row.pop('target_source')
    predictions=predict_recording_assistance(model,[low,high])
    assert predictions[0]['probability']<predictions[1]['probability']
    assert all(row['target'] is None for row in predictions)
    assert all(row['probability_calibrated'] is False for row in predictions)
    with pytest.raises(ValueError,match='training people'):
        predict_recording_assistance(model,cohort()[:1])
