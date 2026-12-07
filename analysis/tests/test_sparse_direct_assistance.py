from copy import deepcopy
from unittest.mock import patch

import pytest

from analysis.pilot_features.sparse_direct_assistance import (
    evaluate, fit, predict, rank_features, selected_names, tune,
)


def example():
    targets = [0, 0, 0, 0, 1, 1, 1]
    return [dict(participant_id=f'p{i}', target=y,
                 features={'a':float(i), 'b':float((i*3)%7), 'constant':2.})
            for i,y in enumerate(targets)]


def test_pairwise_ranking_has_known_direction_and_deterministic_ties():
    rows=example()
    for r in rows:r['features']['copy']=r['features']['a']
    ranking=rank_features(rows,['copy','constant','a'])
    assert selected_names(ranking,2)==['a','copy']
    assert ranking['ranks'][0]['rank_biserial']==1
    assert ranking['ranks'][0]['tie_group_size']==2
    assert not ranking['ranks'][-1]['enabled']


def test_ranking_does_not_change_under_positive_unit_conversion():
    rows=example(); changed=deepcopy(rows)
    for r in changed:r['features']['a']*=120
    before=rank_features(rows,['a','b'])
    after=rank_features(changed,['a','b'])
    assert before==after


def test_inner_feature_ranking_is_refitted_on_five_people():
    rows=example()[:6]
    with patch('analysis.pilot_features.sparse_direct_assistance.rank_features', wraps=rank_features) as spy:
        result=tune(rows,['a','b'],ks=(1,),cs=(1.,))
    assert spy.call_count==6
    for call,fold in zip(spy.call_args_list,result['inner_folds']):
        people={r['participant_id'] for r in call.args[0]}
        assert len(people)==5
        assert fold['held_person'] not in people


def test_outer_value_and_target_cannot_change_its_selection_or_preprocessing():
    rows=example()
    before=evaluate(rows,['a','b'],nested=True)['folds'][0]
    changed=deepcopy(rows)
    changed[0]['target']=1
    changed[0]['features']={'a':1e6,'b':-1e6,'constant':2.}
    after=evaluate(changed,['a','b'],nested=True)['folds'][0]
    assert before['model']==after['model']
    assert before['ranking']==after['ranking']
    assert before['tuning']==after['tuning']


def test_tuning_scores_are_mean_inner_brier_and_choose_only_within_grid():
    result=tune(example()[:6],['a','b'],ks=(1,2),cs=(.1,1.))
    for row in result['scores']:
        losses=[next(x['brier'] for x in fold['candidates'] if x['k']==row['k'] and x['C']==row['C'])
                for fold in result['inner_folds']]
        assert row['mean_brier']==pytest.approx(sum(losses)/len(losses))
    assert result['chosen']['mean_brier']==min(r['mean_brier'] for r in result['scores'])


def test_larger_penalty_shrinks_same_one_feature_model():
    rows=example()
    strong=fit(rows,['a'],.01)
    weak=fit(rows,['a'],1.)
    assert abs(strong['coefficients'][0]) < abs(weak['coefficients'][0])
    assert strong['means']==weak['means']
    assert strong['training_prevalence']==3/7


def test_constant_features_return_explicit_training_prior():
    rows=example()
    model=fit(rows,['constant'],1.)
    assert model['constant_fallback']
    assert predict(model,{'features':{'constant':1e6}})==pytest.approx(3/7)


def test_missing_values_use_observed_training_mean_not_zero():
    rows=[dict(participant_id=str(i),target=y,features={'a':v})
          for i,(v,y) in enumerate([(0.,0),(1.,1),(None,0)])]
    model=fit(rows,['a'],1.)
    assert model['means']==[.5]
    with pytest.raises(ValueError,match='no observed informative'):
        predict(model,{'features':{'a':None}})
