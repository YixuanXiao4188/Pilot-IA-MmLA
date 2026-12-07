"""Pure-software statistical controls; none represent participant performance."""
from copy import deepcopy
import math

import numpy as np
import pytest

from pilot_features.learning import ASSIGNMENT_FEATURES,WHITELIST,assignment_rows,eligible_rows,evaluate,fit,predict

FEATURE=WHITELIST[0]
SECOND=WHITELIST[1]


def row(person,target,value,**extra):
    return {"participant_id":person,"target":target,"assessable":True,"target_source":"synthetic_control",
            "features":{FEATURE:value},**extra}


def test_participant_density_does_not_change_training_objective_or_predictions():
    rows=[row("a",0,-2),row("a",1,.5),row("b",0,-.5),row("b",1,2),
          row("c",0,-1),row("c",1,1),row("d",0,0),row("d",1,.2)]
    dense=rows+[deepcopy(item) for _ in range(29) for item in rows if item["participant_id"]=="a"]
    original_model,dense_model=fit(rows,(FEATURE,)),fit(dense,(FEATURE,))
    assert dense_model["means"]==pytest.approx(original_model["means"],abs=1e-12)
    assert dense_model["scales"]==pytest.approx(original_model["scales"],abs=1e-12)
    assert dense_model["optimization_loss"]==pytest.approx(original_model["optimization_loss"],abs=1e-8)
    assert dense_model["coefficients"]==pytest.approx(original_model["coefficients"],abs=1e-7)
    controls=[{"features":{FEATURE:value}} for value in (-3,0,3,None)]
    assert [item["score"] for item in predict(dense_model,controls)]==pytest.approx(
        [item["score"] for item in predict(original_model,controls)],abs=1e-7)


def test_transform_moments_balance_observed_people_and_ignore_missing_people():
    rows=[row("a",0,0),row("a",1,2),row("b",1,9),row("c",0,None)]
    model=fit(rows,(FEATURE,))
    assert model["means"]==pytest.approx([5])
    assert model["scales"]==pytest.approx([math.sqrt(16.5)])
    previous=deepcopy(model)
    predict(model,[{"features":{FEATURE:1e12}}])
    assert model==previous


def test_lopo_transforms_never_see_extreme_held_out_participant():
    values={"a":0,"b":10,"c":20,"extreme":1e9}
    rows=[row(person,index%2,value) for index,(person,value) in enumerate(values.items())]
    result=evaluate(rows,features=(FEATURE,),enforce_support=False)
    assert result["status"]=="complete"
    for fold in result["folds"]:
        held=fold["held_out_participants"][0]
        expected=np.mean([value for person,value in values.items() if person!=held])
        assert fold["model"]["means"]==pytest.approx([expected])
    extreme_fold=next(fold for fold in result["folds"] if fold["held_out_participants"]==["extreme"])
    assert extreme_fold["model"]["means"]==pytest.approx([10])


@pytest.mark.parametrize("value",[True,"1.0",float("inf"),float("nan")])
def test_nonnumeric_or_nonfinite_predictors_are_not_silently_coerced(value):
    with pytest.raises(ValueError,match="nonnumeric|Nonfinite"):
        fit([row("a",0,value),row("b",1,1)],(FEATURE,))


@pytest.mark.parametrize("features",[("assigned_condition",),("participant_id",),("target",),(FEATURE,FEATURE)])
def test_predictor_whitelist_rejects_identity_assignment_label_and_duplicate_columns(features):
    with pytest.raises(ValueError,match="whitelist"):
        fit([row("a",0,0),row("b",1,1)],features)


def test_metadata_fields_outside_whitelist_cannot_change_fitted_predictions():
    clean=[row("a",0,-2),row("b",0,-1),row("c",1,1),row("d",1,2)]
    leaked=deepcopy(clean)
    for item in leaked:
        item["assigned_condition"]="value-"+str(item["target"])
        item["features"]["assigned_condition"]=item["target"]
        item["features"]["participant_id"]=item["participant_id"]
    first,second=fit(clean,(FEATURE,)),fit(leaked,(FEATURE,))
    assert second["coefficients"]==pytest.approx(first["coefficients"])
    assert second["intercept"]==pytest.approx(first["intercept"])
    assert second["features"]==[FEATURE]


def test_constant_absent_and_all_missing_informative_inputs_use_training_prevalence():
    constant=[row("a",0,7),row("b",0,7),row("c",1,7)]
    for item in constant:item["features"][SECOND]=None
    model=fit(constant,(FEATURE,SECOND))
    assert model["enabled"]==[False,False]
    prediction=predict(model,[{"features":{FEATURE:999,SECOND:500}}])[0]
    assert prediction["score"]==pytest.approx(1/3)
    assert prediction["all_informative_inputs_missing"] is True
    active=fit([row("a",0,-2),row("b",0,-1),row("c",1,1),row("d",1,2)],(FEATURE,))
    missing=predict(active,[{"features":{FEATURE:None}}])[0]
    assert missing["score"]==pytest.approx(.5)
    assert missing["all_informative_inputs_missing"] is True
    assert active["probability_calibrated"] is False


def test_lopo_keeps_all_windows_from_each_person_out_of_training_and_balances_metrics():
    rows=[row(f"p{person}",target,2*target-1+person*.1) for person in range(4) for target in (0,1)]
    result=evaluate(rows,features=(FEATURE,),enforce_support=False)
    assert result["status"]=="complete"
    assert len(result["folds"])==4
    assert len(result["held_out_predictions"])==len(rows)
    for fold in result["folds"]:
        held=set(fold["held_out_participants"]);train=set(fold["training_participants"])
        assert len(held)==1 and held.isdisjoint(train)
        predictions=[item for item in result["held_out_predictions"] if item["fold"]==fold["fold"]]
        assert len(predictions)==2
        assert {item["participant_id"] for item in predictions}==held
    assert sum(result["metrics"]["weighted_confusion"].values())==pytest.approx(4)
    assert result["metrics"]["independent_participants"]==4


def test_class_losing_fold_is_reported_and_cannot_be_dropped_to_publish_a_score():
    result=evaluate([row("a",0,-1),row("b",0,0),row("only_positive",1,1)],features=(FEATURE,),enforce_support=False)
    assert result["status"]=="unestimable"
    assert len(result["folds"])==3
    failed=[fold for fold in result["folds"] if fold["status"]=="unestimable"]
    assert len(failed)==1 and failed[0]["held_out_participants"]==["only_positive"]
    assert "Both target classes" in failed[0]["error"]
    assert "metrics" not in result and "final_model" not in result


def test_assignment_pairs_hold_one_person_per_arm_and_report_partner_sensitivity():
    rows=[]
    names=ASSIGNMENT_FEATURES[:3]
    for index,(target,value) in enumerate(((0,.1),(0,.9),(1,.2),(1,.3),(1,.8))):
        item=row(f"p{index}",target,0)
        item["features"]={names[0]:value,names[1]:1-value,names[2]:10+50*value}
        rows.append(item)
    result=evaluate(rows,mode="assignment",features=names,enforce_support=False)
    assert result["status"]=="complete"
    assert len(result["folds"])==6
    targets={item["participant_id"]:item["target"] for item in rows}
    for fold in result["folds"]:
        held=fold["held_out_participants"]
        assert len(held)==2 and {targets[person] for person in held}=={0,1}
        assert set(held).isdisjoint(fold["training_participants"])
        assert len(fold["training_participants"])==3
    arms={0:[],1:[]}
    for person,report in result["per_person_partner_results"].items():
        predictions=[item for item in result["held_out_predictions"] if item["participant_id"]==person]
        assert report["partner_count"]==(3 if targets[person]==0 else 2)
        correctness=sum(item["prediction"]==item["target"] for item in predictions)/len(predictions)
        assert report["correctness_fraction_across_partners"]==pytest.approx(correctness)
        assert "prediction" not in report
        arms[targets[person]].append(correctness)
    equal_arm_average=.5*(np.mean(arms[0])+np.mean(arms[1]))
    assert result["metrics"]["mean_opposite_arm_pair_accuracy"]==pytest.approx(equal_arm_average)
    assert "N-2=3" in result["paired_scope"] and "N=5" in result["paired_scope"]
    assert len(result["final_model"]["training_participants"])==5


def test_unknown_unassessable_targets_remain_excluded_without_mutating_input():
    rows=[row("a",0,-1),row("b",1,1),row("c",None,0),row("d",1,0,assessable=False),row("e","uncertain",0)]
    original=deepcopy(rows)
    kept,excluded=eligible_rows(rows)
    assert [item["participant_id"] for item in kept]==["a","b"]
    assert {item["row"] for item in excluded}=={2,3,4}
    assert rows==original
    with pytest.raises(ValueError,match="Unknown targets"):
        eligible_rows(rows[2:])


def test_target_provenance_tracks_cannot_be_merged():
    with pytest.raises(ValueError,match="target-source tracks separately"):
        eligible_rows([row("a",0,-1),row("b",1,1,target_source="participant_report")])


def test_default_support_gate_blocks_small_cohort_before_fitting():
    rows=[row(f"p{person}",target,2*target-1,episode_id=f"event-{target}") for person in range(4) for target in (0,1)]
    result=evaluate(rows,features=(FEATURE,))
    assert result["status"]=="insufficient_label_support"
    assert result["folds"]==[] and result["held_out_predictions"]==[]
    assert result["support_gate_pass"] is False
    assert "metrics" not in result


def test_adjacent_positive_windows_are_one_episode_and_do_not_satisfy_twenty_episode_gate():
    rows=[]
    for person in range(8):
        for index,target in enumerate((1,1,1,0)):
            rows.append(row(f"p{person}",target,2*target-1,start=index*5,end=(index+1)*5,response_id="answer-1"))
    result=evaluate(rows,features=(FEATURE,))
    assert result["support"]["people_with_positive_rows"]==8
    assert result["support"]["people_with_negative_rows"]==8
    assert result["support"]["positive_episodes"]==8
    assert result["status"]=="insufficient_label_support"


def test_explicit_twenty_four_episodes_meet_default_feasibility_gate_but_not_scientific_validity():
    rows=[]
    for person in range(8):
        for episode in range(3):
            for target in (0,1):
                rows.append(row(f"p{person}",target,2*target-1+person*.01,episode_id=f"episode-{episode}"))
    result=evaluate(rows,features=(FEATURE,))
    assert result["status"]=="complete"
    assert result["support"]["positive_episodes"]==24
    assert result["support_gate_pass"] is True
    assert result["support_gate_enforced"] is True
    assert result["scientific_measurement_validation_established"] is False


def test_nondefault_regularization_is_not_silently_tuned():
    with pytest.raises(ValueError,match="freezes C=1"):
        fit([row("a",0,-1),row("b",1,1)],(FEATURE,),c=10)


def assignment_window(person,question,value,*,condition="assisted",role="interview",**extra):
    return {"participant_id":person,"question_id":question,"assigned_condition":condition,"role":role,
            "features":{ASSIGNMENT_FEATURES[0]:value},**extra}


def test_recorded_assignment_aggregation_weights_questions_equally_despite_window_density():
    first=assignment_window("person-a","q1",.2)
    second=assignment_window("person-a","q2",.8)
    second["features"][ASSIGNMENT_FEATURES[1]]=0
    base=assignment_rows([first,second])[0]
    dense=assignment_rows([deepcopy(first) for _ in range(100)]+[second])[0]
    assert dense["features"][ASSIGNMENT_FEATURES[0]]==pytest.approx(.5)
    assert dense["features"]==base["features"]
    assert dense["features"][ASSIGNMENT_FEATURES[1]]==0
    assert dense["features"][ASSIGNMENT_FEATURES[2]] is None
    assert dense["feature_question_support"][ASSIGNMENT_FEATURES[0]]==2
    assert dense["feature_question_support"][ASSIGNMENT_FEATURES[1]]==1
    assert dense["question_count"]==2


def test_assignment_target_comes_only_from_recorded_metadata_and_never_enters_predictors():
    assisted=assignment_window("assisted-person",None,.1,response_id="response-1",target=0)
    unassisted=assignment_window("unassisted-person","q1",.9,condition="unassisted",target=1)
    assisted["features"].update({"assigned_condition":"unassisted","target":0,"participant_id":"leak"})
    unassisted["features"].update({"assigned_condition":"assisted","target":1,"participant_id":"leak"})
    aggregated=assignment_rows([assisted,unassisted])
    by_person={item["participant_id"]:item for item in aggregated}
    assert by_person["assisted-person"]["target"]==1
    assert by_person["unassisted-person"]["target"]==0
    for item in aggregated:
        assert item["target_source"]=="assigned_condition"
        assert set(item["features"])==set(ASSIGNMENT_FEATURES)
        assert "assigned_condition" not in item["features"] and "target" not in item["features"]


def test_assignment_and_labeled_display_admission_exclude_practice_reading_and_unknown_condition():
    records=[assignment_window("main","q1",.2),
             assignment_window("main","practice",999,condition="unassisted",role="practice"),
             assignment_window("main","reading",999,condition="unassisted",role="reading"),
             assignment_window("practice-only","practice",999,role="practice"),
             assignment_window("unknown","q1",.5,condition=None)]
    aggregated=assignment_rows(records)
    assert len(aggregated)==1 and aggregated[0]["participant_id"]=="main"
    assert aggregated[0]["features"][ASSIGNMENT_FEATURES[0]]==.2
    labeled=[row("main",0,0,role="interview"),row("practice",1,999,role="practice"),row("reading",1,999,role="reading")]
    kept,excluded=eligible_rows(labeled)
    assert [item["participant_id"] for item in kept]==["main"]
    assert {item["reason"] for item in excluded}=={"outside_main_interview_role"}


@pytest.mark.parametrize("case",["participant_missing","question_missing","contradictory_assignment"])
def test_assignment_aggregation_rejects_missing_identity_and_contradictory_recorded_assignments(case):
    records=[assignment_window("main","q1",.2)]
    if case=="participant_missing":records.append(assignment_window(None,"q2",.3))
    elif case=="question_missing":records.append(assignment_window("main",None,.3))
    else:records.append(assignment_window("main","q2",.3,condition="unassisted"))
    with pytest.raises(ValueError,match="IDs|Inconsistent"):
        assignment_rows(records)
