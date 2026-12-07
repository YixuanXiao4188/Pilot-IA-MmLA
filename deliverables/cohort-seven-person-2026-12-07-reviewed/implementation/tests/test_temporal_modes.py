import copy
import json
import math

import pytest

from pilot_features.temporal_modes import evaluate_modes, fit_modes, predict_modes, _metrics


def rows(recordings=4):
    return [{"participant_id":"p1","response_id":f"r{r}","source_sha256":f"source{r}",
             "features":{"x":float(i),"optional":None if i%2 else float(i)},
             "targets":{"a":float(i>=2),"b":.8},"assessable":True,"start":i*5,"end":(i+1)*5}
            for r in range(recordings) for i in range(4)]


def test_independent_sigmoids_allow_overlap_not_softmax_and_serialize():
    data=rows();model=fit_modes(data,["x"],["a","b"])
    prediction=predict_modes(model,[data[-1]])[0]
    assert prediction["probabilities"]["a"]+prediction["probabilities"]["b"]>1
    assert model["labels_are_mutually_exclusive"] is False
    assert prediction["probability_calibrated"] is False
    assert model["models"]["b"]["training_prior"]==pytest.approx(.8)
    assert model["models"]["a"]["status"]=="supported"
    json.dumps(model,allow_nan=False)
    json.dumps(evaluate_modes(data,["x"],["a","b"]),allow_nan=False)


def test_soft_targets_are_not_thresholded_for_training():
    data=rows()
    for row in data:row["targets"]["a"]=.2 if row["features"]["x"]<2 else .4
    model=fit_modes(data,["x"],["a"])
    assert model["models"]["a"]["status"]=="supported"
    assert model["models"]["a"]["training_prior"]==pytest.approx(.3)
    assert model["models"]["a"]["support"]["positive_recording_count"]==4


def test_expected_brier_includes_fractional_occupancy_variance():
    data=rows()[:2]
    result=_metrics(data,[.25,.25],[.25,.25])
    assert result["expected_brier"]==pytest.approx(.25*.75)
    assert result["squared_error_to_occupancy"]==0
    assert result["soft_cross_entropy"]==pytest.approx(-.25*math.log(.25)-.75*math.log(.75))
    assert result["secondary_threshold_0_5"]["recall"] is None


def test_clip_duplication_does_not_increase_its_weight_or_change_fit():
    data=rows()
    for row in data:
        if row["response_id"]=="r0":row["targets"]["a"]=1
    duplicated=data+[copy.deepcopy(r) for r in data if r["response_id"]=="r0"]*5
    a=fit_modes(data,["x"],["a"])["models"]["a"]
    b=fit_modes(duplicated,["x"],["a"])["models"]["a"]
    assert a["training_prior"]==pytest.approx(b["training_prior"])
    assert a["coefficients"]==pytest.approx(b["coefficients"],abs=1e-7)
    assert a["intercept"]==pytest.approx(b["intercept"],abs=1e-7)


def test_unknown_masked_labels_do_not_become_negative_or_affect_transforms():
    data=rows();reference=fit_modes(data,["x"],["a"])["models"]["a"]
    unknown={**data[0],"features":{"x":100000},"targets":{"a":0},"assessable":{"a":False}}
    changed=fit_modes(data+[unknown],["x"],["a"])["models"]["a"]
    assert changed["preprocessing"]==reference["preprocessing"]
    assert changed["coefficients"]==pytest.approx(reference["coefficients"])
    assert changed["training_prior"]==reference["training_prior"]


def test_one_positive_recording_and_unobserved_classes_are_unsupported_not_zero():
    data=rows()
    for row in data:
        row["targets"]={"one":float(row["response_id"]=="r0"),"never":0,"always":1}
    model=fit_modes(data,["x"],["one","never","always"])
    assert model["models"]["one"]["reason"]=="positive_support_in_fewer_than_two_recordings"
    assert model["models"]["never"]["reason"]=="no_positive_target_mass"
    assert model["models"]["always"]["reason"]=="no_negative_target_mass"
    prediction=predict_modes(model,[data[0]])[0]
    assert prediction["probabilities"]=={"one":None,"never":None,"always":None}
    assert prediction["label_status"]["never"]=="unsupported"


def test_all_missing_inputs_abstain_partial_missing_is_train_imputed():
    data=rows();model=fit_modes(data,["x","optional"],["a"])
    outputs=predict_modes(model,[{"features":{"x":None,"optional":None}}, {"features":{"x":2,"optional":None}}])
    assert outputs[0]["probabilities"]["a"] is None
    assert outputs[0]["label_status"]["a"]=="abstained_missing_inputs"
    assert outputs[0]["input_status"]["a"]["all_informative_inputs_missing"]
    assert outputs[1]["probabilities"]["a"] is not None
    assert outputs[1]["input_status"]["a"]["imputed_feature_count"]==1


def test_training_only_constant_feature_is_not_enabled_by_test_variation():
    data=rows()
    for row in data:row["features"]["x"]=1
    model=fit_modes(data,["x"],["a"])
    assert model["models"]["a"]["reason"]=="no_varying_informative_training_features"
    assert predict_modes(model,[{"features":{"x":10000}}])[0]["probabilities"]["a"] is None


def test_recording_heldout_preprocessing_never_sees_heldout_outlier():
    data=rows()
    for row in data:
        if row["response_id"]=="r3":row["features"]["x"]+=100000
    evaluation=evaluate_modes(data,["x"],["a"])
    fold=next(f for f in evaluation["folds"] if f["held_out_group"]=="r3")
    assert fold["model"]["models"]["a"]["preprocessing"]["means"]==[1.5]
    assert not set(fold["training_recordings"])&set(fold["held_out_recordings"])
    assert evaluation["evaluation_scope"]=="exploratory_leave_response_id_out"


def test_three_people_use_person_holdout_even_when_response_requested():
    data=[]
    for p in range(3):
        for row in rows(2):
            data.append({**row,"participant_id":f"p{p}","response_id":f"p{p}-"+row["response_id"],
                         "source_sha256":f"p{p}-"+row["source_sha256"]})
    evaluation=evaluate_modes(data,["x"],["a"])
    assert evaluation["group_key"]=="participant_id" and len(evaluation["folds"])==3
    for fold in evaluation["folds"]:
        assert not set(fold["training_participants"])&set(fold["held_out_participants"])


def test_failed_class_folds_are_null_and_do_not_get_success_only_headline():
    data=rows(3)
    for row in data:row["targets"]["a"]=float(row["response_id"] in {"r0","r1"} and row["features"]["x"]>=2)
    evaluation=evaluate_modes(data,["x"],["a"])
    metrics=evaluation["metrics"]["a"]
    assert metrics["support"]["gate_pass"]
    assert 0<metrics["predicted_rows"]<metrics["eligible_rows"]
    assert metrics["model"] is None and metrics["improvement_vs_prior"] is None
    assert metrics["training_prior_baseline"] is not None
    assert len(evaluation["oof_predictions"])==len(data)


def test_unannotated_whole_recording_still_receives_oof_predictions():
    data=rows()
    for row in data:
        if row["response_id"]=="r3":row["targets"]["a"]=None
    evaluation=evaluate_modes(data,["x"],["a"])
    unknown=[r for r in evaluation["oof_predictions"] if r["response_id"]=="r3"]
    assert len(unknown)==4 and all(r["probabilities"]["a"] is not None for r in unknown)
    assert all(r["targets"]["a"] is None for r in unknown)
    assert evaluation["metrics"]["a"]["eligible_rows"]==12


def test_question_grouping_and_source_reuse_guard():
    data=rows()
    for row in data:row["question_id"]="q"+str(int(row["response_id"][1:])//2)
    evaluation=evaluate_modes(data,["x"],["a"],group_key="question_id")
    assert evaluation["evaluation_scope"]=="exploratory_leave_question_id_out"
    bad=copy.deepcopy(data);bad[-1]["response_id"]="different"  # same physical source cannot cross response folds
    with pytest.raises(ValueError,match="physical recording"):
        evaluate_modes(bad,["x"],["a"])


def test_masks_and_invalid_numbers_are_never_silently_coerced():
    data=rows();data[0]["assessable"]={"b":True}
    model=fit_modes(data,["x"],["a"])
    assert model["models"]["a"]["support"]["eligible_rows"]==15
    with pytest.raises(ValueError,match="metadata"):
        fit_modes(data,["participant_id"],["a"])
    data[1]["features"]["x"]=math.nan
    with pytest.raises(ValueError,match="missing evidence must be null"):
        fit_modes(data,["x"],["a"])
    data=rows();data[0]["targets"]["a"]=1.1
    with pytest.raises(ValueError,match="finite fraction"):
        fit_modes(data,["x"],["a"])


def test_complete_oof_reports_metrics_and_prior_on_same_rows():
    evaluation=evaluate_modes(rows(),["x"],["a","b"])
    assert evaluation["status"]=="complete"
    for label in ("a","b"):
        metrics=evaluation["metrics"][label]
        assert metrics["coverage"]==1 and metrics["model"]["rows"]==metrics["training_prior_baseline"]["rows"]==16
        assert set(metrics["model"]["secondary_threshold_0_5"])>={"precision","recall","f1","balanced_accuracy"}
