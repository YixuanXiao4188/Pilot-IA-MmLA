import math

from pilot_features.research_pipeline import coverage_table, select_ml_features


def row(values, eligible=None):
    return {"features": values, "qualification": eligible or {k: True for k in values},
            "missing_reasons": {k: "failed_estimator" for k, v in values.items() if v is None},
            "qualification_reasons": {k: "no_required_capture" for k, v in (eligible or {}).items() if not v}}


def test_coverage_never_turns_zero_qualifying_windows_into_success():
    rows = [row({"unavailable": None, "partial": 1}, {"unavailable": False, "partial": True}),
            row({"unavailable": None, "partial": None}, {"unavailable": False, "partial": True})]
    table = {r["feature"]: r for r in coverage_table(rows, {"unavailable": "FE17", "partial": "FE18"})}
    assert table["unavailable"]["qualifying_windows"] == 0
    assert table["unavailable"]["qualifying_completion_fraction"] is None
    assert table["unavailable"]["all_window_fraction"] == 0
    assert table["partial"]["qualifying_completion_fraction"] == .5
    assert table["partial"]["observed_windows"] == 1


def test_ml_core_preserves_ninety_percent_joint_completion_without_labels():
    rows = [row({"a": i if i != 0 else None, "b": i if i != 1 else None, "constant": 0}) for i in range(10)]
    for i, r in enumerate(rows):
        r["target"] = i % 2
        r["participant_id"] = str(i)
    selection = select_ml_features(rows, coverage_table(rows, {"a": "FE01", "b": "FE02", "constant": "FE03"}))
    assert selection["available"] == ["a", "b"]
    assert selection["core"] == ["a"]
    assert len(selection["complete_indices"]) == 9
    assert all("participant" not in name and "target" not in name for name in selection["available"])


def test_observed_zero_is_a_measurement_but_nan_is_not():
    table = coverage_table([row({"x": 0}), row({"x": math.nan}), row({"x": None})], {"x": "FE05"})[0]
    assert table["observed_windows"] == 1
    assert table["distinct_observed_values"] == 1


def test_no_usable_predictors_is_not_a_hundred_percent_complete_ml_dataset():
    rows = [row({"constant": 0}), row({"constant": 0})]
    selection = select_ml_features(rows, coverage_table(rows, {"constant": "FE05"}))
    assert selection["core"] == []
    assert selection["complete_indices"] == []


def test_research_predictors_can_reach_fixed_learner_but_metadata_cannot():
    import pytest
    from pilot_features.learning import _matrix, registered_research_features
    name = "research_visual.head_yaw_mean_deg"
    assert name in registered_research_features()
    assert _matrix([{"features": {name: 2.5}}], (name,)).tolist() == [[2.5]]
    for rejected in ("participant_id", "question_id", "target", "research_visual.pupil_baseline_corrected_change"):
        with pytest.raises(ValueError, match="whitelist"):
            _matrix([{"features": {rejected: 1}}], (rejected,))
