import math

import numpy as np
import pytest

from analysis.pilot_features.direct_feature_assistance import aggregate, association, adjust, lopo


def row(person, clip, value, index=0, selected=True):
    return dict(participant_id=person, response_id=clip, question_id=clip,
                start=5*index, end=5*(index+1), analysis_selected=selected,
                features={"f": value})


def test_recordings_and_people_are_not_weighted_by_number_of_windows():
    windows = [row("a", "short", 0)] + [row("a", "long", 10, i) for i in range(9)]
    windows += [row("b", "none", None), row("a", "excluded_prompt", 100, selected=False)]
    clips, people = aggregate(windows, "f", ["a", "b"])
    assert people[0]["value"] == 5  # Pooled-window mutation would give 9.
    assert people[0]["eligible_windows"] == 10
    assert people[1]["value"] is None  # Missing opportunity cannot become zero.
    assert people[1]["coverage"] == 0
    assert len(clips) == 3


def test_exact_permutations_include_original_and_keep_participants_as_units():
    result = association(list(range(7)), [0, 0, 0, 0, 1, 1, 1])
    assert result["permutations"] == 35
    assert result["extreme_assignments"] == 2
    assert result["exact_p"] == 2/35
    assert result["rank_biserial"] == 1
    assert result["leave_one_same_direction_fraction"] == 1


def test_absolute_mean_tail_can_have_one_extreme_assignment():
    result = association([0, 1, 2, 3, 4, 5, 100], [0, 0, 0, 0, 1, 1, 1])
    assert result["exact_p"] == 1/35
    assert result["exact_p"] > 0


def test_missing_people_reduce_permutation_population_without_imputation():
    result = association([0, 1, 2, 3, 4, 5, None], [0, 0, 0, 0, 1, 1, 1])
    assert (result["n_assisted"], result["n_unassisted"]) == (2, 4)
    assert result["permutations"] == math.comb(6, 2)
    sparse = association([0, None, 2, None], [0, 0, 1, 1])
    assert sparse["status"] == "descriptive_only"
    assert "exact_p" not in sparse


def test_corrections_include_whole_family_and_restore_input_order():
    bh, by, holm = adjust([.01, .04, .03])
    assert bh == pytest.approx([.03, .04, .04])
    assert by == pytest.approx(np.array(bh)*(1+1/2+1/3))
    assert holm == pytest.approx([.03, .06, .06])


def test_lopo_train_scaling_excludes_extreme_held_person():
    x, y = [0, 1, 2, 3, 4, 5, 1000], [0, 0, 0, 0, 1, 1, 1]
    people = list("abcdefg")
    result = lopo(x, y, people)
    fold = result["folds"][-1]
    assert fold["training_mean"] == 2.5
    assert fold["training_scale"] == pytest.approx(np.std(x[:-1]))
    assert fold["training_people"] == people[:-1]
    assert result["metrics"]["n"] == 7
    assert result["fixed_half_metrics"]["brier"] == .25


def test_lopo_constant_training_fallback_is_explicit_and_included():
    result = lopo([0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 1, 1, 1], list("abcdefg"))
    fold = result["folds"][-1]
    assert fold["constant_training_fallback"]
    assert fold["probability"] == pytest.approx(2/6)
    assert result["metrics"]["n"] == 7


def test_incomplete_or_globally_constant_feature_has_no_headline_prediction():
    y, people = [0, 0, 0, 0, 1, 1, 1], list("abcdefg")
    assert lopo([0, 1, 2, 3, 4, 5, None], y, people)["metrics"] is None
    assert lopo([0]*7, y, people)["metrics"] is None
