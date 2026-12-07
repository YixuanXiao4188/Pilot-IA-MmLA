import pytest

from pilot_features.intervals import duration, internal_pauses, intersect, union, windows


def test_union_does_not_double_count_concurrent_labels():
    assert duration([[0, 2], [1, 3], [3, 4]]) == 4
    assert intersect([[0, 2], [4, 6]], [[1, 5]]) == [[1, 2], [4, 5]]


def test_internal_pauses_use_whole_response_and_exclude_audio_gaps():
    speech = [[0, 4.8], [5.5, 7], [8, 10]]
    pauses = internal_pauses(speech, [[0, 10]], [[0, 10]])
    assert pauses == [[4.8, 5.5], [7, 8]]
    assert duration(intersect(pauses, [[0, 5]])) == pytest.approx(0.2)
    assert duration(intersect(pauses, [[5, 10]])) == pytest.approx(1.5)
    assert internal_pauses(speech, [[0, 7.5], [7.8, 10]], [[0, 10]]) == [[4.8, 5.5]]


def test_windows_stay_inside_reviewed_regions():
    assert list(windows([[1, 12], [15, 21]])) == [[5, 10], [15, 20]]
    assert list(windows([[0, 4.9]])) == []
    with pytest.raises(ValueError):
        list(windows([[0, 20]], 0))
