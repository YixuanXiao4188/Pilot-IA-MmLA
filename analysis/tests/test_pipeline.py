import pytest

from pilot_features.pipeline import _run_component, extract_clip


def test_regular_source_guard_rejects_symlink_before_following_it(tmp_path):
    source = tmp_path / "recording.mov"
    source.write_bytes(b"not decoded: symlink guard must run first")
    link = tmp_path / "linked.mov"
    link.symlink_to(source)
    with pytest.raises(ValueError, match="regular media"):
        extract_clip(link, tmp_path / "output", tmp_path / "models")
    assert not (tmp_path / "output").exists()


def test_component_failure_is_explicit_and_leaves_other_components_runnable():
    def missing_model():
        raise FileNotFoundError("control: missing checkpoint")
    bad = _run_component(missing_model)
    good = _run_component(lambda: {"status": "complete"})
    assert bad["status"] == "failed"
    assert bad["samples_file"] is None
    assert bad["metadata"]["error_type"] == "FileNotFoundError"
    assert good["status"] == "complete"
