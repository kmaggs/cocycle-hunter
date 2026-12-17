"""Coverage tests for byte-level input reconstruction."""

import hashlib

import pytest

from .provenance import compare_inputs


def test_input_replay_rejects_partial_or_altered_files(tmp_path):
    fresh = tmp_path / "new"
    original = tmp_path / "old"
    fresh.mkdir()
    original.mkdir()
    with pytest.raises(ValueError, match="Incomplete"):
        compare_inputs(fresh, original)
    (original / "first").write_bytes(b"test")
    with pytest.raises(ValueError, match="Incomplete"):
        compare_inputs(fresh, original)
    (fresh / "first").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Fresh data differ"):
        compare_inputs(fresh, original)
    (fresh / "first").write_bytes(b"test")
    assert compare_inputs(fresh, original) == {"first": hashlib.sha256(b"test").hexdigest()}
    (fresh / "unexpected").touch()
    with pytest.raises(ValueError, match="Incomplete"):
        compare_inputs(fresh, original)
