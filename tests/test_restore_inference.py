"""Lightweight path tests for the two model passes."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")

from nanollm.workshop import restore_players as play


def test_no_write_inside_weights(tmp_path):
    for weights, root in (
        (tmp_path, tmp_path),
        (tmp_path, tmp_path / "nested"),
        (tmp_path / "w", tmp_path),
    ):
        with pytest.raises(ValueError):
            play.predict("first", None, weights, root, 1)


def test_wrong_mode(tmp_path):
    with pytest.raises(ValueError):
        play.predict("train", None, tmp_path / "weights", tmp_path / "runs", 1)


def test_never_overwrite_or_score_a_partial_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(play.r, "PICKS", tmp_path / "picks.json")
    monkeypatch.setattr(play, "prepare", lambda *args: (None, {}, {}))
    with pytest.raises(ValueError):
        play.record(None, tmp_path, "id", False, 1)
    assert not play.r.PICKS.exists()
    (tmp_path / "first.json").write_bytes(play.r.encode(dict(raw={"hidden": "abc"})))
    (tmp_path / "repeat.json").write_bytes(play.r.encode(dict(raw={"hidden": "def"})))
    with pytest.raises(ValueError, match="Different model"):
        play.record(None, tmp_path, "id", False, 1)
    assert not play.r.PICKS.exists()
    play.r.PICKS.write_bytes(b"kept")
    with pytest.raises(ValueError):
        play.record(None, tmp_path, "id", False, 1)
    assert play.r.PICKS.read_bytes() == b"kept"
