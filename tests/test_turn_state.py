"""Replaying one prompt must not depend on other records or on a score table."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import load, save

from nanollm.gears import turn_exam, turn_head, turn_live, turn_state


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    p = tmp_path_factory.mktemp("state") / "turn.safetensors"
    sample = turn_state.export(p, 10)
    return p, sample


def test_one_prompt_and_fresh_commands(record, monkeypatch):
    path, saved = record
    assert turn_state.read(path, sha256=saved.sha256).row == saved.row
    assert path.stat().st_size < turn_state.MAX_BYTES

    def no_archive(*args, **kwargs):
        pytest.fail("Reading the test records during one-question inference")

    monkeypatch.setattr(turn_exam, "questions", no_archive)
    monkeypatch.setattr(turn_head, "states_for", no_archive)
    raw, rec = turn_live.indexed(1, {"full.league", "motion.direct"}, observation=saved)
    assert raw == saved.row["details"]
    assert rec["players"]["motion.direct"]["code"] == "231"
    assert rec["players"]["full.league"]["code"] == "100"
    assert rec["players"]["motion.direct"]["replay"]["states"] == saved.sha256
    assert rec["index"] is None
    with pytest.raises(ValueError):
        turn_live.indexed(2, {"motion.direct"}, observation=saved)
    with pytest.raises(ValueError):
        turn_head.replay(
            [dict(saved.row, id="not-this-one")],
            "full.sft",
            None,
            None,
            1.0,
            1,
            1,
            observation=saved,
        )


def test_bad_state(tmp_path, record):
    p, obs = record
    path = tmp_path / "changed"
    with pytest.raises(FileExistsError):
        turn_state.write(p, obs.row["prompt"], obs.row["details"], obs.values)
    with pytest.raises(ValueError):
        turn_state.read(p, sha256="f" * 64)
    with pytest.raises(ValueError):
        turn_state.metadata(obs.row["prompt"], turn_exam.questions()[5]["details"])
    for key in ["native", "binding", "metadata", "max_other"]:
        data = load(p.read_bytes())
        data[key] = data[key].copy()
        data[key].reshape(-1)[0] += 1
        path.write_bytes(save(data))
        with pytest.raises(ValueError):
            turn_state.read(path)
    for raw in (b"", b"[]", b"a" * (turn_state.MAX_BYTES + 1)):
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            turn_state.read(path)
    for patch in (
        {"hidden": np.full((1, 2880), 0.1001, np.float32)},
        {"max_other": obs.values["other_log_z"] + 1},
        {"native": np.zeros((1, 74), np.float32)},
    ):
        with pytest.raises(ValueError):
            turn_state.write(path, obs.row["prompt"], obs.row["details"], obs.values | patch)
    for index in [0, 961, True]:
        with pytest.raises(ValueError):
            turn_state.export(path, index)


def test_projection_on_a_recorded_hidden_state(record, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    capture = importlib.import_module("record_turn_state")
    _, obs = record
    ids = turn_head.tokens()
    mapping = dict(zip(turn_head.ta.CODES, ids, strict=True))
    h = torch.tensor(obs.values["hidden"], dtype=torch.bfloat16)
    scores = torch.full((1, turn_head.VOCAB), -2.0, dtype=torch.float32)
    scores[:, ids] = torch.tensor(obs.values["native"])

    def hidden(tokens):
        assert tokens.tolist() == [[13, 8, 2]]
        return torch.cat([torch.zeros(1, 2, h.shape[1], dtype=h.dtype), h[:, None, :]], dim=1)

    def project(last):
        assert torch.equal(last, h)
        return scores.clone()

    model = SimpleNamespace(
        name="gpt-oss",
        projection=SimpleNamespace(weight=h),
        width=h.shape[1],
        hidden=hidden,
        logits=project,
    )
    codec = SimpleNamespace(
        revision=turn_head.REVISION, single=mapping.__getitem__, prompt=lambda prompt: [13, 8, 2]
    )
    out = capture.extract(model, codec, obs.row["prompt"])
    assert np.array_equal(out["hidden"], obs.values["hidden"])
    assert np.array_equal(out["native"], obs.values["native"])
    assert out["max_other"][0] == -2.0
    assert np.isclose(out["other_log_z"][0], np.log(turn_head.VOCAB - len(ids)) - 2)
    codec.revision = "wrong"
    with pytest.raises(ValueError):
        capture.extract(model, codec, obs.row["prompt"])
