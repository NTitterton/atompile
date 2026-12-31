"""Counterfactual actions, event accounting and old vs new readouts."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import challenge_play as player

s = player.rules


def test_read_scores():
    rng = np.random.default_rng(23576)
    raw = {"base": rng.normal(size=(8, 72)).astype(np.float32)}
    raw.update({str(j): rng.normal(size=(8, 64)).astype(np.float32) for j in s.SEEDS})
    assert len(player.extract(raw, 8)) == 4
    for k in raw:
        transformed = {j: v for j, v in raw.items() if j != k}
        with pytest.raises(ValueError):
            player.extract(transformed, 8)
    raw["base"][1, 4] = np.inf
    with pytest.raises(ValueError):
        player.extract(raw, 8)


def test_order_and_input_code():
    assert player.KEYS == ("observed-0", "observed-1", "observed-2", "observed-3")
    assert player.source()[player.__name__] == player.digest(Path(player.__file__))
    with pytest.raises(ValueError):
        player.sealed("")
    with pytest.raises(ValueError):
        player.decisions({}, [], {})


def test_same_proposals(monkeypatch):
    monkeypatch.setattr(s.p, "N", 4)

    def row(mask):
        return SimpleNamespace(passed=mask)

    original = [[row(1 << 5)] for _ in range(4)]
    repairs = [[row(0), row(33), row(96)] + [row(32)] * 45 for _ in range(4)]
    choices = dict(league=[0, 0, 1, 2], uniform=[0, 1, 0, 1], fixed=[1, 1, 1, 1])
    dist = np.eye(8)[[5, 4, 3, 1]]
    out = s.summary(original, repairs, choices, dist)
    assert out["policies"]["fixed"]["wins"] == 4
    assert out["policies"]["league"]["wins"] == 2
    assert out["contrasts"]["league-minus-fixed"]["rate"] == -0.5
    assert out["contrasts"]["league-minus-fixed"]["same_action"] == 1
    assert out["risk"]["learned"] == 0.25
    assert out["risk"]["pooled"] == 0.125
    assert out["risk"]["fixed"] == 0.5
    assert out["risk"]["uniform"] == 0.0625
    assert out["risk"]["most_frequent"] == 5
    with pytest.raises(ValueError):
        s.summary(original, repairs, dict(choices, fixed=[True] * 4), dist)


def test_model_control():
    if not s.FIT.is_file():
        pytest.skip("Awaiting the training comparison")
    receipt = player.sealed(player.pin(s.FIT))
    assert all(row["control_equal"] for row in receipt["run"]["seeds"].values())


def test_saved_scores():
    if not s.PICKS.is_file():
        pytest.skip("Awaiting the fixed proposal")
    args = SimpleNamespace(
        plan=player.pin(s.p.PLAN),
        observed=player.pin(s.p.INIT),
        primary=player.pin(s.p.PICKS),
        fixed=player.pin(s.FIT),
    )
    _, state = player.prepare(args)
    note = player.submitted(state, player.pin(s.PICKS))
    assert len(note["choices"]) == 2048
    assert len(note["runs"]) == 2


def test_results():
    if not s.OUT.is_file():
        pytest.skip("Waiting for the primary results")
    note = json.loads(s.OUT.read_bytes())
    old = json.loads(s.p.REPORT.read_bytes())
    assert note["primary"] == player.pin(s.p.REPORT)
    assert note["fixed"] == player.pin(s.PICKS)
    assert note["policies"]["league"] == old["methods"]["observed"]["league"]
    risk = note["risk"]
    assert risk["learned"] <= risk["possible"] + 1e-12
    assert risk["fixed"] == risk["frequency"][5] / s.p.N
