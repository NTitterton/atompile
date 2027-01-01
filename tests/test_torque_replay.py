"""Fit historical baselines using the original 88 examples only."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import torque_replay as r

m = r.m


def test_read_without_new_forces(monkeypatch):
    d = {}
    h = {}
    for k, name in m.PLANS.items():
        if k in ("forces", "result"):
            d[k] = h[k] = None
            continue
        path = (
            Path("configs") / (name[6:] + ".json")
            if name.startswith("rules-")
            else Path("reports") / (name + ".json")
        )
        d[k] = json.loads(path.read_bytes())
        h[k] = r.b.digest(path)
    r.sources(d, h)
    monkeypatch.setattr(Path, "read_bytes", lambda _: pytest.fail("Unexpected checkout read"))
    q, votes = r.predictions(d, h, d["choices"]["blocks"])
    assert len(q) == 28
    assert votes["bids"]["league"] == votes["bids"]["logistic"]
    assert len(list(m.decisions("forecaster", q, votes))) == 504
    assert len(list(m.decisions("inspector", q, votes))) == 336
    d["questions"]["cases"][0]["arm"] = "spring"
    with pytest.raises(ValueError):
        r.predictions(d, h, d["choices"]["blocks"])
    h["rest"] = "b" * 64
    with pytest.raises(ValueError):
        r.sources(d, h)


def test_omit_history_and_shifted():
    votes = json.loads(m.b.PICKS.read_bytes())["decisions"]
    signs = np.ones((28, 8), dtype=np.int64)
    signs[24, 7] = 0
    signs[1::4] = 0
    values = {
        arm: [n for i, n in enumerate(m.GRID) if signs[i * 4 + j].all()]
        for j, arm in enumerate(m.ARMS)
    }
    scores = {}
    for i in range(28):
        k = f"{m.ARMS[i % 4]}-{m.GRID[i // 4]}"
        scores[k] = {tag: dict(passed=bool(x)) for tag, x in zip(m.LABELS, signs[i], strict=True)}
    d = {"result": r.b.grade(signs, values, votes)}
    result = r.grade(d, dict(directions=scores), votes)
    assert max(result["accepted"]["loss"]) == 1060 and not result["accepted"]["original"]
    assert result["results"]["league"]["mean_pN_nm"] == 750
    rows = list(m.bids(m.t.plan(), votes, result))
    assert len(rows) == 104 and all(x["arm"] != "shifted" for x in rows)
    assert sum(x["abstained"] for x in rows if x["player"] == "league") == 1
    d["result"]["primary_pN_nm"] = 1
    with pytest.raises(ValueError):
        r.grade(d, dict(directions=scores), votes)
