"""Compare the standalone support policy against the full decision reader."""

import numpy as np
import pytest

from atompile import support_duel as api
from atompile import support_release as release

m, c, p = api.m, api.c, api.p


def rows():
    return release.read(p.QUESTIONS)["panels"]["test"]


def test_protocol():
    cases = rows()
    assert api.CONTEXTS == (384, 256)
    assert api.location(95) == (0, 380)
    assert api.location(96) == (1, 0)
    assert api.location(159) == (1, 252)
    assert api.required("base", None) == ["base"]
    for i in (-1, False, api.TEST):
        with pytest.raises(ValueError):
            api.index(i)
    for method, seed in (
        ("base", p.SEEDS[0]),
        ("unknown", None),
        ("fixed", 0),
        ("league", float(p.SEEDS[0])),
    ):
        with pytest.raises(ValueError):
            api.required(method, seed)
    f = release.read(p.QUESTIONS)["features"]
    for i, row in enumerate(cases):
        obj = release.request(cases, i)
        x = api.expand(f, obj)
        assert x["inputs"] == row["inputs"] and set(x) == {"removed", "menu", "inputs"}
    for bad in (
        dict(obj, id=9),
        dict(obj, menu=[1] * 4),
        dict(obj, menu=[0, 1, 2, True]),
        dict(obj, removed=obj["removed"][::-1]),
        dict(obj, menu=[0, 2, 3, 77]),
        dict(obj, menu=tuple(obj["menu"])),
        [],
        dict(obj, removed=[1.5, 2, 3, 4, 5]),
    ):
        with pytest.raises(ValueError):
            api.request(bad)
    with pytest.raises(ValueError):
        api.expand({}, obj)
    with pytest.raises(ValueError):
        api.expand(
            f,
            dict(
                obj,
                menu=[
                    0,
                    1,
                    2,
                    next(j for j, v in enumerate(f["chains"][20:]) if j > 2 and len(v[1]) != 8),
                ],
            ),
        )


def test_full_synthetic():
    cases = rows()
    rng = np.random.default_rng(137)
    parts = [
        {key: rng.normal(size=(n, m.WIDTH)).astype(np.float32) for key in c.order(False)}
        for n in api.CONTEXTS
    ]
    raw = {str(j): c.pack(values, len(values["base"])) for j, values in enumerate(parts)}
    for name, x, y in c.probabilities(cases, raw):
        policy, _, z = name.partition("-")
        seed = int(z) if z else None
        if policy == "native":
            policy = "base"
        selectors = c.choices(cases, x)
        axes = c.axes(y)
        for i in (0, 1, 3, 52, 95, 96, 159):
            part, _ = api.location(i)
            scores = api.choose(parts[part], i, policy, seed)
            out = api.describe(cases[i], policy, seed, scores)
            assert out["restoration"] == selectors[i]
            assert out["diameter"] == axes[i]
            col = cases[i]["menu"].index(selectors[i])
            assert out["option"] == m.LETTERS[col]
            assert out["selected_axis"] == axes[i][col]
            assert out["sector_pair"] == p.AXES[axes[i][col]]
            np.testing.assert_array_equal(out["repair_probabilities"], x[i])
            np.testing.assert_array_equal(out["challenge_probabilities"], y[i])


def test_order_and_ties():
    row = rows()[0]
    scores = {"base": np.zeros((4, 20), np.float32)}
    out = api.describe(row, "base", None, scores)
    assert out["restoration"] == min(row["menu"])
    assert out["diameter"] == [0] * 4
    for s in p.SHIFTS:
        scores["base"][s, (3 - s) % 4] = 4
        for opt in p.SHIFTS:
            scores["base"][s, 4 + 4 * ((opt - s) % 4) + opt] = 5
    out = api.describe(row, "base", None, scores)
    assert out["option"] == "D" and out["diameter"] == [0, 1, 2, 3]
    for bad in (
        None,
        [[1]],
        np.zeros((4, 20)),
        np.full((4, 20), np.nan, dtype=np.float32),
        np.zeros((4, 19), np.float32),
    ):
        with pytest.raises(ValueError):
            api.describe(row, "base", None, {"base": bad})


def test_read_without_targets(monkeypatch):
    cases = rows()
    calls = []
    seed = p.SEEDS[2]
    keys = api.required("league", seed)
    data = [dict(id=0, player=k, shift=i, logits=[0.0] * 20) for k in keys for i in p.SHIFTS]

    def stream(db, name, part):
        calls.append((name, part))
        return iter(m.menus(cases) if name == "inputs" else data)

    monkeypatch.setattr(m.joined, "rows", stream)
    out = api.recorded(None, 0, "league", seed)
    assert calls == [("inputs", "test"), ("readouts", "test")]
    assert out["restoration"] == c.pick(cases[0], c.game.inputs(cases)[0])
    assert out["diameter"] == [0] * 4
    data[0]["shift"] = 1
    with pytest.raises(ValueError, match="displaced"):
        api.recorded(None, 0, "league", seed)
