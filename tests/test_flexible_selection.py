"""No changed load measurement is needed to rebuild a finalist."""

from functools import lru_cache

import numpy as np
import pytest

from nanollm.workshop import flexible_exchange as m


@lru_cache(maxsize=1)
def cases():
    return m.g.read(m.settings()["sources"][str(m.g.PLAN)])["test"]


def test_locked_old_parents_and_one_available_move():
    values = cases()
    selected = m.parents(values)
    parents = selected["parents"]
    assert [q["moves"] for q in parents] == [285, 372, 192, 242, 185, 327]
    assert [q["prior_return"] for q in parents] == [False] + [True] * 5
    for q in parents:
        menu, row = values[q["index"]]
        part, data = m.rebuild(menu, row, 0, q["arcs"], selected["fixture"])
        assert len(part.atoms.numbers) == sum(q["counts"][:2])
        assert 2 <= len(data["remove"]) == len(data["fill"]) <= m.g.p.MAX_CHAIN
        assert data["drawing"]["xyz"] != q["drawing"]["xyz"]
        assert data["carbon_sha256"] != q["parent"]
    if m.SELECT.exists():
        assert m.read(m.SELECT, m.digest(m.SELECT)) == selected


def test_nominating_only_from_public_scores():
    menu, row = cases()[79]
    n = len(row["chains"])
    rng = np.random.default_rng(314)
    raw = {
        "original": {
            k: [rng.normal(size=n + 8 * (k == "base")).tolist()] for k in m.api.t.DESIGNERS
        }
    }
    first = {
        k: [int(m.api.a.joint(v[0][:n], row["pairs"]).argmax())] for k, v in raw["original"].items()
    }
    coeff = dict(intercept=0, center=[0] * 18, scale=[1] * 18, slopes=[0] * 18)
    controls = {k: [v] for k, v in m.api.a.recommend(row, coeff).items()}
    note = dict(
        ids=[menu["id"]],
        answers=dict(original=dict(designers=first), controls=controls),
        linear=coeff,
    )
    out = m.api.choose(row, 0, note, raw)
    assert set(out["moves"]) == set(m.api.METHODS)
    for role in m.api.ROLES:
        assert out["moves"][role] in [first[f"{role}-{seed}"][0] for seed in m.api.t.SEEDS]
    first["base"][0] = (first["base"][0] + 1) % len(row["pairs"])
    with pytest.raises(ValueError, match="submission"):
        m.api.choose(row, 0, note, raw)


def test_chosen_drawings():
    if not m.PLAN.exists():
        pytest.skip("Awaiting the model commitments")
    pytest.importorskip("torch")
    data = m.read(m.PLAN, m.digest(m.PLAN))
    jobs = m.jobs(m.digest(m.PLAN))
    assert len(jobs) == data["distinct"] == len(set(job[0] for job in jobs))
    assert 6 <= len(jobs) <= 36
    assert {x["id"] for x in data["submitted"]} == {
        x["id"] for x in m.read(m.SELECT, data["selection"])["parents"]
    }
