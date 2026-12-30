"""Check both the new and crossed presentations against the baseline decoder."""

import importlib

import numpy as np
import pytest

pytest.importorskip("torch")
r = importlib.import_module("nanollm.workshop.feedback_designer")


def probe():
    return r.api.q.Feedback("0" * 16, 2, np.zeros((16, 4, 8), dtype=np.int64))


def test_adjustment_and_tester():
    task = r.api.REQUESTS[-1]
    p = probe()
    seed = r.g.SEEDS[1]
    scores = {k: np.zeros(r.m.old.width(k), dtype="<f4") for k in r.m.old.PLAYERS}
    scores["base"][75] = 10
    scores[r.m.a.label(seed, "league")][75] = 9
    scores[r.m.a.label(seed, "league")][89] = 1
    scores[r.m.a.label(seed, "tester")][1] = 2
    a, b = [r.describe(task, p, "league", seed, scores, k) for k in r.m.VIEWS]
    assert a["decision"] == b["decision"]
    assert a["decision"]["action"] == 89
    assert a["decision"]["start"] == 3 and a["decision"]["code"] == 18
    assert a["decision"]["tester"]["load_pN_nm"] == -1066
    assert b["request"] == dict(site=63, band=14)
    assert b["phases"] == [1, 3]
    assert len(a["prompt"].splitlines()) + 1 == len(b["prompt"].splitlines())
    with pytest.raises(ValueError):
        r.describe(task, p, "league", seed, scores, "other")


@pytest.mark.parametrize("view", r.m.VIEWS)
def test_new_and_recorded_queries(view):
    probes = [probe()] * r.m.N
    p = probes[-1]
    req = r.api.REQUESTS[-1]
    prompts, j, micro = r.context(req, p, 959, probes, view)
    one, pos, batch = r.context(req, p, None, None, view)
    assert (j, micro, len(prompts)) == (15, 4, 16)
    assert one == [prompts[j]] and (pos, batch) == (0, 1)
    with pytest.raises(ValueError):
        r.context(req, p, 958, probes, view)
    with pytest.raises(ValueError):
        r.context(req, p, None, probes, view)


def test_reconstructing_last_choice():
    m = r.m
    seed = r.g.SEEDS[-1]
    idx = m.N - 1
    p = probe()
    values = {
        v: {k: np.broadcast_to(np.float32(0), (m.N, w)) for k, w in m.columns(v).items()}
        for v in m.VIEWS
    }
    view = "plain"
    prod = m.key("informed", view, m.a.label(seed, "league"))
    attack = m.key("informed", view, m.a.label(seed, "tester"))
    scores = values[view]
    scores[prod] = scores[prod].copy()
    scores[prod][-1, 44] = 200
    scores[attack] = scores[attack].copy()
    scores[attack][-1, 3] = 1
    record = r.describe(
        m.api.REQUESTS[-1], p, "league", seed, m.group(scores, "informed", view, idx), view
    )
    word = record["decision"]["word"]
    picks = dict(
        actions={prod: [44] * m.N, "additive": [record["decision"]["additive"]] * m.N},
        words={prod: [word] * m.N},
        testers={attack: [3] * m.N},
    )
    ans = r.recorded({"picks": picks}, values, [p] * m.N, "league", seed, idx, view)
    assert ans["decision"]["action"] == 44 and ans["decision"]["tester"]["index"] == 3
    picks["testers"][attack][-1] = 2
    with pytest.raises(ValueError, match="saved"):
        r.recorded({"picks": picks}, values, [p] * m.N, "league", seed, idx, view)
