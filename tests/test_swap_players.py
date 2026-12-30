"""Exercise the swap controls without a second large-model download."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from nanollm.workshop import probe_swaps as s

g = s.game


def test_tokens_may_not_move(monkeypatch):
    probes = [SimpleNamespace(draft=str(q.register), phases=2) for q in g.q.TEST]

    def prompts(probes, part, order):
        return [next(k for k, v in enumerate(probes) if v is orig) for orig in baseline]

    def tokenize(values, codec, exhaustive):
        return SimpleNamespace(
            ids=torch.tensor(values)[:, None], lengths=torch.full((480, 17), codec), description={}
        )

    baseline = list(probes)
    monkeypatch.setattr(s.b, "prompt_list", prompts)
    monkeypatch.setattr(s.enc, "tokenize", tokenize)
    plan = dict(
        order=s.ORDER,
        feedback=g.OBSERVATIONS,
        columns=s.b.a.stamp(s.t.f.query.mapping(probes, s.ORDER).tolist()),
    )
    ref = tokenize(range(480), 9, False)
    exchange = s.interventions(9, ref, plan, probes, False)
    assert [n for _, _, n in exchange] == [480, 0, 0, 0]
    with pytest.raises(ValueError, match="positions"):
        s.interventions(8, ref, plan, probes, False)
    ref.ids[20] = 0
    with pytest.raises(ValueError, match="Reference inputs"):
        s.interventions(9, ref, plan, probes, False)


def test_unchanged_original():
    p = dict(sha256="s", torch="2", cuda="c", plan={"inputs": 123})
    original = {"runs": [{"prefix": p}]}
    votes = {"base": torch.zeros((480, 72), dtype=torch.float32).numpy()}
    scores = {"base": votes["base"].copy()}
    s.accept(p, scores, original, votes)
    scores["base"][0, 0] = -0.0
    with pytest.raises(ValueError, match="raw scores"):
        s.accept(p, scores, original, votes)
    with pytest.raises(ValueError, match="hidden"):
        s.accept(dict(p, cuda="other"), votes, original, votes)


def test_all_players():
    sims = {k: torch.zeros((480, g.tables.p.width(k))) for k in g.tables.p.PLAYERS}
    assert set(s.checked(sims)) == set(sims)
    bad = dict(sims, base=sims["base"].double())
    with pytest.raises(ValueError, match="float32"):
        s.checked(bad)
    sims["base"][5, 18] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        s.checked(sims)


def test_repeats(monkeypatch):
    monkeypatch.setattr(s, "source", lambda: {})
    ledger = dict(plans=[dict(inputs=k) for k in range(4)], submission=g.SUBMISSION, source={})
    meta = dict(version="probe-swap-play-1", tokens="t", model="a" * 64, source={})
    runs = [
        dict(shift=i, prefix=dict(plan=ledger["plans"][i], sha256=str(i) * 64, torch="t", cuda="c"))
        for i in range(4)
    ]
    ref = runs[0]["prefix"]
    s.agreement(meta, ref, ledger, [runs, runs])
    bad = copy.deepcopy(runs)
    bad[2]["prefix"]["sha256"] = "e" * 64
    with pytest.raises(ValueError, match="repeat"):
        s.agreement(meta, ref, ledger, [runs, bad])
    with pytest.raises(ValueError, match="independent"):
        s.agreement(meta, ref, ledger, [runs])
    with pytest.raises(ValueError, match="repeat"):
        s.agreement(meta, dict(ref, sha256="f" * 64), ledger, [runs, runs])


def test_published():
    if not s.TOKENS.exists():
        pytest.skip("Awaiting the prompt record")
    ledger = s.b.sweep.verify_file(s.TOKENS, s.digest(s.TOKENS))
    assert ledger["submission"] == g.SUBMISSION
    assert ledger["source"] == s.source()
    assert ledger["identical"][0] == g.ROWS
    assert len({v["tokens"]["positions"] for v in ledger["plans"]}) == 1
    assert len({v["tokens"]["inputs"] for v in ledger["plans"]}) == 4
    assert ledger["sources"] == [[g.source(i, d) for i in range(480)] for d in range(4)]


def test_picks():
    if not s.PICKS.exists():
        pytest.skip("Awaiting the two inference runs")
    trials = s.recover(s.digest(s.PICKS))
    assert set(trials) == set(range(4))
    for k in trials.values():
        assert set(k) == set(g.SOURCES)
        assert all(len(v) == 480 for v in k.values())
