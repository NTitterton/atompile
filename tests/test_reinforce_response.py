"""Verify the Reinforce procedure against both original misses, with no new labels."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def fixture(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import reinforce_response as s

    cfg = s.n.settings()
    records = s.r.read(s.r.REPORT)
    keys = list(cfg["parents"].values())
    plan = dict(
        history="a" * 64,
        finalists={
            k: dict(body=records["finalists"][k]["body"], slots=[[name, 0]])
            for name, k in cfg["parents"].items()
        },
    )
    monkeypatch.setattr(s.n, "read", lambda _: plan)
    rules, game, header = s.inputs("c" * 64)
    prev = s.r.read(s.r.LOADED)
    return s, rules, game, header, {k: prev["trials"][k] for k in keys}


def test_same_measurement(fixture):
    s, rules, game, header, trials = fixture
    data = s.combine(rules, header, trials)
    assert header["solver"] == s.r.read(s.r.LOADED)["solver"]
    assert {v["pair_mDa"] for v in header["drawings"].values()} == {s.n.a.START}
    proof = s.r.read(s.r.AUDIT)["drawings"]
    items = {k: proof[k] for k in trials}
    args = SimpleNamespace(choices=header["choices"], loads="f" * 64)
    record = s.metadata(args, data, items)
    assert record["comparison"]["points"] == 18
    assert record["comparison"]["atom_records"] == 18 * 9134
    for i in data["judgments"].values():
        assert i["status"] == "failed" and len(i["failed"]) == 4
    items[next(iter(trials))][1]["applied_pN_nm"] = -1000
    with pytest.raises(ValueError, match="endpoint"):
        s.metadata(args, data, items)


def test_different_repeats(fixture):
    s, rules, game, header, trials = fixture
    uid = next(iter(trials))
    bad = deepcopy(trials)
    bad[uid]["readings"][0]["angle_mdeg"] += 0.001
    with pytest.raises(ValueError, match="did not reproduce"):
        s.combine(rules, header, bad)
    with pytest.raises(ValueError, match="candidate set"):
        s.combine(rules, header, {uid: trials[uid]})
    with pytest.raises(ValueError, match="failure"):
        s.combine(rules, header, {**trials, uid: dict(failure="other", readings=[])})
    game["finalists"].pop(uid)
    with pytest.raises(ValueError, match="nominations"):
        s.inventory(game)


def test_input_guard(fixture, tmp_path):
    s, _, game, _, _ = fixture
    with pytest.raises(ValueError, match="measurement or audit"):
        s.read(s.r.AUDIT, "0" * 64)
    args = SimpleNamespace(root=tmp_path, library=s.r.AUDIT)
    with pytest.raises(ValueError, match="directory inventory"):
        s.audit(
            args, game, dict(solver=dict(library=s.n.digest(s.r.AUDIT)), drawings=game["finalists"])
        )
