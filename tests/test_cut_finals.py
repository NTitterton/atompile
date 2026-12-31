"""Check the direct scoring and repeated group order before launching any new drawing."""

from copy import deepcopy

import numpy as np
import pytest

from nanollm.workshop import cut_finals as r

c = r.c


@pytest.mark.parametrize("n", range(1, 5))
def test_all_jobs(n, tmp_path, monkeypatch):
    names = [c.s.name(j) for j in range(n)]
    jobs = r.order(names, "measure")
    assert len(jobs) == 32 * n and r.order(names, "repeat") == jobs[::-1]
    seen = []
    monkeypatch.setattr(r, "prepare", lambda *args: (dict(names=names), {}))
    monkeypatch.setattr(r.m.f, "budget", lambda *args: None)
    monkeypatch.setattr(r.m, "inventory", lambda *args: None)

    def visit(root, phase, key, stamp, reserve):
        seen.append((phase, key))
        return 1

    monkeypatch.setattr(r.m, "visit", visit)
    for mode in r.m.PHASES:
        r.run(mode, tmp_path, "a" * 64, 1, 1)
    assert [k for ph, k in seen if ph == "measure"] == jobs
    assert [k for ph, k in seen if ph == "repeat"] == jobs[::-1]
    for bad in ([], names + [names[0]], ["0" * 16] * 5):
        with pytest.raises(ValueError):
            r.order(bad, "measure")
    with pytest.raises(ValueError):
        r.run("measure", tmp_path, "a" * 64, 0, 1)


def test_first_guess_outside_refinement():
    low, top = c.s.name(1), c.s.name(2)
    one = c.s.Outcome(1, 0, "0" * 64).pack()
    two = c.s.Outcome(3, 0, "2" * 64).pack()
    out = dict(proposals={k: top for k in c.ARMS}, arms={k: dict(shortlist=[top]) for k in c.ARMS})
    out["proposals"][c.FINAL[-1]] = low
    records = {k: dict(screen=[[low, two], [top, one]], refine=[[top, two, one]]) for k in c.ARMS}
    forecast = r.score.predictions(out, records)
    assert set(forecast[c.FINAL[-1]]) == {"20fs"}
    for k in c.ARMS:
        assert np.flatnonzero(forecast[k]["paired"]).tolist() == [0]
        assert np.flatnonzero(forecast[k]["5fs"]).tolist() == [0, 1]
    records["neighbors"]["screen"].append([low, two])
    with pytest.raises(ValueError):
        r.score.predictions(out, records)


def test_historical_reference_and_complete_merge(monkeypatch):
    """Use the five other earlier patterns to test the new scoring and two baselines."""
    if not r.previous.RECORDS.is_file():
        pytest.skip("Need earlier launch controls")
    old, uniform = r.historical()
    assert r.score.grade.matched(old).sum() == 118
    assert r.score.grade.matched(uniform).sum() == 111
    data = r.m.common.read(r.previous.RECORDS, r.m.common.LIMIT)
    gears = r.search.load(r.search.OUT)["drawings"]
    names = sorted(set(gears) - {c.PREVIOUS})[:4]
    rows = [item for item in data if item["key"][2] in names]
    offers = dict(zip(c.FINAL, names, strict=True))
    stamp = dict(names=names, proposals=offers, drawings={w: gears[w] for w in names})
    estimates = {k: {"20fs": np.ones(128, dtype=bool)} for k in offers}
    monkeypatch.setattr(r, "historical", lambda: (old, uniform))
    result = r.evaluate(stamp, rows, estimates)
    assert result["recorded"] == result["repeated"] == 1024
    assert result["primary"]["passed_reference"] == 118
    assert result["primary"]["name"] == names[0]
    assert result["improved"] == (result["primary"]["passed_candidate"] > 118)
    for method, name in offers.items():
        meta = result["results"][name]
        paired = meta["previous"]["both"]
        assert paired["passed_candidate"] == int(meta["passed"], 16).bit_count()
        assert len(paired["gained"]) - len(paired["lost"]) == paired["change"]
        assert meta["uniform"]["both"]["passed_reference"] == 111
        assert result["estimates"][method]["20fs"]["false_pass"] == 128 - paired["passed_candidate"]
    accepted = deepcopy(stamp)
    accepted["proposals"]["neighbors"] = c.PREVIOUS
    with pytest.raises(ValueError):
        r.evaluate(accepted, rows, estimates)
    with pytest.raises(ValueError):
        r.evaluate(stamp, rows[:-1], estimates)


def test_issued_selection():
    if not c.SELECTION.exists():
        pytest.skip("Waiting for the screen")
    stamp, estimates = r.prepare(r.digest(c.SELECTION), False)
    assert set(estimates) == set(c.FINAL)
    assert sorted(set(stamp["proposals"].values())) == stamp["names"]
    assert {x["mass_mDa"] for x in stamp["drawings"].values()} == {115570736}


def test_replay():
    if not r.OUT.exists():
        pytest.skip("Waiting for both direct traversals")
    a = r.archive("check", None, r.digest(c.SELECTION), None)
    assert a["recorded"] == a["repeated"] == len(a["names"]) * 256
    assert a["improved"] == (a["primary"]["passed_candidate"] > 118)
