"""Pin the two original controls and the first measured mass improvement."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_repeat_grades(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import reinforce_response as command

    path = Path("reports/reinforce-results.json")
    data = json.loads(path.read_bytes())
    case = SimpleNamespace(
        phase="grade", choices=data["choices"], loads=data["loads"], audit=data["audit"]
    )
    assert command.run(case) == data
    cfg, plan, source = command.inputs(data["choices"])
    assert set(source["drawings"]) == set(data["drawings"])
    rows = command.read(command.n.LOADS, data["loads"])
    checked = command.read(command.n.AUDIT, data["audit"])["comparison"]
    previous = command.r.read(command.r.LOADED)
    control = set(rows["drawings"]) & set(previous["drawings"])
    assert len(control) == 2
    assert all(rows["trials"][key] == previous["trials"][key] for key in control)
    assert sum(len(x["readings"]) for x in rows["trials"].values()) == checked["points"]
    counts = []
    for key, trial in rows["trials"].items():
        verdict = command.old.results.assess(cfg, trial)
        assert verdict == rows["judgments"][key]
        if verdict["status"] == "passed":
            counts.append((plan["finalists"][key]["body"]["pair_mDa"], key))
    mass, key = min(counts)
    assert key == data["lightest"]
    assert mass + data["saving_mDa"] == command.n.a.LIMIT
    assert data["status"] == dict(failed=5, passed=3, unresolved=10)
    assert checked["maximum_fd_error_pN_nm"] < 0.073
    assert max(rows["judgments"][key]["loaded_mdeg"]) == pytest.approx(39.68508719)
    assert sorted(counts)[0][0] == 113836780
