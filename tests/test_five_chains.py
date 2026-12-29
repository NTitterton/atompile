"""Check moving mass, the mask graph and the original control results."""

from __future__ import annotations

import gzip
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from atompile import five_chains as fc
from atompile.fetch import digest


@pytest.fixture(scope="module")
def fixture():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path("scripts").resolve()))
        from workshop import five_chains as s

    study = s.settings()
    q = s.r.read(s.FILES["plan"])
    return s, study, q


def test_selection(fixture):
    s, study, q = fixture
    assert q == s.plan()
    assert len(list(fc.masks())) == 32
    assert len(q["finalists"]) == 30
    assert q["excluded"] == {"ABCD-": "imbalance", "----E": "imbalance"}
    assert q["known"] == ["-----", "A----", "ABC--", "ABCDE"]
    entries = q["finalists"]
    start = entries[q["masks"]["-----"]]["body"]
    for name, uid in q["masks"].items():
        entry = entries[uid]
        assert name == entry["mask"]
        assert entry["center_change_A"] <= 0.05
        chains = [study["chains"][k] for k in name if k != "-"]
        carbons = sum(map(len, chains))
        assert entry["body"]["pair_mDa"] - start["pair_mDa"] == 12011 * carbons + 2016 * len(chains)
        assert entry["atoms"] == 9134 + carbons + 2 * len(chains)


def test_only_recorded_chains(fixture):
    s, study, q = fixture
    with gzip.open(s.n.HISTORY, "rb") as data:
        record = json.load(data)[study["parent"]]
    start, goal = [q["finalists"][q["masks"][tag]]["body"] for tag in ("-----", "ABCDE")]
    chains = fc.identify(record, start, study, goal)
    assert list(map(len, chains)) == [6, 6, 6, 6, 2]
    assert fc.subset(start, chains, "ABCDE") == goal
    with pytest.raises(ValueError, match="mask"):
        fc.subset(start, chains, "ABC-D")
    bad = deepcopy(record)
    bad["immediate"][1]["winner"] = None
    with pytest.raises(ValueError, match="selected move"):
        fc.identify(bad, start, study, goal)
    changed = deepcopy(study)
    changed["chains"]["A"].pop()
    with pytest.raises(ValueError, match="repair"):
        fc.identify(record, start, changed, goal)


def test_contrasts(fixture):
    _, _, q = fixture
    result = {uid: dict(status="failed", loaded_mdeg=[38, 41, 39, -42]) for uid in q["finalists"]}
    for mask in ("A----", "-B---", "ABCDE"):
        result[q["masks"][mask]] = dict(status="passed", loaded_mdeg=[39] * 4)
    result[q["masks"]["--CD-"]] = dict(status="unresolved", loaded_mdeg=[])
    out = fc.scores(q, result)
    assert out["lightest"] == ["A----", "-B---"]
    assert out["saving_mDa"] == 322366 - 74082
    assert out["status"] == dict(passed=3, failed=26, unresolved=1, excluded=2)
    assert out["drawings"]["--CD-"]["maximum_mdeg"] is None
    for info in out["insertions"].values():
        assert info["comparable"] + info["infeasible"] + info["unresolved"] == 16
        assert info["smaller"] + info["greater"] + info["equal"] == info["comparable"]
    a = out["insertions"]["A"]
    assert a["gained_pass"] == 2 and a["lost_pass"] == 1
    assert a["pairs"]["-----"] == dict(after="A----", change_mdeg=-3)
    assert out["insertions"]["E"]["infeasible"] == 2
    del result[q["masks"]["-----"]]
    with pytest.raises(ValueError, match="Incomplete"):
        fc.scores(q, result)


def test_control_must_match(fixture):
    s, _, q = fixture
    source = s.r.read(s.n.LOADS)
    s.check_controls(q, source)
    bad = deepcopy(source)
    bad["trials"][q["masks"]["A----"]]["readings"][2]["angle_mdeg"] += 0.01
    with pytest.raises(ValueError, match="control"):
        s.check_controls(q, bad)


def test_completed_report(fixture):
    s, _, q = fixture
    files = s.FILES
    if not files["grade"].exists():
        pytest.skip("The five-chain force study is still running")
    args = SimpleNamespace(
        phase="grade",
        choices=digest(files["plan"]),
        loads=digest(files["measure"]),
        audit=digest(files["audit"]),
    )
    received = s.run(args)
    assert received == s.r.read(files["grade"])
    assert sum(received["status"].values()) == 32
    assert set(received["drawings"]) == set(fc.masks())
    assert received["minimum_mDa"] <= 113836780
    assert received["drawings"]["ABCDE"]["status"] == "passed"
    assert len(q["known"]) == 4
