"""The unit of comparison is an assigned trial, including repeated finalists."""

from copy import deepcopy

import pytest

from atompile import regrow_results as a


def synthetic():
    stamps = {}
    rows = {}
    values = {}
    for i, k in enumerate(a.m.STARTS):
        mass = [113514414, 113986875][i]
        for name in a.m.ALL:
            win = name in ["ridge", "2731503-league", "2731504-league"] or (
                i == 1 and name in ["2731505-supervised", "2731505-league"]
            )
            status = "passed" if win else "unresolved" if name.endswith("-direct") else "failed"
            uid = f"{i}.{status}"
            info = stamps.setdefault(
                uid, dict(source=k, body=dict(carbon_sha256=uid, pair_mDa=mass), policies=[])
            )
            info["policies"].append(name)
            rows[k + "." + name] = dict(
                source=k,
                carbon_sha256=uid,
                policy=name,
                candidate_solves=36,
                unused=0,
                pair_mDa=mass,
                accepted=7,
                change_ppm=80.0,
            )
            values[uid] = dict(status=status, loaded_mdeg=[33.0] * 4 if win else [45.0] * 4)
    return dict(paths=rows, finalists=stamps), values


def test_primary():
    a1, b = synthetic()
    out = a.grade(a1, b)
    assert out["distinct"] == 6 and out["status"]["passed"] == 2
    assert out["scores"]["league"]["passed"] == 5
    assert out["scores"]["league"]["trials"] == 6
    assert out["scores"]["league"]["fraction"] == 5 / 6
    assert out["scores"]["league"]["distinct"] == 3
    assert out["scores"]["ridge"]["fraction"] == 1
    assert out["scores"]["direct"]["unresolved"] == 6
    assert out["primary"]["difference"] == 4 / 6
    assert out["primary"]["by_seed"] == {"2731503": 1, "2731504": 1, "2731505": 0}
    assert out["primary"]["joint"] == dict(both=1, league_only=4, neither=1, control_only=0)
    assert out["reward"]["difference"] == 5 / 6
    assert out["lightest_mDa"] == 113514414 and out["lightest"] == ["0.passed"]


def test_unresolved_stays_in_denominator():
    a1, b = synthetic()
    for item in b.values():
        item["status"] = "unresolved"
    d = a.grade(a1, b)
    assert d["lightest_mDa"] is None and d["lightest"] == []
    assert d["scores"]["league"]["fraction"] == 0
    assert d["primary"]["joint"]["neither"] == 6
    assert all(q["maximum_mdeg"] is None for q in d["paths"].values())


def test_corrupt_joins():
    for index in range(7):
        x, y = synthetic()
        p = next(iter(x["paths"].values()))
        if index == 0:
            p["unused"] = 1
        elif index == 1:
            p["policy"] = "unknown"
        elif index == 2:
            y.pop("0.passed")
        elif index == 3:
            x["finalists"]["0.passed"]["policies"].append("ridge")
        elif index == 4:
            y["0.passed"]["loaded_mdeg"].pop()
        elif index == 5:
            x["finalists"]["1.unresolved"]["body"]["pair_mDa"] += 1
        else:
            p["change_ppm"] = float("inf")
        with pytest.raises(ValueError):
            a.grade(x, y)


def test_incomplete():
    cfg = dict(load_pN_nm=[0, 1000, 0])
    item = dict(failure="unstable", readings=[dict(index=0, load_pN_nm=0)])
    assert a.assess(cfg, item)["invalid"] == [[1, "unstable"]]
    changed = deepcopy(item)
    changed["readings"][0]["index"] = 1
    with pytest.raises(ValueError):
        a.assess(cfg, changed)
    with pytest.raises(ValueError):
        a.contrast({}, "base")
