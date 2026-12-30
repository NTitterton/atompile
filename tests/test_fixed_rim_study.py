"""Verify fixed rim partitions and the reduced-load certificate before a launch."""

import copy
import json

import numpy as np
import pytest

from nanollm.workshop import fixed_rim as f


def test_settings():
    cfg = f.settings()
    assert cfg["mass_mDa"] == 115570736
    assert len(f.sites("fixed")) == 64
    ids = []
    for k in f.g.REGISTERS:
        sub = f.sites(str(k))
        assert len(sub) == 8
        assert all(i % 8 == k for i in sub)
        ids.extend(sub)
    assert sorted(ids) == f.sites("fixed")
    with pytest.raises(ValueError, match="registration"):
        f.sites("8")
    assert f.digest(f.sweep.f.REPORTS["train"]) == f.TRAINING
    offsets = set(map(tuple, cfg["offsets_mA"]))
    assert not offsets.intersection(f.combos.OFFSETS)
    assert cfg["phases_64"] == [1, 3]


def test_steps():
    mat = np.zeros((2, 16, 256), np.int64)
    mat[0, 0] = np.take([40, 2, 3, 4], f.c.LETTERS[:, 0])
    mat[1, 1] = np.take([0, 70, 8, 10], f.c.LETTERS[:, 0])
    result = f.search.minimax(mat, set(), 1)
    assert result["word"] == "2" * 16
    f.verify_steps(result, mat, 1, set())
    item = copy.deepcopy(result)
    item["path"][0]["added"] = 1
    with pytest.raises(ValueError, match="challenger"):
        f.verify_steps(item, mat, 1, set())
    item = copy.deepcopy(result)
    item["path"][-1]["lower"] -= 1
    with pytest.raises(ValueError, match="bound"):
        f.verify_steps(item, mat, 1, set())
    with pytest.raises(ValueError, match="Incomplete"):
        f.verify_steps(dict(result, path=result["path"][:-1]), mat, 1, set())


def test_proof_writes_once(monkeypatch, tmp_path):
    dst = tmp_path / "local.json.gz"
    monkeypatch.setattr(f, "PROOF", dst)
    sample = dict(values=[1000, 2000])
    pin = f.store(sample, False)
    assert pin == f.store(sample, True)
    with pytest.raises(ValueError, match="Different"):
        f.store({}, True)
    with pytest.raises(ValueError, match="Different"):
        f.store({"different": True}, False)


def test_designs():
    if not f.PICKS.exists():
        pytest.skip("Waiting for both directions of the training search")
    doc = f.locked(f.digest(f.PICKS))
    with f.gzip.open(f.PROOF) as stream:
        data = json.load(stream)
    assert len(data["measured"]) == 64
    assert sum(len(row) for row in data["measured"]) * 38 == doc["signed_checks"]
    for k in f.TEAMS:
        costs = []
        for p in f.search.PERIODS:
            d = doc["designs"][k][str(p)]
            item = data["solutions"][k][str(p)]
            assert {a: b for a, b in item.items() if a != "path"} == d
            assert item["path"][-1]["lower"] == item["cost"] == item["path"][-1]["upper"]
            assert d["site"] in f.sites(k)
            assert d["cost"] == max(v for i in f.sites(k) for v in data["measured"][i][d["word"]])
            costs.append(d["cost"])
        assert costs == sorted(costs, reverse=True)
