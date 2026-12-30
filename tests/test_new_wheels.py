"""Verify a pilot inventory including both directions of a potential competing move."""

import json
from copy import deepcopy

import pytest

from nanollm.workshop import new_wheels as w


def pilot(cfg, name):
    for seed in range(9908871, 9908919):
        q = w.proposal(cfg, name, seed)
        if isinstance(q, dict):
            count = len(w.cp.p.choices(q["body_carbons"]))
            if 96 <= count <= 2480:
                return dict(q, id=f"{name}.000", available=count)
    raise AssertionError("Pilot shape changed")


def test_reversing():
    cfg = w.config()
    item = pilot(cfg, "spiral")
    (job,) = w.proposals(cfg, [item], [], False)
    one = w.screen(deepcopy(job))
    (again,) = w.proposals(cfg, [item], [], True)
    assert one == w.screen(again)
    assert len(one["selected"]) == 20
    assert len(one["children"]) == len(set(one["children"])) == 20
    inverse = w.t.edit(one["row"], 0, item["body_carbons"])
    (rule,) = w.proposals(cfg, [item], [inverse], False)
    assert rule[1] < job[1] and one["selected"][0] not in rule[3]
    (blocked,) = w.proposals(cfg, [item], [item["body_carbons"]], False)
    assert not w.screen(blocked)["tried"]
    parent = deepcopy(job)
    parent[0]["pair_mDa"] += 1
    with pytest.raises(ValueError):
        w.screen(parent)


def test_different_shapes():
    cfg = w.config()
    for name in w.a.FAMILIES:
        item = pilot(cfg, name)
        assert w.a.stamp(item["body_carbons"]) == item["carbon_sha256"]
    with pytest.raises(ValueError):
        w.proposal(cfg, "unknown", 1)


def test_checked_geometry():
    if not w.PLAN.exists():
        pytest.skip("Before the new inventories")
    cfg = w.config()
    parents, rows = w.frozen(w.digest(w.PLAN))
    assert len(parents) == len(rows) == 96
    assert w.a.catalog(rows).stats(rows)[-1] == 1920
    plan = json.loads(w.PLAN.read_bytes())
    data = w.unpack(w.BODIES, plan)
    g = next(item for item in data["pools"] if item["row"])
    g["children"][-1] = g["children"][0]
    with pytest.raises(ValueError):
        w.a.inspect(cfg, data)
    with pytest.raises(ValueError):
        w.frozen("0" * 64)


@pytest.mark.parametrize("kind", ["sector", "whole"])
def test_refusal(monkeypatch, kind):
    def reject(*args):
        raise ValueError("Unrestrained mode")

    cfg = w.config()
    parent = pilot(cfg, "spiral")
    if kind == "sector":
        monkeypatch.setattr(w.f, "solve", reject)
    else:
        monkeypatch.setattr(w.cp.p, "estimate", reject)
    (job,) = w.proposals(cfg, [parent], [], False)
    failed = w.screen(job)
    assert failed["rejected"] == [kind, "Unrestrained mode"]
    assert not failed["children"] and not failed["selected"]
    assert not w.a.shortlist(failed["tried"], rejected=True)
    with pytest.raises(ValueError):
        w.a.shortlist(failed["tried"])

    def bad(*args):
        raise ValueError("Different problem")

    monkeypatch.setattr(w.cp.p, "estimate", bad)
    with pytest.raises(ValueError, match="Different problem"):
        w.valid_start(parent, None, None)


def test_writer_round_trip(tmp_path):
    path = tmp_path / "inventories.gz"
    payload = b"repeated"
    w.storage.write_once(path, payload, False)
    w.storage.write_once(path, payload, True)
    assert path.read_bytes() == payload
    with pytest.raises(ValueError):
        w.storage.write_once(path, b"changed", True)
