"""Read paths without a model, including stopped runs and changed patch membership."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import repair_cycles as a


def test_inventory():
    assert len(a.PLANS) == len(set(a.PLANS.values())) == 7
    assert a.COUNTS["cycles"] == dict(ascending=96, descending=96)
    assert sum(a.LIMITS.values()) == 392
    assert a.ROLES == ("edit-16", "edit-19", "edit-20", "edit-87")
    with pytest.raises(ValueError):
        list(a.cycles(None, "reset"))
    with pytest.raises(ValueError):
        list(a.trials(None, "reset"))


def test_stopped_measurements():
    first = dict(
        level="high",
        axis="04-",
        cumulative=dict(max_A=0.012, change_eV=0, within=False),
        local=True,
        passed=False,
    )
    second = dict(level="high", axis="04+", cumulative=None, local=False, passed=False)
    markers = dict(start=dict(shape="A"))
    markers["on-1"] = dict(shape="other")
    markers["off-1"] = dict(shape="B", distance=dict(A=1.01, B=0.08))
    path = dict(summary=dict(points=[first, second]), patch=dict(points=markers))
    report = dict(results={k: dict(gear=k, paths=dict(descending=path)) for k in a.ROLES})
    x, y, *_ = a.cycles_table(report, "descending")
    assert (x["before"], x["loaded"], x["after"]) == ("A", "other", "B")
    assert not x["passed"] and x["local"] and not x["within"] and not x["patch_pass"]
    assert x["distance_from_A"] == 1.01 and x["torque_pN_nm"] == -1265
    assert (y["before"], y["loaded"], y["after"]) == ("B", "missing", "missing")
    assert y["distance_from_A"] is None and y["drift_A"] is None and not y["patch_pass"]


def test_full_state_binding(monkeypatch):
    role = a.ROLES[0]
    data = np.arange(180).reshape(30, 6)
    ids = list(range(1, 30))
    patch = dict(state="original", xyz=data[ids, :3].tolist())
    states = [
        SimpleNamespace(record=dict(state_sha256="original"), name=name, step=step, data=data)
        for name, step in [("start", "zero"), ("cycle-01", "load"), ("cycle-01", "release")]
    ]
    monkeypatch.setattr(a.original, "path_points", lambda *_: states)
    d = dict(rules=dict(gears={role: "gear"}), mapping=dict(links=dict(gear=dict(core=ids))))
    markers = dict.fromkeys(["start", "on-1", "off-1"], patch)

    def read(p):
        item = dict(study="descending", gear="gear", level=role, patch_json=json.dumps(p))
        return list(a.points(None, item, stock={"gear": {}}, docs=d))

    assert read(markers) == states
    for change in (dict(state="copy"), dict(xyz=patch["xyz"][::-1])):
        with pytest.raises(ValueError, match="Patch"):
            read({**markers, "off-1": {**patch, **change}})
    with pytest.raises(ValueError, match="Unused"):
        read({**markers, "off-2": patch})
