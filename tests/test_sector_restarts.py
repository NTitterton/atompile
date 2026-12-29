"""A graph relaxation, one finished zero and eight independent load probes."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def alt(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import check_restarts

    return check_restarts


def test_pairs(alt):
    spec = json.loads(alt.lab.SPEC.read_bytes())
    assert alt.digest(alt.lab.SPEC) == alt.lab.PIN
    assert spec["edit"] == "A"
    for a in ([0, 4], [2, 6], [7, 3]):
        z = alt.lab.keys(a)
        assert len(z) == 10 and len({q[0] for q in z}) == 10
        assert z[:2] == [("graph", a[0], 0), ("zero", a[0], 0)]
        assert [d for _, _, d in z[2:]] == [500, -500, 1000, -1000] * 2
    for a in ([0, 1], [2, 2], [4, 0, 4], [4], [], [8, 4], [-1, 3], [4, False]):
        with pytest.raises(ValueError):
            alt.lab.keys(a)


@pytest.fixture
def toy(alt, monkeypatch):
    frame = SimpleNamespace(
        z=np.array([1, 6, 6]),
        hub=np.array([0, 1, 0]),
        order=np.arange(3),
        x=np.zeros((3, 3)),
        bonds=np.array([[0, 1], [1, 2]]),
        metric=lambda: "graph",
    )
    monkeypatch.setattr(alt.p.model.Fixture, "build", lambda rotor, j: frame)
    monkeypatch.setattr(alt.p.scale, "metric", lambda x: "projected")
    return frame


def trial(alt, toy, error=None):
    sequence = []

    def read(key, frame, metric, base, load):
        assert frame is toy
        assert metric == ("graph" if key == "graph" else "projected")
        assert base == (None if key == "graph" else "graph" if key == "zero" else "zero")
        sequence.append(key)
        if len(sequence) == 5 and error is not None:
            raise ValueError(error)
        return key, dict(
            nominal_pN_nm=load,
            shift=0 if key == "graph" else 0.8,
            energy_eV=-10 - len(sequence),
            max_departure_A=0.0 if key == "graph" else 0.1,
        )

    v = alt.lab.point_list(None, [3, 7], read)
    v.update(id="test", arm="A", carbon_sha256="123", pair_mDa=1234)
    q = dict(id="test", shapes={"A": "123"}, pair_mDa=1234, counts=[2, 1, 1], arcs=[3, 7])
    return v, q


def test_reference_switch(alt, toy):
    a, q = trial(alt, toy)
    assert a["failure"] is None
    assert len(alt.layout(a, "test.A", q, "A")) == 10
    assert a["finish"] == dict(drop_eV=1, maximum_A=0.1, shift=0.8)
    assert a["rows"]["zero"]["shift"] == 0
    assert alt.origin(a)["shift"] == 0.8
    a["rows"]["zero"]["shift"] = 0.8
    with pytest.raises(ValueError):
        alt.layout(a, "test.A", q, "A")
    a["finish"]["drop_eV"] = 2
    with pytest.raises(ValueError):
        alt.origin(a)


def test_failure_is_recorded(alt, toy):
    code = alt.direct.FAILURES[0]
    a, q = trial(alt, toy, code)
    assert a["failure"] == code
    assert len(alt.layout(a, "test.A", q, "A")) == 4
    with pytest.raises(ValueError):
        alt.layout(a, "test.parent", q, "parent")
    del a["rows"]["graph"]
    with pytest.raises(ValueError, match="restart path"):
        alt.layout(a, "test.A", q, "A")
    with pytest.raises(ValueError, match="build"):
        trial(alt, toy, "bad build")


def test_real_inventory(alt):
    cfg, plan, header = alt.lab.conditions()
    jobs = alt.lab.tasks(plan)
    assert header["original"]["springs"] == alt.lab.SPRINGS
    assert cfg["target"] == 2000
    assert len(jobs) == 12
    assert [x[-1] for x in jobs] == ["parent", "A"] * 6
    assert len({q["shapes"][arm] for _, _, q, arm in jobs}) == 12
