"""Verify angular coverage, original signatures and repeat rules."""

from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import angle_tables as a


def test_coverage():
    cfg = a.settings()
    angular = [{a.angle(k, j) for j in range(256)} for k in range(8)]
    assert set.union(*angular) == {j / 128 for j in range(2048)}
    assert len(angular[cfg["original"]]) == 256
    assert angular[4] == {(2 * j + 1) / 32 for j in range(256)}
    assert {a.angle(phase, 0) for phase in a.PHASES}.isdisjoint(angular[4])
    assert all(set(t).isdisjoint(cfg["validation"]) for k, t in cfg["design"].items() if k != "all")
    for i, j in [(8, 0), (-1, 0), (3, 256), (True, 5)]:
        with pytest.raises(ValueError):
            a.angle(i, j)


def test_plan():
    pin = a.digest(a.PLAN)
    plan = a.s.verify_file(a.PLAN, pin)
    assert a.bounds() == plan["bound"]
    binary = a.t.parts.LIBRARY
    if binary.exists() and a.digest(binary) == plan["sources"]["kernel"]:
        assert a.sealed(pin) == plan
    assert len(plan["jobs"]) == len(a.JOBS) == len(set(a.JOBS)) == 224
    assert set(plan["bound"]["widths"]) <= {"3", "4"}
    assert sum(plan["bound"]["widths"].values()) == 2048
    assert len(plan["loads"]) == 36 and len(plan["locations"]) == 32
    with pytest.raises(ValueError):
        a.sealed("0" * 64)
    with pytest.raises(ValueError, match="outside"):
        a.files(Path("."), (4, 1))


def test_reversal(monkeypatch, tmp_path):
    calls = []

    def simplified(loc, turn, lags):
        calls.append(turn)
        return (), np.array([[int(turn * 128)]])

    monkeypatch.setattr(a.f, "field", simplified)
    monkeypatch.setattr(
        a.f, "interpolate", lambda lag, y, t, p: np.full((1, len(t)), int(y[0, 0]), dtype="<i4")
    )
    args = (tmp_path, (7, 0), "test")
    monkeypatch.setattr(a.a.m.f, "budget", lambda *args: None)
    with pytest.raises(ValueError, match="real drawing table"):
        a.work((*args, True, 0))
    a.work((*args, False, 10))
    a.work((*args, True, 10))
    assert len(calls) == 512
    assert calls[:256] == calls[256:][::-1]
    path, mark = a.files(tmp_path, (7, 0))
    assert mark.is_file()
    table = a.s.load_raw("test", path)
    assert table.ticks[:, 0].tolist() == list(range(7, 2048, 8))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Different contact"):
        a.work((*args, True, 10))


@pytest.mark.skipif(not a.TABLES.exists(), reason="Waiting for both runs of the angle tables")
def test_complete():
    doc = a.a.m.s.read(a.TABLES)
    assert doc["plan"] == a.digest(a.PLAN)
    assert doc["original_readings"] == 17_967_168
    assert [(x["phase"], x["site"]) for x in doc["rows"]] == list(a.JOBS)
    assert doc["bytes"] == sum(q["bytes"] for q in doc["rows"])
    assert doc["readings"] == sum(q["readings"] for q in doc["rows"])
