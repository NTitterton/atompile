"""Reverse launches, load changes, grid checks and readback of the control traces."""

import base64

import numpy as np
import pytest

from nanollm.workshop import brake_fields as f


@pytest.mark.parametrize("step", f.STEPS)
def test_settings_moves_brakes_and_launches_together(monkeypatch, step):
    class Table:
        shape = f.sim.shape(*((2, 2) if step == "20fs" else (1, 1)))

    calls = []
    nominal = np.array([2.0, 4.0, 925 / f.sim.t.TORQUE, 44.0, f.sim.t.TORQUE])

    def execute(table, params, interval, codes):
        assert isinstance(table, Table)
        assert params is not nominal
        assert params[[0, 1, 3, 4]].tolist() == nominal[[0, 1, 3, 4]].tolist()
        actual = params[2] * f.sim.t.TORQUE
        calls.append((interval, actual, codes[0]))
        raw = np.zeros((128, 16))
        raw[:, 2] = np.array(codes) * actual
        return raw

    def trace(table, params, reverse):
        inc = -1 if reverse else 1
        return execute(table, params, 1.25, range(128)[::inc])[::inc]

    monkeypatch.setattr(f.sim, "drive", execute)
    monkeypatch.setattr(f.search.paired, "trace", trace)
    first = f.evaluate(f.d.REFERENCE, Table(), nominal, step, False)
    repeat = f.evaluate(f.d.REFERENCE, Table(), nominal, step, True)
    assert first.tobytes() == repeat.tobytes()
    assert [v[0] for v in calls] == [float(step[:-2])] * 10
    assert [v[1] for v in calls] == pytest.approx([*f.loads.LOADS, *reversed(f.loads.LOADS)])
    assert [v[2] for v in calls] == [0] * 5 + [127] * 5
    assert first[:, 1, 2].tolist() == pytest.approx(f.loads.LOADS)
    assert nominal[2] == 925 / f.sim.t.TORQUE
    for wrong in ["99fs", 0, 1]:
        with pytest.raises(ValueError):
            f.evaluate(f.d.REFERENCE, Table(), nominal, wrong, False)
    with pytest.raises(ValueError):
        f.evaluate(f.d.REFERENCE, np.zeros(1), nominal, step, False)
    nominal[2] = 1
    with pytest.raises(ValueError):
        f.evaluate(f.d.REFERENCE, Table(), nominal, step, True)


def test_truncated_or_bad_trace():
    good = base64.b64encode(bytes(f.WIDTH)).decode()
    assert f.score.receiver(f.unpack(good)).robust == 0
    for bad in (good + "=", good[:-1], "", 1, "+" + good[1:-2] + "!!"):
        with pytest.raises(ValueError):
            f.unpack(bad)


def test_controller_if_published():
    if not f.d.CONTROL.exists():
        pytest.skip("Pending six-gear calibration")
    report = f.d.read(f.d.CONTROL, f.digest(f.d.CONTROL))
    data = f.d.read(f.d.archive(f.d.CONTROL), report["archive"], packed=True)
    assert report["code"] == f.source()
    assert report["protocol"] == f.d.PIN
    assert report["attempts"] == 11520 and report["traversals"] == 2
    assert len(report["wheels"]) == 6
    assert report["wheels"][f.d.REFERENCE]["actual"]["robust"] == 81
    for name, entry in report["wheels"].items():
        tables = {step: f.score.receiver(f.unpack(blob)) for step, blob in data[name].items()}
        assert {step: row.trace for step, row in tables.items()} == entry["traces"]
        for key, pair in [("20fs", ["20fs"] * 2), ("paired", f.loads.PANELS)]:
            recovered = f.score.dual(*(tables[k] for k in pair))
            assert recovered == entry["estimates"][key]["scores"]
            assert all(
                v["estimated"]["mean_torque_pN_nm"] > 0
                for v in entry["estimates"][key]["work"].values()
            )
