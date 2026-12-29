"""Mechanics checks for the three locked body shapes."""

import math
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import body_drives, body_twist

    return body_drives, body_twist


def test_fixture(checks):
    drives, twist = checks
    previous = None
    for pair in drives.recover().values():
        f = pair.machine.follower
        z, x, bonds, hub, rim = twist.fixture(f)
        region = [(z[sel].tobytes(), x[sel].tobytes()) for sel in (hub, rim)]
        if previous is not None:
            assert region == previous
        previous = region
        assert np.all(hub[: hub.sum()]) and not np.any(hub & rim)
        assert np.array_equal(np.bincount(bonds.ravel()), np.where(z == 1, 1, 4))
        assert twist.contacts(z, x, bonds)["lost_bonds"] == 0
        tilted = twist.initial(x, hub, rim, 0.2)
        assert np.array_equal(x[~rim], tilted[~rim])
        assert np.max(np.abs(tilted - x)) > 0.1
        restored = twist.initial(tilted, hub, rim, -0.2)
        np.testing.assert_allclose(restored, x, atol=1e-12, rtol=0)
        with pytest.raises(ValueError, match="Unknown"):
            twist.initial(x, hub, rim, 30.0)


def test_reactive_distances(checks):
    _, s = checks
    x = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.61, 0.0, 0.0], [-1.1, 0.0, 0.0]])
    z = np.array([6, 6, 1, 1])
    links = np.array([[1, 0], [1, 2], [3, 0]])
    assert s.contacts(z, x, links) == dict(
        lost_bonds=0, extra_cc=0, extra_ch=0, extra_hh=0, inner=0, longest_bond_A=1.5
    )
    x[3] = x[2] + [0.25, 0.0, 0.0]
    q = s.contacts(z, x, links)
    assert q["lost_bonds"] == q["extra_ch"] == q["extra_hh"] == q["inner"] == 1


def test_twist_sign_and_units(checks):
    _, s = checks
    x = np.array([[1.0, 0, 0], [0.0, -2.0, 0]])
    f = np.array([[0.0, 2.0, 0], [3.0, 0.0, 0]])
    assert s.torque(x, f) == 8.0
    rows = []
    for angle in s.ANGLES:
        a = math.radians(angle)
        rows.append(
            dict(
                angle_deg=angle,
                energy_eV=0.5 * 400 * a * a + 7 * a + 1,
                holding_eV_per_rad=400 * a + 7,
                valid=True,
            )
        )
    for out in s.slopes(rows):
        assert out["valid"]
        assert out["torque_eV_per_rad2"] == pytest.approx(400.0)
        assert out["energy_eV_per_rad2"] == pytest.approx(400.0)
    rows[2]["valid"] = False
    assert [v["valid"] for v in s.slopes(rows)] == [False, True]
    with pytest.raises(ValueError, match="angles"):
        s.slopes(rows[::-1])


def test_paired_outputs(checks):
    d, _ = checks
    cases = list(d.trials())
    assert len(cases) == len({x[:3] for x in cases}) == 64

    def rows(bits):
        return [
            dict(admissible=ok, positive_work_ev=4.0, delta_energy_ev=-3.0, load_work_ev=5.0)
            if ok
            else dict(admissible=False)
            for ok in bits
        ]

    a, b = rows([1, 1, 0, 0]), rows([1, 0, 1, 0])
    result = d.compare(a, b)
    assert result["both"] == [0] and result["neither"] == [3]
    assert result["lost"] == [1] and result["gained"] == [2]
    assert result["left"] == result["right"] == dict(brake_eV=5.0, supplied_eV=7.0)
    with pytest.raises(ValueError):
        d.compare(a[:3], b)
    panel = [
        dict(body=k, result={**r, "steps": 100}) for k in d.CASES for r in rows([1] * 8 + [0] * 56)
    ]
    data = d.stats({step: panel for step in d.PANELS})
    assert data["steps"] == 38400
    assert all(
        x["speed"] == 4 and x["torque"] == 4 and x["all"] == 1 for x in data["counts"].values()
    )
    assert all(len(v["both"]) == 8 for v in data["paired"].values())


def test_nominal_measurements(checks):
    import json

    from atompile.fetch import digest

    d, _ = checks
    path = Path("reports/body-drives.json")
    assert digest(path) == "b9e09cdcd47b5ceb42ce84f4f6296b08015164b6d101bbf028f493f4ae93107b"
    report = d.report(json.loads(path.read_bytes()))
    assert report["steps"] == 130032000
    assert sum(len(q) for q in report["measurements"].values()) == 384
    for panel, rows in report["measurements"].items():
        for name in d.CASES:
            a = report["counts"][panel + "." + name]
            assert a["all"] == 0
            assert a["passed"] == a["speed"] + a["torque"]
        assert all(r["result"]["status"] == "completed" for r in rows)
    changed = report["paired"]["5-to-1.25fs.selected"]
    assert changed["lost"] == [5] and not changed["gained"]
    for step, expected in (("5fs", 0.9168222), ("1.25fs", 0.8886946)):
        q = report["measurements"][step][128 + 5]
        assert (q["body"], q["tooth"], q["drive"], q["start"]) == (
            "selected",
            0,
            "torque",
            "moving_reverse",
        )
        assert q["result"]["late_throughput"] == pytest.approx(expected)
    for case in ("reference", "ring"):
        p = report["paired"]["5-to-1.25fs." + case]
        assert not p["gained"] and not p["lost"]


def test_same_successful_starts_for_energy(checks):
    import json

    d, _ = checks
    rows = json.loads(Path("reports/body-drives.json").read_bytes())["measurements"]["1.25fs"]
    fractions = {"speed": [67.3877, 67.8514, 67.6958], "torque": [99.1080, 99.1369, 99.2050]}
    for drive, total in [("speed", 31), ("torque", 16)]:
        same = {}
        for row in rows:
            if row["drive"] == drive and row["result"]["admissible"]:
                same.setdefault((row["tooth"], row["start"]), {})[row["body"]] = row["result"]
        joint = [g for g in same.values() if set(g) == set(d.CASES)]
        assert len(joint) == total
        for name, rate in zip(d.CASES, fractions[drive], strict=True):
            brake = math.fsum(g[name]["load_work_ev"] for g in joint)
            supply = math.fsum(d.supply(g[name]) for g in joint)
            assert brake * 100 / supply == pytest.approx(rate, abs=0.00005)
    for name, counts in zip(d.CASES, [(32, 19), (31, 23), (31, 22)], strict=True):
        assert (
            tuple(
                sum(
                    r["result"]["admissible"] for r in rows if r["body"] == name and r["drive"] == d
                )
                for d in ("speed", "torque")
            )
            == counts
        )
