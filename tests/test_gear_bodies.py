"""The Gear Bodies reader starts from the two intact graphs, without the CAD files."""

import math

import numpy as np
import pytest

from atompile import gear_bodies as g
from nanollm.workshop import body_archive as a


@pytest.fixture(scope="module")
def drawings():
    return g.Drawings.read(a.rotors().to_pylist())


def test_missing_or_different(drawings):
    records = list(drawings.original.values())
    with pytest.raises(ValueError, match="Missing"):
        g.Drawings.read(records[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        g.Drawings.read(records + records[:1])
    for change in ({"caps": []}, {"retained": []}, {"parent": "intact"}, {"mass_mDa": 1000}):
        damaged = [{**r, **change} if r["id"] == "ring" else r for r in records]
        with pytest.raises(ValueError):
            g.Drawings.read(damaged)


def test_same_design_in_every_frame(drawings):
    lineup = a.runs.fleet()
    for name in g.BODIES:
        f = lineup[name].machine.follower
        rebuilt = drawings.variants[name].part
        np.testing.assert_allclose(f.atoms.xyz, rebuilt.atoms.xyz, atol=1e-10, rtol=0)
        assert np.array_equal(f.bonds, rebuilt.bonds)
        item = drawings.original[name]
        assert item["moment_Da_A2"] == pytest.approx(f.inertia)
    assert len(drawings.variants["S8"].part.atoms) == 4518
    assert len(drawings.variants["reference"].part.atoms) == 11274


def test_launch_across_driver_teeth(drawings):
    plan = a.read(a.runs.DRAWINGS)
    panel = "1.25fs"
    rows = a.read(a.runs.REUSED)["measurements"][panel]
    records = [
        dict(key=[panel, r["body"], 2, r["tooth"], r["drive"], r["start"]], result=r["result"])
        for r in rows
    ]
    q = a.load_table(plan, records).to_pylist()
    for r in q[::5]:
        out = drawings.launch(r)
        driver = a.runs.fleet()[r["body"]].machine.driver
        sub = out["component"] == "S8"
        assert int(sub.sum()) == len(driver.atoms)
        v = out["velocities_angstrom_ps"]
        if r["cold"]:
            assert not np.any(v)
        else:
            xyz = out["positions_angstrom"]
            direction = math.copysign(1, r["load_pn_nm"])
            velocity = direction * driver.period / r["pitch_ps"]
            np.testing.assert_allclose(v[sub, 1], xyz[sub, 0] * velocity)
            np.testing.assert_allclose(
                v[~sub, 1], (xyz[~sub, 0] - 81.5) * velocity * (-0.5), atol=1e-12
            )
    for change in (
        dict(status="unseated"),
        dict(driver_start=False),
        dict(clock=99),
        dict(load_pn_nm=-925),
    ):
        with pytest.raises(ValueError):
            drawings.launch({**q[0], **change})
