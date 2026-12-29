"""Use the original build for a sixteen-site derivative check and verify saved reports."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import force_choices as w


@pytest.fixture(scope="module")
def script():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path("scripts").resolve()))
        from workshop import force_choices

        return force_choices


@pytest.mark.skipif(not w.PLAN.exists(), reason="Waiting for the matched plans")
def test_seven_controls(script):
    cfg, plan, known = script.prepare(w.digest(w.PLAN))
    assert all(len(v[1]["readings"]) == 9 for v in known.values())
    assert len(script.CASES) == 35
    assert set(plan["drawings"]) == set(w.ORDER)
    assert [
        k for k, v in plan["drawings"].items() if v["previous"]["grade"]["status"] == "passed"
    ] == ["ring", "lighter", "reinforced", "small"]
    with pytest.raises(ValueError, match="choices"):
        script.prepare("bad")


def test_force_balance_and_gradient(script):
    root = Path(os.getenv("NANOLLM_COMPARE", "lammps-stable_22Jul2025_update3/potentials"))
    library = Path(os.getenv("NANOLLM_LMP", ".local/build/force/lmp")).with_name("liblammps.so")
    if not library.is_file() or not all((root / k).is_file() for k in w.settings()["parameters"]):
        pytest.skip("Needs the three original parameter files and the pinned serial library")
    if w.digest(library) != script.reference.LIBRARY:
        pytest.skip("Needs the pinned serial library")
    xyz = []
    for sign in (-1, 1):
        xyz.append([sign * 0.76, 0.0, 0.0])
        for t in [0.0, 2 * np.pi / 3, 4 * np.pi / 3]:
            theta = t + sign * 0.33
            xyz.append([sign * 1.12, 1.04 * np.cos(theta), 1.04 * np.sin(theta)])
    # A single ethane has no pair more than three bonds apart. The second
    # molecule exercises the nonbonded term as well as the local torsions.
    x = np.vstack([xyz, np.asarray(xyz) + [0.13, 0.29, 5.20]])
    z = np.tile([6, 1, 1, 1], 4)
    h = 1.0e-5
    shift = np.zeros_like(x)
    shift[1, 2] = h
    energies = []
    for k in w.SCHEDULE:
        with w.engine(library, root, k, z, x, 8) as service:
            e, f = service.compute(x)
            plus, _ = service.compute(x + shift)
            minus, _ = service.compute(x - shift)
        assert np.linalg.norm(f.sum(axis=0)) < 1e-8
        assert -f[1, 2] == pytest.approx((plus - minus) / (2 * h), abs=1e-6)
        energies.append(e)
    assert len(set(energies)) == len(w.SCHEDULE)


@pytest.mark.skipif(not w.RESULT.exists(), reason="Waiting for the full cycles")
def test_stored_grades(script):
    pin = w.digest(w.PLAN)
    cfg, plan, known = script.prepare(pin)
    trials = script.reference.read(w.RAW)
    history = w.d.read(w.AUDIT)
    args = SimpleNamespace(plan=pin)
    report = script.grade(args, cfg, plan, known, trials, history)
    assert report == w.d.read(w.RESULT)
    assert report["states"] <= 315
    trials["original"]["ring"]["readings"][4]["angle_mdeg"] += 1.0
    with pytest.raises(ValueError, match="Control"):
        script.grade(args, cfg, plan, known, trials, history)
