"""Recheck the frozen geometry and score from public files, without LAMMPS."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from nanollm.workshop import balanced_rim as b


@pytest.fixture(scope="module")
def script():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path("scripts").resolve()))
        from workshop import balanced_rim

        return balanced_rim


@pytest.mark.skipif(not b.PLAN.is_file(), reason="Awaiting the repeated selection")
def test_fixed_geometries(script):
    args = SimpleNamespace(plan=b.digest(b.PLAN))
    cfg, plan, fleet, header = script.inputs(args)
    assert set(fleet) == set(header["drawings"]) == set(plan["finalists"])
    assert len({b.d.f.signature(v) for v in fleet.values()}) == len(fleet)
    base = b.stock()
    for uid, desc in header["drawings"].items():
        part = fleet[uid]
        assert desc["follower"] == b.d.f.signature(part)
        assert desc["key"] in cfg["bodies"]
        assert b.d.outside(part, 32) == b.d.outside(base.shape.part, 32)
        z, x, links, hub, rim = script.rig.initial.fixture(part)
        assert sum(hub) == 1866 and rim.any() and len(x) == len(z) == desc["atoms"]
        assert (
            b.c.mass(base.driver.atoms) + b.c.mass(part.atoms) == plan["finalists"][uid]["mass_mDa"]
        )
    with pytest.raises(ValueError, match="Changed balance"):
        b.restore("x" * 64)


def test_no_force_or_energy_forgery(script):
    # The archived Small Rim control is exactly the same fixture and tooth cut.
    note = b.d.read(b.d.CYCLES)
    trials = script.cycle.read(b.d.TRACES)
    frames = b.d.read(b.d.AUDIT)["drawings"]
    args = SimpleNamespace(plan=note["plan"], loads=b.digest(b.d.CYCLES))
    check = script.compare(args, note, trials, frames)
    assert check["comparison"] == b.d.read(b.d.AUDIT)
    for field in ("holding_pN_nm", "energy_error_eV", "angle_mdeg", "diameter_A"):
        altered = deepcopy(frames)
        altered["975.240317-refresh-296"][1][field] += 0.1
        with pytest.raises(ValueError):
            script.compare(args, note, trials, altered)


@pytest.mark.skipif(not b.RESULT.is_file(), reason="Awaiting completed loads")
def test_complete(script):
    args = SimpleNamespace(
        phase="grade", plan=b.digest(b.PLAN), loads=b.digest(b.LOADS), audit=b.digest(b.AUDIT)
    )
    report = script.run(args)
    assert report == b.d.read(b.RESULT)
    assert len(report["drawings"]) == report["leaders"]["all"]["any"]["total"]
    args.audit = "x" * 64
    with pytest.raises(ValueError, match="Changed balance"):
        script.run(args)
