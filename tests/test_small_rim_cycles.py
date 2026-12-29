"""Check the smaller-rim fixture paths without any new molecular measurements."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def check():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path("scripts").resolve()))
        from workshop import check_small_rim

        return check_small_rim


def test_all_fixtures(check):
    e = check.experiment
    plan = check.d.read(check.d.PLAN)
    cfg, _ = check.c.inputs()
    records = e.entrants(plan, cfg)
    machines, _ = check.d.fleet()
    assert len(records) == 36
    for uid, v in records.items():
        rotor = machines[uid]["fixed"].machine.follower
        assert len(rotor.atoms) == v["atoms"]
        assert check.d.f.signature(rotor) == v["follower"]
        assert v["key"] in cfg["bodies"]
        z, x, b, hub, rim = check.c.initial.fixture(rotor)
        assert (z == 6).any() and len(x) == len(z)
        assert sum(hub) == 1866 and rim.any()
    plan["drawings"].pop("975.ring")
    with pytest.raises(ValueError, match="inventory"):
        e.entrants(plan, cfg)


@pytest.fixture(scope="module")
def earlier(check):
    cfg, _ = check.c.inputs()
    uid = "240317-refresh-296"
    prior = check.d.read(check.d.RELAXED)
    frames = check.d.read(Path("reports/lighter-response-audit.json"))
    points = [
        {**r, "diameter_A": check.d.settings()["diameter_A"]}
        for r in frames["points"]
        if r["body"] == uid
    ]
    # Use one previously audited reading sequence with a synthetic diameter
    # field to test the summary and rejection logic independently of geometry.
    trials = {"example": dict(failure=None, readings=prior["readings"][uid])}
    header = dict(
        plan="unit-test", drawings={"example": dict(atoms=prior["drawings"][uid]["atoms"])}
    )
    summary = check.experiment.report(cfg, header, trials)
    return summary, trials, dict(example=points)


def test_cycle_check(check, earlier, tmp_path):
    note, trials, frames = earlier
    report = check.report(note, trials, frames, "test")
    assert report["points"] == 9 and report["maximum_fd_error_pN_nm"] < 0.1
    assert note["judgments"]["example"]["status"] == "passed"
    a, b = tmp_path / "a.json", tmp_path / "b.json.gz"
    for verify in (False, True):
        check.experiment.store(a, b, note, trials, verify)
    assert check.experiment.read(b) == trials
    with pytest.raises(ValueError):
        check.experiment.store(a, b, note, trials, False)
    with pytest.raises(ValueError):
        check.experiment.store(a, b, note, {}, True)


@pytest.mark.parametrize(
    "key",
    ["diameter_A", "holding_pN_nm", "sites", "index", "force_error_eV_A", "potential_drop_eV"],
)
def test_changed(check, earlier, key):
    note, trials, frames = deepcopy(earlier)
    frames["example"][4][key] += 1
    with pytest.raises(ValueError):
        check.report(note, trials, frames, "test")


def test_interrupted(check, earlier):
    cfg, _ = check.c.inputs()
    note, trials, _ = deepcopy(earlier)
    trials["example"]["readings"] = trials["example"]["readings"][:4]
    trials["example"]["failure"] = check.experiment.solver.FAILURES[0]
    result = check.experiment.report(cfg, dict(drawings=note["drawings"]), trials)
    assert result["points"] == 4 and result["judgments"]["example"]["status"] == "unresolved"
    trials["example"]["failure"] = "not a solver condition"
    with pytest.raises(ValueError):
        check.experiment.report(cfg, dict(drawings=note["drawings"]), trials)
