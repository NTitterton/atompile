"""Grading and evidence for the first eleven load cycles."""

import json
from pathlib import Path

import pytest


def test_scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import check_compliance as audit
    from workshop import compliance as c

    data = json.loads(audit.MEASUREMENT.read_bytes())
    cfg, plan = c.inputs()
    assert c.report(cfg, plan, data["library"], data["readings"]) == data
    assert data["limits"]["90"]["counts"] == dict(passed=5, failed=4, unresolved=1)
    assert data["limits"]["100"]["counts"] == dict(passed=5, failed=5, unresolved=1)
    assert data["limits"]["90"]["ranking"] == data["limits"]["100"]["ranking"]
    assert data["limits"]["90"]["lightest"] == dict(body="spring-varied", mass_mDa=122318586)
    failed = data["judgments"]["spring-ring"]
    assert [i for i, reason in failed["invalid"] if reason == "angle bound"] == [3, 7]
    assert failed["status"] == "unresolved"
    assert max(data["judgments"]["reference"]["loaded_mdeg"]) < 20
    assert all(
        data["judgments"][f"updated-{i}"]["status"] == "passed" for i in (240317, 240318, 240319)
    )
    assert all(
        min(data["judgments"][f"fixed-{i}"]["loaded_mdeg"]) > 40 for i in (240317, 240318, 240319)
    )
    doc = json.loads(Path("reports/compliance-audit.json").read_bytes())
    assert doc["script"] == c.digest(Path(audit.__file__))
    assert doc["observations"] == c.digest(audit.MEASUREMENT)
    assert doc["state_reader"] == c.digest(Path(audit.state.__file__))
    assert doc["library"] == data["library"]
    frames = iter(doc["points"])
    assert len(doc["points"]) == 99
    assert doc["atom_records"] == sum(
        9 * plan["drawings"][k]["follower_atoms"] for k in cfg["bodies"]
    )
    for body in cfg["bodies"]:
        before = None
        for row in data["readings"][body]:
            frame = next(frames)
            assert (frame["body"], frame["index"]) == (body, row["index"])
            assert frame["sites"] == plan["drawings"][body]["follower_atoms"]
            assert frame["angle_mdeg"] == pytest.approx(row["angle_mdeg"], abs=1e-9)
            assert frame["holding_pN_nm"] == pytest.approx(row["holding_pN_nm"], abs=1e-7)
            assert frame["absolute_error_pN_nm"] == abs(
                frame["extrapolated_pN_nm"] - row["holding_pN_nm"]
            )
            if before:
                assert frame["potential_drop_eV"] == pytest.approx(
                    audit.budget(before, row), abs=1e-8
                )
                assert frame["potential_drop_eV"] > 0
            else:
                assert frame["potential_drop_eV"] is None
            before = row
    # At 10 and 5 microradians one energy difference failed the extra
    # derivative check. Resolve its step dependence in test_torque_probes.
    assert doc["max_fd_error_pN_nm"] == max(r["absolute_error_pN_nm"] for r in doc["points"])
    assert [(r["body"], r["index"]) for r in doc["points"] if r["absolute_error_pN_nm"] > 0.1] == [
        ("reference", 4)
    ]
    for key, field, threshold in (
        ("max_force_error_eV_A", "force_error_eV_A", 2e-6),
        ("max_energy_error_eV", "energy_error_eV", 2e-6),
    ):
        assert doc[key] == max(item[field] for item in doc["points"])
        assert doc[key] <= threshold
