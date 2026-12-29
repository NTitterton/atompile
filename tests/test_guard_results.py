"""Reconstruct diagnostics while keeping the prespecified guard unchanged."""

import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("lighter", [False, True])
def test_reproduce(monkeypatch, lighter):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import angle_guard as g

    path = Path("reports") / ("lighter-guard.json" if lighter else "angle-guard.json")
    q = json.loads(path.read_bytes())
    assert g.result(None, lighter, q["original"], q) == q
    assert q["limit_mdeg"] == 1500
    assert len(q["cycles"]) == (3 if lighter else 2)
    for name, case in q["cycles"].items():
        assert case["original"] == ("passed" if name == g.CONTROL else "unresolved")
        rows = case["readings"]
        zero = rows[0]["angle_mdeg"]
        displacements = [
            (row["angle_mdeg"] - zero) * (1 if row["load_pN_nm"] > 0 else -1)
            for row in rows
            if row["load_pN_nm"]
        ]
        released = [abs(row["angle_mdeg"] - zero) for row in rows[1:] if not row["load_pN_nm"]]
        assert case["rescored"]["loaded_mdeg"] == displacements
        assert case["rescored"]["return_mdeg"] == released
        assert len(displacements) == len(released) == 4
        assert len(rows) == len(case["audit"]) == 9
        if name == g.CONTROL:
            assert all(case["matching_states"])
            assert case["shift_mdeg"] == [0] * 9
        else:
            assert max(abs(row["angle_mdeg"]) for row in rows) >= 500
            assert case["original_guard"] == "unresolved"
        for row, point in zip(rows, case["audit"], strict=True):
            assert row["angle_mdeg"] == pytest.approx(point["angle_mdeg"], abs=1e-7)
            assert row["holding_pN_nm"] == pytest.approx(point["holding_pN_nm"], abs=1e-6)
            assert point["absolute_error_pN_nm"] == pytest.approx(
                abs(point["extrapolated_pN_nm"] - point["holding_pN_nm"]), abs=1e-6
            )
            assert row["load_pN_nm"] == point["applied_pN_nm"]
