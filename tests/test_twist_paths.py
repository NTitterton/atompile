"""Preserve the fixture index order and the two original equilibria."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def branch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import twist_paths

    return twist_paths


def test_map_cap_and_original_sites(branch):
    z = np.array([1, 6, 1, 6])
    idx = np.array([3, 1, 2, 0])
    start = np.zeros((4, 3))
    last = start.copy()
    last[:, 0] = [0.11, 0.5, 0, 0.05]
    q = branch.difference(z, idx, 1, start, last)
    assert [p["site"] for p in q["largest"]] == [1, 3, 0, 2]
    assert q["largest"][1]["new_cap"] is True
    assert q["caps"]["max_A"] == 0.11
    assert q["carbon"]["over_0p05_A"] == q["hydrogen"]["over_0p1_A"] == 1
    with pytest.raises(ValueError, match="arrays"):
        branch.difference(z, idx * 0, 1, start, last)


def test_reconstruction_and_sequence(branch):
    _, _, values, _, _ = branch.prepare()
    by = {d["angle_deg"]: d for d in values["trials"]}
    rows = {}
    for label, seq in branch.SEQUENCES:
        rows[label] = []
        for angle, prev in seq:
            q = by[angle]
            r = q["refined"]
            rows[label].append(
                dict(
                    **r,
                    from_deg=prev,
                    checks=r["final_contacts"],
                    fresh_energy_eV=r["fresh_energy_change_eV"],
                    fresh_force_eV_A=r["fresh_force_change_eV_A"],
                    initial=q["initial"]["solver"],
                )
            )
    d = branch.analyze(rows, values)
    assert d["stiffness"]["zero"] == values["stiffness"]["final"]
    assert all(i["energy_eV"] == 0.0 for i in d["negative_minus_zero"])
    rows["negative"][0]["energy_eV"] += 0.01
    with pytest.raises(ValueError, match="original"):
        branch.analyze(rows, values)
    rows["negative"][1]["from_deg"] = 0.0
    with pytest.raises(ValueError, match="sequence"):
        branch.analyze(rows, values)


def test_path_measurements(branch):
    import json
    import math

    path = Path("reports/twist-paths.json")
    assert (
        branch.first.digest(path)
        == "aa0eaebf04b2c6ef94e7d19d6ad0cdc126427cb40c475f2c0d08aeaa4f202622"
    )
    saved = json.loads(path.read_bytes())
    trial = branch.run(None, saved)
    assert trial == saved
    for points in trial["stiffness"].values():
        assert all(p["relative_difference"] < 0.0006 and p["valid"] for p in points)
    _, q, old, _, _ = branch.prepare()
    cut = branch.trial.c.stock()[1].build(q["removed_carbon_ids"])
    j = 8529
    u, v = cut.part.bonds.T
    assert sorted([*u[v == j], *v[u == j]]) == [8027]
    assert cut.retained[j] == 10113
    for row, gap in zip(trial["separations"], trial["negative_minus_zero"], strict=True):
        assert row["angle_deg"] == gap["angle_deg"]
        assert 0.10 < gap["energy_eV"] < 0.13
        assert row["carbon"]["max_A"] < 0.042
        assert row["hydrogen"]["over_0p05_A"] == 5
        assert row["caps"]["max_A"] < 0.023
        sites = {r["site"]: r for r in row["largest"]}
        assert 0.52 < sites[j]["distance_A"] < 0.524 and not sites[j]["new_cap"]
        for col, near, far in [("zero_A", 8026, 8025), ("negative_A", 8025, 8026)]:

            def length(site, col=col, sites=sites):
                return math.dist(sites[j][col], sites[site][col])

            assert 1.06 < length(8027) < 1.08
            assert 1.7 < length(near) < 1.8 < 2.0 < length(far)
    assert old["stiffness"]["final"][1]["relative_difference"] > 0.69
    old_err = (
        old["stiffness"]["final"][1]["energy_eV_per_rad2"]
        - trial["stiffness"]["zero"][1]["energy_eV_per_rad2"]
    )
    gaps = {r["angle_deg"]: r["original_minus_zero_eV"] for r in trial["negative_minus_zero"]}
    assert old_err == pytest.approx((gaps[-0.2] + gaps[0.2] - 2 * gaps[0]) / math.radians(0.2) ** 2)
    saved["tracks"]["zero"][1]["mobile_norm_eV_A"] = 0.00003
    with pytest.raises(ValueError, match="Unresolved"):
        branch.run(None, saved)
