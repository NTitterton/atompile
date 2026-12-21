"""Test the paired statistic without access to the design game's evaluation launches."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("bevel_results")


def test_service_and_resampling(report):
    def entry(k, delivery, passed):
        return {
            "credit": delivery if passed else 0.0,
            "case": k,
            "delivery": delivery,
            "violations": [] if passed else ["guide"],
            "trial": {"dt": 0.005},
        }

    left = [(entry(i, 0.8, True), entry(i, 0.4, True)) for i in range(32)]
    right = [(entry(i, 0.8, True), entry(i, 0.9, False)) for i in range(32)]
    settings = report.study.settings()
    stats = report.difference(left, right, primary=settings)
    assert stats["change"] == pytest.approx(0.35)
    assert stats["pair_gains"] == stats["sign_gains"] == 32
    assert stats["common_installations"] == dict(count=0, selected=None, control=None, change=None)
    assert stats["common_launches"]["count"] == 32
    assert stats["common_launches"]["change"] == 0
    assert stats["bootstrap"]["bounds"] == pytest.approx([0.35, 0.35])
    right[0] = left[0]
    changed = report.difference(left, right, primary=settings)
    rng = np.random.Generator(np.random.PCG64(7236))
    per = np.array([0.0] + [0.35] * 31)
    expected = np.percentile(per[rng.integers(0, 32, (8192, 32))].mean(1), [5, 95])
    assert changed["bootstrap"]["bounds"] == pytest.approx(expected)
    assert changed["more"] == 31 and changed["ties"] == 1
    with pytest.raises(ValueError, match="Primary resampling"):
        report.difference(left[:-1], right[:-1], primary=settings)
    with pytest.raises(ValueError, match="Different service"):
        report.difference(left[::-1], right)


def test_archive_invariance_and_overlap(report):
    cfg = report.study.settings()
    rows, roles, _ = report.play.records("diagnostic", cfg)
    fine = report.by_installation(rows, roles, 2, 0.005)
    coarse = report.by_installation(rows, roles, 2, 0.010)
    assert set(fine) == set(coarse) == {-1, 1280}
    ref = fine[1280]
    a = report.describe(ref)
    assert a["both"] == 1 and a["passes"] == 2
    assert a["direction"]["forward"]["failures"]["guide"] == 1
    assert a["direction"]["reverse"]["failures"]["guide"] == 1
    assert a["paired_service"] == pytest.approx(0.4242, abs=0.0002)
    assert report.describe(fine[-1])["passing_peaks"]["worst_mesh_nn"] is None
    assert report.replicate(coarse[1280], ref)["changed_pass"] == 0
    assert report.tube_control(ref, ref) == 4
    clone = copy.deepcopy(ref)
    clone[0][0]["peak_nn"]["mesh"] += 0.001
    with pytest.raises(ValueError, match="altered"):
        report.tube_control(ref, clone)
    with pytest.raises(ValueError, match="Different replicate"):
        report.replicate(ref, ref)
    with pytest.raises(ValueError, match="Repeated"):
        report.by_installation(rows + rows, roles, 2, 0.005)
    with pytest.raises(ValueError, match="both directions"):
        report.by_installation(rows[:-1], roles, 2, rows[-1]["trial"]["dt"])
    bad = copy.deepcopy(rows)
    bad[0]["delivery"] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        report.by_installation(bad, roles, 2, bad[0]["trial"]["dt"])


def test_duplicate_roles_share_one_measurement(report):
    cfg = report.study.settings()
    rows, _, _ = report.play.records("diagnostic", cfg)
    roles = dict(selected=1280, zero_input=1280, mean=1280, reference=-1)
    data, _, lines = report.stage_result(cfg, "diagnostic", rows, roles)
    assert len(lines) == len(rows) == 16
    assert data["invariance"] == {"5": 4, "10": 4}
    assert len(data["panels"]["5"]["designs"]) == 2
    assert "bootstrap" not in data["panels"]["5"]["selected_minus"]["reference"]
    assert data["panels"]["5"]["selected_minus"]["mean"]["ties"] == 2
    assert sum(r["passed"] for r in lines) == 4
    assert sum(r["roles"] == "selected zero_input mean" for r in lines) == 8
    with pytest.raises(ValueError):
        report.result(cfg, ("refinement",))
