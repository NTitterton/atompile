"""Test sensitivity to concentrated gains without duplicating a shared band."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import repair_sites as a
from atompile.fetch import digest

s = a.s


def test_one_site_and_one_offset():
    n = s.N
    diff = np.full((3, n), s.SCALE, dtype=np.int64)
    diff[0, :15] = -100 * s.SCALE
    overlap = [2] * 15 + [0] * (n - 15)
    result = a.grouped(diff, overlap)
    site = result["sites"][0]
    assert site["mean"] == -98 / 3 and site["remaining"] == 1
    assert result["overlap"]["49"]["mean"] is None
    assert result["overlap"]["2"]["better"] == 15
    assert result["omit_offset"][0] == 1
    assert result["omit_offset"][1] == (-98 * 15 + 3 * 345) / (3 * 360)
    assert result["sites"][8]["register"] == 0
    assert result["sites"][8]["start"] == 120
    with pytest.raises(ValueError):
        a.grouped(diff, [3] * n)
    with pytest.raises(ValueError):
        a.grouped(diff[:2], overlap)


def test_seed_and_load_accounting():
    costs = np.zeros((s.N, 49, 8), dtype=np.int64)
    costs[:, 0, 7] = 5 * s.SCALE
    costs[:, 1, 6] = 2 * s.SCALE
    picks = dict(
        overlap=[0] * s.N,
        actions={k: [int(k != "additive")] * s.N for k in s.act.ENTRIES},
        testers={k: [6] * s.N for k in s.act.TESTERS},
    )
    ref = dict(better=s.N, equal=0, worse=0, mean=-3.0)
    report = a.study(costs, picks, ref)
    assert all(u["paired"]["mean"] == -3 for u in report["relative_to_additive"].values())
    for t in report["testers"].values():
        assert t["learned"] == t["positive"] == dict(exact=s.N, gap=0)
        assert t["negative"] == dict(exact=0, gap=2)
    with pytest.raises(ValueError, match="Primary"):
        a.study(costs, picks, dict(ref, mean=0))


def test_recorded_results():
    p = Path("reports/repair-sites.json")
    if not p.is_file():
        pytest.skip("Waiting for both commitments and checked grades")
    report = json.loads(p.read_bytes())
    path = Path("reports/one-tooth-results.json")
    assert report["scores"] == digest(path)
    assert report["analysis"] == digest(Path(a.__file__))
    assert report["effects"] == digest(Path(a.training.__file__))
    assert report["hardest"]["answers"] == 23520
    results = json.loads(path.read_bytes())["results"]
    study = report["relative_to_additive"]["guided/league"]
    assert study["paired"]["mean"] == pytest.approx(results["primary"]["mean"], abs=1e-9)
    for k, summary in report["testers"].items():
        assert summary["learned"] == {key: results["testers"][k][key] for key in ("exact", "gap")}
    for row in report["relative_to_additive"].values():
        assert sum(u["questions"] for u in row["overlap"].values()) == s.N
        assert len(row["sites"]) == 32 and len(row["omit_offset"]) == 4
        assert min(row["paired"]["site_mean"]) == min(entry["mean"] for entry in row["sites"])
        assert max(u["remaining"] for u in row["sites"]) == row["paired"]["omit_best_site"]
