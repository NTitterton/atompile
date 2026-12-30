"""Worst-setting selection and subset effects from synthetic rotations."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from nanollm.workshop import fixed_rim_scores as s

m = s.measure


@pytest.fixture(scope="module")
def info():
    return json.loads(m.PLAN.read_bytes())


def test_direct_and_charge():
    ticks = np.full((2, 512, 36), 468, dtype="<i4")
    ticks[0, 4, 3] = s.c.MIN
    ticks[0, 15, 3] = s.c.CLIP + 1
    job = {"words": ["a", "b"]}
    score = s.panels(job, ticks)
    assert score == s.panels(job, ticks[:, ::-1])
    assert score["a"]["missed"][3] == score["a"]["clipped"][3] == 1
    assert score["a"]["cost"][3] == 510 * 468**2 + s.c.MISS**2 + s.c.CLIP**2
    with pytest.raises(ValueError, match="angles"):
        s.panels(job, ticks[:, ::2])


def test_paired_effects(info):
    rows = []
    ranks = {k: i for i, k in enumerate(info["subsets"])}
    for job in info["jobs"]:
        items = {}
        for name in job["words"]:
            i = ranks.get(name, 0)
            value = 100 - i.bit_count() * 2
            if job["site"] == 63:
                value += 50
            items[name] = dict(cost=[s.SCALE * value] * 36, missed=[0] * 36, clipped=[0] * 36)
        rows.append(items)
    doc = s.grade(info, rows)
    assert doc["fixed"]["16"]["worst"] == 140
    assert doc["fixed"]["1"]["worst"] == 150
    assert doc["primary"]["worst"] == -10 and doc["primary"]["lower"] == 8
    assert doc["fixed"]["16"]["witness"]["site"] == 63
    assert doc["exploratory_best"] == 31
    for ed in doc["edits"]:
        assert ed["improved"] == 16
        assert ed["restore"]["worst"] == 2
        assert ed["alone"]["worst"] == -2
    bad = rows[5][info["subsets"][8]]
    bad["missed"][7] = 1
    with pytest.raises(ValueError, match="charge"):
        s.grade(info, rows)
    with pytest.raises(ValueError, match="placement"):
        s.grade(info, rows[:-1])


def test_checks(info):
    grid = []
    for job in info["jobs"]:
        n = len(job["words"])
        trials = (n + len(job["main"]) * 7) * 36
        grid.append(
            dict(
                site=job["site"],
                check=dict(total=trials, stops=0, different=0, maximum_ticks=0, curves=512),
            )
        )
    assert s.proof(grid, info)["total"] == sum(row["check"]["total"] for row in grid)
    bad = copy.deepcopy(grid)
    bad[-1]["check"]["total"] -= 1
    with pytest.raises(ValueError, match="direct"):
        s.proof(bad, info)


def test_repeat_inventory(tmp_path, monkeypatch, info):
    all_sites = list(range(64))
    monkeypatch.setattr(m, "inventory", lambda r, v: all_sites)

    def save(i, j):
        p = tmp_path / f"repeat-{i}-{j}.json"
        p.write_bytes(s.a.WRITE(all_sites[i:j]))

    save(0, 32)
    with pytest.raises(ValueError, match="Missing"):
        s.recover(tmp_path, info)
    save(32, 64)
    assert s.recover(tmp_path, info) == all_sites
    save(1, 16)
    with pytest.raises(ValueError, match="overlap"):
        s.recover(tmp_path, info)


def test_published(info):
    if not s.REPORT.exists():
        pytest.skip("Waiting for the full signed grid and reverse verification")
    doc = s.check(m.WINNER, s.digest(m.PLAN))
    assert doc["reactions"] == 2192 * 512 * 36
    assert doc["settings"] == 2304 and len(doc["edits"]) == 5
    assert (
        doc["primary"]["worst_ticks"]
        == doc["fixed"]["16"]["worst_ticks"] - doc["fixed"]["1"]["worst_ticks"]
    )
