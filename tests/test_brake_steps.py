"""No new solver outcomes enter the choice of the shorter steps."""

from __future__ import annotations

import json

import pytest

from atompile import brake_steps as g
from nanollm.workshop import brake_steps as b


@pytest.fixture(scope="module")
def cohort():
    return b.prepare(g.MANIFEST, False)


def test_registered(cohort):
    stamp, spec, drawings, (kept, disputed), keys, old = cohort
    assert len(kept["uniform"]) == 81 and len(kept["cold"]) == 78 and len(disputed) == 195
    assert len(old) == 1280 and len(set(keys)) == len(keys) == 1185
    assert stamp["order"] == g.d.stamp(keys)
    assert stamp["coverage"] == g.d.stamp(
        list(g.bt.coverage(g.bt.streams(old, b.data.plans()[0], drawings)))
    )
    assert len(drawings) == 8 and set(spec["panels"]) == set(g.loads.PANELS)
    assert {k[:3] for k in keys[:390]} == set(disputed)
    assert all(g1 != g2 for g1, g2 in disputed.values())
    assert not set(disputed) & {k[:3] for k in keys[390:]}
    assert len({k[:3] for k in keys[390:]}) == 795
    assert all(k[-1] == "1fs" for k in keys[390:])
    assert set(k[0] for k in keys[390:]) == {"uniform", "cold"}
    with pytest.raises(ValueError):
        b.prepare("0" * 64, False)


def test_prior_contacts(cohort):
    _, spec, drawings, _, _, old = cohort
    for row in (old[0], old[101], old[-1]):
        p, j, w, load = row["key"]
        for i, rec in enumerate(row["records"]):
            k = g.bt.ROLES[w], 8 * j + i, load, p
            result, score = b.launch(k, spec, drawings, rec["result"])
            assert score["passed"] == result["admissible"] and score["steps"] == result["steps"]
            for wrong in (dict(result, dt_ps=0.1), dict(result, clock=-1)):
                with pytest.raises(ValueError):
                    b.launch(k, spec, drawings, wrong)


def test_finite_grids(cohort):
    _, _, _, (kept, disputes), keys, _ = cohort
    all_yes = dict.fromkeys(keys, True)
    for k, (_, fine) in disputes.items():
        all_yes[(*k, "1fs")] = fine
        all_yes[(*k, "2.5fs")] = fine
    out = g.compare(kept, disputes, all_yes)
    assert out["success"] and out["aligned"] == 195 and out["remaining"] == g.OLD
    assert out["more_than_one"] == 0
    for key in disputes:
        all_yes[*key, "1fs"] = not all_yes[*key, "1fs"]
    for s in kept["uniform"][:3]:
        for j in (1, 4):
            all_yes["uniform", s, j, "1fs"] = False
    out = g.compare(kept, disputes, all_yes)
    assert not out["success"] and out["difference"] == 0 and out["aligned"] == 0
    assert out["more_than_one"] == 195 and len(out["losses"]["uniform"]) == 3
    first = keys[0]
    with pytest.raises(ValueError):
        g.compare(kept, disputes, all_yes | {first: 0})
    del all_yes[first]
    with pytest.raises(ValueError):
        g.compare(kept, disputes, all_yes)


def test_duplicate_and_short_schedule():
    with pytest.raises(ValueError):
        g.grid([])
    one = dict(
        role="uniform",
        start=0,
        drawing="0" * 16,
        at_5fs=31,
        at_1p25fs=12,
        together=12,
        all_five=False,
        split_count=3,
    )
    for bad in (
        one,
        dict(one, at_5fs=True),
        dict(one, start=False),
        dict(one, start=128),
        dict(one, drawing="1" * 16),
        dict(one, all_five=True),
        dict(one, together=31),
    ):
        with pytest.raises(ValueError):
            g.grid([one, bad])


def test_paths(tmp_path):
    key = ("uniform", 111, 2, "1fs")
    assert b.path(tmp_path, "measure", key).name.endswith(".json.gz")
    for alt in (
        ("bad", 1, 2, "1fs"),
        ("cold", True, 1, "1fs"),
        ("cold", 0, 9, "2.5fs"),
        ("cold", 0, 1, "5fs"),
    ):
        with pytest.raises(ValueError):
            b.path(tmp_path, "repeat", alt)
    with pytest.raises(ValueError):
        b.inventory(tmp_path, "repeat", [key])
    with pytest.raises(ValueError):
        b.run("measure", tmp_path, g.MANIFEST, False, 0)
    b.path(tmp_path, "measure", key).parent.mkdir()
    b.path(tmp_path, "measure", key).symlink_to(tmp_path / "target")
    with pytest.raises(ValueError):
        b.path(tmp_path, "measure", key)


@pytest.mark.skipif(not g.OUT.exists(), reason="Await finer time steps")
def test_real(cohort):
    info, spec, drawings, grids, keys, _ = cohort
    reference = json.loads(g.OUT.read_bytes())
    assert reference["archive"] == g.digest(g.RAW)
    rows = b.m.common.read(g.RAW, b.LIMIT)
    result = b.evaluate(info, spec, drawings, grids, keys, rows)
    assert result | {"archive": reference["archive"]} == reference
    assert result["recorded"] == result["repeated"] == len(rows) == 1185
    assert sum(result["patterns"].values()) == 195
    with pytest.raises(ValueError):
        b.evaluate(info, spec, drawings, grids, keys, rows[::-1])
