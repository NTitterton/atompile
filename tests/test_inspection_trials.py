"""Cross-check both traversals and forbid use of the old protection grades."""

import json

import pytest

from atompile.fetch import digest
from nanollm.workshop import inspection_trials as t

s = t.s


def test_distinct_experiments():
    assert s.PLAN != s.prior.PLAN
    assert set(s.OUT.values()).isdisjoint(s.prior.OUT.values())
    assert list(s.BLOCKS) == list(range(128))
    assert all(len(s.index(i)) == 16 for i in s.BLOCKS)
    for split, pin in (
        ("initial", "abc"),
        ("alternatives", None),
        ("alternatives", s.p.h.REPORT),
        ("unknown", None),
    ):
        with pytest.raises(ValueError):
            t.identity(split, s.p.h.PLAN, pin)


def test_require_both_directories(tmp_path):
    root = tmp_path / "aux"
    root.mkdir()
    split = "initial"
    for phase in t.PHASES:
        t.path(root, split, phase, 0).parent.mkdir(parents=True)
    with pytest.raises(ValueError):
        t.collect(root, split, {})
    link = tmp_path / "test"
    link.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError):
        t.path(link, split, "measure", 0)


def test_distinct_cases():
    if not s.PLAN.exists():
        pytest.skip("Waiting for the inspection draw")
    plan = json.loads(s.PLAN.read_bytes())
    assert plan["protocol"] == s.PIN and plan["size"] == 100352
    assert plan["seed"] == s.p.SEED and plan["preserve"] == digest(s.prior.PLAN)
    assert len(set(plan["drafts"])) == s.DRAWS
    assert s.jobs(plan, "initial", 0) == plan["drafts"][:16]
    assert s.jobs(plan, "alternatives", 127)[-48:] == s.game.edits(plan["drafts"][-1])[1:]
    assert plan["rotations"] != plan["excluded_orbits"]


@pytest.mark.parametrize("split", list(s.OUT))
def test_public_measurements(split):
    path = s.OUT[split]
    if not path.exists():
        pytest.skip("Waiting for the inspection measurements")
    record = json.loads(path.read_bytes())
    assert record["plan"] == digest(s.PLAN) and record["split"] == split
    assert record["protocol"] == s.PIN and record["measurements"] == record["repeats"]
    assert record["drawings"] == (2048 if split == "initial" else 98304)
    assert record["measurements"] == 128 * record["drawings"]
    assert 0 < record["reserve"] <= record["passed"] <= record["measurements"]
    assert digest(path.with_name(path.name + ".gz")) == record["archive"]
    if split == "initial":
        assert record["picks"] is None
    else:
        assert record["picks"] == digest(s.PICKS)
