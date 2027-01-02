"""Validate repeated control identities, archive handoff and CLI restrictions."""

from copy import deepcopy

import pytest

from nanollm.workshop import restore_symmetry as runner
from scripts.workshop import restore_symmetry as cli

r = runner.study


@pytest.mark.parametrize(
    "args",
    [
        ["check"],
        ["verify", "--result", "x"],
        ["measure"],
        ["plan", "--plan", "x"],
        ["record", "--plan", "a", "--limit", "1"],
        ["repeat", "--workers", "0"],
    ],
)
def test_illegal_phase(args):
    with pytest.raises(SystemExit):
        cli.main(args)


def test_visit_safety(monkeypatch, tmp_path):
    monkeypatch.setattr(r, "locked", lambda x: ({"queue": [r.REF]}, {}))
    with pytest.raises(ValueError, match="Separate"):
        runner.measure("measure", "a", tmp_path, tmp_path / "fields", 2, 1, 0)
    with pytest.raises(ValueError, match="Separate"):
        runner.measure("measure", "a", tmp_path / "out", tmp_path, 2, 1, 0)


def test_require_exact_observations():
    keys = ["0", "A", "B"]
    prior = {"A": [8], "0": [0]}
    plan = dict(queue=["0", "A", "B"], controls=["0", "A"], words=keys, inputs=r.d.stamp(prior))
    new = {**prior, "B": [9]}
    assert r.merge(plan, prior, new) == new
    for x in [prior, {**new, "A": [7]}, {**new, "D": [8]}, {**new, "0": [False]}]:
        with pytest.raises(ValueError):
            r.merge(plan, prior, x)
    with pytest.raises(ValueError):
        r.merge(plan, dict(prior, A=[7]), new)


def test_archive_recovery(monkeypatch, tmp_path):
    plan, prior = r.history()
    pin = r.d.stamp(plan)
    fresh = {w: deepcopy(prior.get(w, prior[r.REF])) for w in plan["queue"]}
    monkeypatch.setattr(r, "locked", lambda p: (plan, prior))
    monkeypatch.setattr(r, "RESULT", tmp_path / "receipt.json")
    monkeypatch.setattr(r, "RAW", tmp_path / "receipt.json.gz")
    monkeypatch.setattr(runner.run.fine, "collect", lambda *args: fresh)
    a = runner.archive("record", pin, tmp_path, 1)
    assert runner.archive("verify", pin, tmp_path, 1) == a
    key = r.digest(r.RESULT)
    assert runner.archive("check", pin, None, 1, key) == a
    with pytest.raises(ValueError):
        runner.archive("record", pin, tmp_path, 1)
    changed = deepcopy(a)
    changed["results"]["groups"]["league"]["sites"][0]["sums"]["credit"] += 1
    r.RESULT.write_bytes(r.d.encode(changed))
    with pytest.raises(ValueError, match="Different attribution"):
        runner.archive("check", pin, None, 1, r.digest(r.RESULT))
    with pytest.raises(ValueError):
        r.replay(key)
