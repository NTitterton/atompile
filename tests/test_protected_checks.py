"""No loss at either timestep, and a common gain at both on the same gear."""

import json
from types import SimpleNamespace

import pytest

from nanollm.workshop import protected_checks as r

a = r.assess
p = a.x


def test_same_gain_both_steps():
    assert a.common((1, 3), (1, 3)) == dict(wins=1, recovered=1, broken=0, protected=1)
    assert a.common((1, 3), (1, 5))["wins"] == 0
    assert a.common((0, 1), (1, 1))["wins"] == 0
    assert a.common((1, 3), (1, 2)) == dict(wins=0, recovered=1, broken=1, protected=0)
    with pytest.raises(ValueError):
        a.common((0, -1), (0, 1))


def test_intersection_can_hide_a_loss():
    draft1 = {"draft": "a", **{k: "b" for k in p.RECHECK}}
    draft2 = {"draft": "c", **{k: "d" for k in p.RECHECK}}
    x = dict(a=1, b=2, c=4, d=6)
    y = dict(a=0, b=2, c=4, d=6)
    cases = ([draft1, draft2], x)
    steps = dict(zip(a.PHASES, (x, y), strict=True))
    report = a.compare(cases, steps, small=True)
    assert report["results"]["both"]["methods"]["league"]["wins"] == 2
    assert report["common"]["methods"]["league"]["wins"] == 1
    assert report["disagreements"] == 1
    assert report["common"]["contrasts"]["league-minus-prior"]["interval"] is None
    with pytest.raises(ValueError):
        a.compare(cases, steps)
    with pytest.raises(ValueError):
        a.compare(cases, {"5fs": x}, small=True)


def test_preserve_proposals(monkeypatch):
    monkeypatch.setattr(p, "N", 2)
    panel = {"drafts": r.FIRST}
    choices = {k: [i % 48 for i in (3, 4)] for k in p.METHODS}
    ballot = {"actions": {m: choices for m in p.MODES}}
    initial = [[SimpleNamespace(passed=7)]] * 2
    attempts = [[SimpleNamespace(passed=i) for i in range(48)]] * 2
    data, masks = a.roster(panel, ballot, initial, attempts, True)
    assert len(masks) == 4 and len(data) == 2
    assert masks[data[0]["league"]] == 3 and masks[data[1]["net"]] == 4
    assert [row["draft"] for row in data] == r.FIRST
    assert a.roster(panel, ballot, initial, attempts, False) == (data, masks)
    choices["league"][0] = False
    with pytest.raises(ValueError):
        a.roster(panel, ballot, initial, attempts, True)


def test_batch_sizes():
    for n in (4096, 4101, 10240):
        names = [p.s.name(i) for i in range(n)]
        panels = r.summary(names)
        assert [w for words in panels.values() for w in words] == names
        assert len(panels) == (n + r.fine.WIDTH - 1) // r.fine.WIDTH
        assert r.compact({"names": names}) == {"names": p.g.stamp(names)}
    for rejected in ([], names[:1975], names[::-1], names + names[:1]):
        with pytest.raises(ValueError):
            r.summary(rejected)
    for n in range(4, 11):
        tasks = r.tasks(names[:n], False)
        assert len(set(tasks)) == n * 32
        assert tasks == r.tasks(names[:n], True)[::-1]


def test_registration():
    assert p.settings()["direct"] == [0, 1]
    assert p.model.FOLDS == 8
    assert a.PAIRS[0] == ("league", "prior")
    if p.PLAN.is_file():
        assert json.loads(p.PLAN.read_bytes())["drafts"][:2] == r.FIRST


def test_submitted_names():
    if not p.REPORT.exists():
        pytest.skip("Requires primary results")
    pin = r.t.pin(p.REPORT)
    complete, stamp, _ = r.steps(pin)
    small, header = r.forces(pin, False)
    assert len(complete[0]) == 2048 and len(small[0]) == 2
    assert 4 <= len(header["names"]) <= 10
    assert set(header["names"]) <= set(stamp["names"])
    assert stamp["names"] == sorted(complete[1])
    assert small[0] == complete[0][:2]


def test_saved_estimates():
    if not r.STEPS.exists():
        pytest.skip("Run both field traversals")
    result, rows = r.archive_fields("check", None, r.t.pin(p.REPORT), None)
    assert result["recorded"] == result["repeated"] == 256 * len(rows)
    assert result["drafts"] == 2048
    original = json.loads(p.REPORT.read_bytes())["methods"]["observed"]
    for k in p.RECHECK:
        assert original[k] == result["results"]["screen"]["methods"][k]
        assert (
            result["common"]["methods"][k]["wins"]
            <= result["results"]["both"]["methods"][k]["wins"]
        )


def test_saved_direct():
    if not r.FORCES.exists():
        pytest.skip("Run both direct traversals")
    note = r.archive_forces("check", None, r.t.pin(p.REPORT), None, r.t.pin(r.STEPS))
    assert note["actual"]["drafts"] == 2
    assert note["predicted"]["drafts"] == 2
    assert note["recorded"] == note["repeated"] == 256 * len(note["names"])
