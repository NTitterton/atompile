"""One fixed recovery must survive both steps without losing any other start."""

from __future__ import annotations

import json

import pytest

from scripts.workshop import common_gains as runner

s = runner.study
STEPS = s.STEPS


def test_high_bit_and_unavailable_indices():
    assert s.ids((1 << 127) | 1) == [0, 127]
    for v in (True, -1, 1 << 128, [], 1.5):
        with pytest.raises(ValueError):
            s.ids(v)
    with pytest.raises(ValueError):
        s.changes({"a": 1}, {"b": 2})
    with pytest.raises(ValueError):
        s.changes({"a": True}, {"a": 1})


def test_separate_gains_do_not_make_a_shared_gain():
    a, b = STEPS
    old = {a: 4, b: 4}
    target = dict(strict=True, gains=[3])
    separate = s.verdict(old, {a: 12, b: 6}, target)
    assert separate["direct"]["wins"] == 2
    assert not separate["direct"]["strict"] and not separate["confirmed"]
    different = s.verdict(old, {a: 7, b: 5}, target)
    assert different["direct"]["strict"] and not different["confirmed"]
    assert different["other_gains"] == [0] and not different["confirmed_gains"]
    with pytest.raises(ValueError):
        s.verdict({a: 0}, {a: 8}, target)


def test_a_single_loss_costs_the_repair():
    a, b = STEPS
    known = dict(strict=True, gains=[3])
    old = {a: 4, b: 5}
    failed = s.verdict(old, {a: 12, b: 12}, known)
    assert failed["confirmed_gains"] == [3] and not failed["confirmed"]
    assert failed["direct"]["by_step"][b]["lost"] == [0]
    assert failed["direct"]["wins"] == 1
    win = s.verdict(old, {a: 14, b: 15}, known)
    assert win["confirmed"] and win["other_gains"] == [1] and win["confirmed_gains"] == [3]
    other = s.verdict(old, {a: 14, b: 15}, dict(known, strict=False))
    assert not other["confirmed"] and other["direct"]["strict"]


def test_rebuild_exact_candidates():
    settings = s.settings()
    data = runner.plan()
    assert runner.PLAN.read_bytes() == runner.encode(data)
    assert len(data["names"]) == len(set(data["names"])) == 16
    assert len(data["cases"]) == 8 and data["protocol"] == s.PIN
    assert [v["index"] for v in data["cases"]] == [244, 257, 415, 928, 1257, 1539, 1739, 1790]
    assert sum(v["forecast"]["wins"] == 9 for v in data["cases"]) == 4
    assert all(all(v["forecast"]["by_step"][k]["win"] for k in s.CORNERS) for v in data["cases"])
    strong = [v for v in data["cases"] if v["forecast"]["strict"]]
    assert [v["index"] for v in strong] == [244, 1739]
    assert all(v["forecast"]["gains"] == [3] for v in strong)
    assert all(v["players"] == ["prior", "league"] for v in strong)
    for case in strong:
        a, b = case["original"], case["edited"]
        assert a[9] == "1" and b == a[:9] + "0" + a[10:]
    assert settings["brake_rating_pN_nm"] == runner.solver.f.settings()["loads_pN_nm"][2]
    assert runner.solver.scoring.STARTS[-1] == "cold_reverse"
    assert s.contact.motion.pilot.start(3) == (0, "speed", "cold_reverse")
    assert runner.solver.scoring.PANELS == ("5fs", "1.25fs")


def test_repeat_every_launch():
    names = json.loads(runner.PLAN.read_bytes())["names"]
    jobs = runner.tasks(names, False)
    assert len(jobs) == len(set(jobs)) == 512
    assert jobs[::-1] == runner.tasks(names, True)
    assert jobs[0] == ("5fs", 0, names[0]) and jobs[-1] == ("1.25fs", 15, names[-1])
    for wrong in (names[1:], names[::-1], names[:-1] + names[:1]):
        with pytest.raises(ValueError):
            runner.tasks(wrong, True)
    with pytest.raises(ValueError):
        runner.identity(json.loads(runner.PLAN.read_bytes()), "0" * 64, False)


def test_all_submissions_need_a_complete_report():
    p = json.loads(runner.PLAN.read_bytes())
    with pytest.raises(ValueError):
        s.evaluate(p, {})
    rows = {w: {step: {} for step in STEPS} for w in p["names"]}
    with pytest.raises(ValueError):
        s.evaluate(p, rows)


def test_completed_record():
    if not runner.OUT.exists():
        pytest.skip("Await the two direct-contact traversals")
    out = json.loads(runner.OUT.read_bytes())
    assert out["archive"] == runner.digest(runner.RAW)
    assert out["selection"] == runner.digest(runner.PLAN)
    assert out["recorded"] == out["repeated"] == 4096
    data = runner.solver.common.read(runner.RAW, runner.solver.common.LIMIT)
    assert len(data) == 512
    panel = s.contact.motion.matrix(out["drawings"], runner.solver.f.settings(), data)
    votes = s.evaluate(json.loads(runner.PLAN.read_bytes()), panel)
    assert runner.encode(votes) == runner.encode({key: out[key] for key in votes})
    main = [c for c in out["cases"] if c["primary"]]
    assert [c["index"] for c in main] == [244, 1739]
    for case in main:
        measured = [case["direct"]["by_step"][name] for name in STEPS]
        assert case["confirmed"] == all(3 in q["gained"] and not q["lost"] for q in measured)
    assert out["success"] == all(row["confirmed"] for row in main)
