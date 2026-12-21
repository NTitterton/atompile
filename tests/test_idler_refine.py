"""Keep all starts paired across resolutions and recover the published one-turn panel."""

import importlib
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def tools():
    with pytest.MonkeyPatch.context() as m:
        m.syspath_prepend(str(Path("scripts").resolve()))
        score = importlib.import_module("idler_stability")
        yield score, score.ref.inputs(Path("reports"))


def test_refines_both_layouts_and_keeps_all_duration_starts(tools):
    score, bundle = tools
    ref = score.ref
    for stage, total in (("fine", 64), ("duration", 32)):
        tasks = ref.tasks(bundle, stage)
        assert len(tasks) == total
        assert len({r["trial"]["case"] for _, r in tasks}) == 32
        for t, old in tasks:
            assert t.dt == (0.00125 if stage == "fine" else 0.0025)
            assert t.pitches == (32 if stage == "fine" else 96)
            if stage == "duration":
                assert t.setting == 6 and t.gain == 1.2
            original = replace(t, stage="test", dt=0.0025, pitches=32)
            ref.original.matches(old, original)
        plan = ref.header(bundle, stage, tasks)
        assert plan["previous"] == bundle[-1]["sha256"]


def test_sensitivity_on_published_steps(tools):
    score, bundle = tools
    records = bundle[-1]["rows"]
    before, after = [
        score.group([r for r in records if r["trial"]["dt"] == dt], 6) for dt in (0.005, 0.0025)
    ]
    obs = score.sensitivity([before, after, after])
    assert obs["passed"] == [9, 6, 6] and obs["all"] == [6, 16, 19, 31]
    assert obs["first"]["changed"] == 7
    assert obs["first"]["limits"] == {"support": 4, "settled": 3}
    assert obs["second"]["changed"] == 0 and obs["second"]["delta"] == 0
    assert (len(obs["some"]), len(obs["never"])) == (7, 21)
    assert Counter(r["request"]["start"] for r in after.values()) == {1: 8, 3: 8, 5: 8, 7: 8}
    with pytest.raises(ValueError):
        score.change(before, {**after, 0: after[1]})


def test_prefix_checks_saved_first_turn(tools, monkeypatch):
    score, bundle = tools
    ref = score.ref
    t, old = ref.tasks(bundle, "duration")[0]
    n = old["result"]["requested_steps"]

    class Array:
        def __len__(self):
            return n + 2

        def __getitem__(self, k):
            assert k == slice(None, n + 1)
            return self

    monkeypatch.setattr(ref.fi, "setup", lambda *args: object())
    monkeypatch.setattr(ref.fi, "summarize", lambda *args: dict(old["result"]))
    assert ref.prefix(None, t, old["result"], Array(), old) == ref.fingerprint(old["result"])
    monkeypatch.setattr(ref.fi, "summarize", lambda *args: dict(old["result"], steps=n - 1))
    with pytest.raises(ValueError, match="first third"):
        ref.prefix(None, t, old["result"], Array(), old)


def test_regrade_extended(tools):
    score, _ = tools
    root = Path("reports")
    if not (root / score.REPORT).is_file():
        pytest.skip("Waiting for refined measurements")
    summary = score.build(root, root, score.ref.ROOT, verify=True)
    assert summary["runs"] == 96 and summary["duration"]["matched"] == 32
