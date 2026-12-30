"""Locks, reversed groups, prediction bits and the 128-start comparison."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import motion_trials as t


def test_complete_reversed_blocks(tmp_path, monkeypatch):
    words = [t.rules.name(i) for i in range(6)]
    assignments = t.assignments(words, "measure", 0, 192)
    assert len(set(assignments)) == 192
    assert assignments == t.assignments(words, "repeat", 0, 192)[::-1]
    collected = []

    def record(root, phase, key, stamp, reserve):
        collected.append((phase, key))
        return 1

    monkeypatch.setattr(t, "prepare", lambda *args: ({"names": words}, {}))
    monkeypatch.setattr(t.m, "visit", record)
    for start in range(0, 192, 32):
        for phase in t.PHASES:
            t.run(phase, tmp_path, "a" * 64, 1, 1, start, start + 32)
    assert [k for p, k in collected if p == "measure"] == assignments
    assert [k for p, k in collected if p == "repeat"] == [
        k for i in range(0, 192, 32) for k in reversed(assignments[i : i + 32])
    ]
    for i, j in [(0, 193), (1, 1), (True, 2), (-1, 3)]:
        with pytest.raises(ValueError):
            t.assignments(words, "measure", i, j)
    with pytest.raises(ValueError):
        t.assignments(words[:-1] + [words[0]], "measure", 0, 192)
    with pytest.raises(ValueError):
        t.run("other", tmp_path, "a" * 64, 1, 1)
    with pytest.raises(ValueError):
        t.m.inventory(tmp_path, "measure", {"names": words})


def test_little_endian_and_predictions():
    one = t.rules.Outcome(5, 0, "0" * 64).pack()
    two = t.rules.Outcome(1 + (1 << 127), 0, "0" * 64).pack()
    masks = {k: one for k in t.rules.SETTINGS}
    w = t.grade.REFERENCE
    masks["matched"] = two
    selection = dict(drawings={w: {}}, final={w: dict(masks=masks)})
    got = t.predictions(selection)[w]
    assert np.flatnonzero(got["paired"]).tolist() == [0]
    assert np.flatnonzero(got["matched"]).tolist() == [0, 127]
    assert np.flatnonzero(got["short_step"]).tolist() == [0, 2]
    del masks["medium"]
    with pytest.raises(ValueError, match="four"):
        t.predictions(selection)


def test_original_identity_and_new_launch_group():
    if not t.m.REPORT.is_file():
        pytest.skip("Need original controls")
    assert t.digest(t.m.REPORT) == t.CONTROL
    plan, stamp = t.m.identity(False)
    name = t.grade.REFERENCE
    rows = t.m.common.read(t.m.LAUNCHES, t.m.common.LIMIT)
    sample = next(row for row in rows if row["key"][-1] == name)
    key = sample["key"]
    assert name in stamp["names"]
    assert t.m.p.assembly(name)[1] == plan["drawings"][name]["drawing"]
    copied = deepcopy(sample["records"])
    assert t.m.group(key, copied) == copied
    copied[0]["start"] = "invalid"
    with pytest.raises(ValueError):
        t.m.group(key, copied)


def test_selected_assemblies():
    if not t.search.OUT.is_file():
        pytest.skip("Need the motion competition")
    pin = t.digest(t.search.OUT)
    with pytest.raises(ValueError, match="commitment"):
        t.prepare("f" * 64, False)
    stamp, selection = t.prepare(pin, False)
    assert stamp["names"] == sorted(selection["drawings"])
    assert len(stamp["names"]) == 6
    assert t.grade.REFERENCE not in stamp["names"]
    assert all(len(g) == 5 for g in t.predictions(selection).values())


def test_replay_direct_launches():
    if not t.SUMMARY.exists():
        pytest.skip("Need the direct launches")
    report = t.archive("check", None, t.digest(t.search.OUT), None)
    assert report["recorded"] == report["repeated"] == 1536
    main = report["primary"]
    assert report["roles"]["primary"] == main["name"]
    assert main["change"] == len(main["gained"]) - len(main["lost"])
    assert report["improved"] == (main["passed_candidate"] > 111)
    for word, r in report["results"].items():
        assert word in report["names"]
        total = sum(sum(q.values()) for q in r["starts"]["passed"].values())
        assert total == r["versus_reference"]["both"]["passed_candidate"]


def test_separate_motion_references():
    control = {"reference": t.CONTROL, "driver": t.ORIGINAL_DRIVER}
    chosen = {"roles": {"primary": "1" * 16}}
    score = {"reference": t.grade.REFERENCE, "primary": {"change": 1}}
    x = t.combine(control, chosen, score)
    assert x["reference"] == control["reference"] and x["reference_pattern"] == score["reference"]
    assert x["improved"] and x["driver"] == t.ORIGINAL_DRIVER
    assert x["reporting"] == t.digest(Path(t.__file__)) and x["reporting"] != x["driver"]
    with pytest.raises(ValueError):
        t.combine(control, chosen, {**score, "reference": "2" * 16})
    stamp = {"driver": x["reporting"], "reference": t.CONTROL}
    assert t.collection(stamp, t.ORIGINAL_DRIVER) == control
    assert t.collection(stamp, x["reporting"]) == stamp
    with pytest.raises(ValueError):
        t.collection(stamp, "f" * 64)


def test_control_grid_as_standin(monkeypatch):
    """Exercise the actual merge with 128-start controls in place of the pending new runs."""
    if not t.m.REPORT.exists():
        pytest.skip("Control not available")
    spec = t.m.f.settings()
    plan, records = t.m.archive("check", None, None)
    candidates = sorted(t.grade.old.unpack(plan, spec, records))
    words = [k for k in candidates if k != t.grade.REFERENCE][:6]
    subset = [r for r in records if r["key"][2] in words]
    drawings = {k: plan["drawings"][k]["drawing"] for k in words}
    sample = dict(drawings=drawings, roles={"primary": words[0]})
    # Use the real assemblies and both complete integration steps. Keep the
    # original reference alone in the comparison to avoid reusing candidates.
    first = t.grade.old.unpack

    def reference(*args):
        data = first(*args)
        return {t.grade.REFERENCE: data[t.grade.REFERENCE]}

    monkeypatch.setattr(t.grade.old, "unpack", reference)
    monkeypatch.setattr(
        t, "predictions", lambda _: {w: {"paired": np.ones(128, dtype=bool)} for w in words}
    )
    stamp = {"names": words, "driver": t.ORIGINAL_DRIVER, "reference": t.CONTROL}
    report = t.evaluate(stamp, sample, subset)
    assert report["recorded"] == 1536 and report["reference"] == t.CONTROL
    assert report["reference_pattern"] == "0" * 16
    assert report["primary"]["total"] == 128 and report["primary"]["passed_reference"] == 111
