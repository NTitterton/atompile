"""Verify that an engineering search cannot change the one-shot LLM entry."""

import numpy as np
import pytest

from nanollm.workshop import brake_transfer as tool

t, d, score = tool.t, tool.d, tool.score


def dummy(n, uniform=1, start=0):
    mask = ((1 << n) - 1) << start
    return score.Result((mask,) * 5, np.tile(np.array([3, 3, uniform], np.int64), (n, 1)), "2" * 64)


def sweep():
    question = [d.pattern(d.REFERENCE, pair) for pair in d.PAIRS]
    row = dummy(10)
    return dict.fromkeys(d.names(question, "repeat"), row)


def test_all_double_changes_and_ties():
    rows = sweep()
    learned = "2" + "0" * 14 + "3"
    selected = t.shortlist(rows, learned)
    expected = sorted(w for w in rows if w.count("0") == 14)
    assert selected["shortlist"] == expected[:24]
    assert selected["first_excluded"] == expected[24]
    assert selected["rank"] == expected.index(learned) + 1
    assert not selected["on_list"]
    assert selected["pairs"] == 1080 and selected["better_count"] == 0
    assert len(selected["measure"]) == 26
    rows[expected[-1]] = dummy(11)
    rows[expected[-2]] = dummy(10, 2)
    rows[d.REFERENCE] = dummy(128)
    rows["0" * 15 + "2"] = dummy(128)
    pick = t.shortlist(rows, learned)
    assert pick["shortlist"][:2] == [expected[-1], expected[-2]]
    assert pick["learned"] == learned
    del rows[expected[0]]
    with pytest.raises(ValueError):
        t.shortlist(rows, learned)


def test_eligibility_and_intersection():
    layout = t.shortlist(sweep(), d.REFERENCE)
    assert layout["rank"] is None
    assert len(layout["measure"]) == 25
    a, b = t.PANELS
    measurements = {w: {a: dummy(5), b: dummy(5)} for w in layout["measure"]}
    x, y, z = layout["shortlist"][:3]
    measurements[d.REFERENCE] = {a: dummy(100), b: dummy(100)}
    measurements[x] = {a: dummy(20), b: dummy(20, start=20)}
    measurements[y] = {a: dummy(6), b: dummy(6)}
    measurements[z] = {a: dummy(6, 2), b: dummy(6)}
    report = t.refinement(layout, measurements)
    assert report["nominations"] == dict(learned=d.REFERENCE, search=z)
    assert report["integrate"] == [z]
    assert report["order"][:2] == [z, y]
    assert report["order"][-1] == x
    assert report["launches"] == 25 * 1280
    del measurements[z][b]
    with pytest.raises(ValueError):
        t.refinement(layout, measurements)


def test_same_winner_measured_once():
    initial = t.shortlist(sweep(), d.REFERENCE)
    chosen = initial["shortlist"][0]
    layout = t.shortlist(sweep(), chosen)
    assert layout["on_list"] and layout["rank"] == 1
    observations = {w: dict.fromkeys(t.PANELS, dummy(12)) for w in layout["measure"]}
    report = t.refinement(layout, observations)
    assert report["nominations"] == {"learned": chosen, "search": chosen}
    assert report["integrate"] == [chosen]


def test_stale_blocks(tmp_path):
    w = "1" + "0" * 15
    tag = dict(version=1)
    rows = {k: dummy(6).pack() for k in t.PANELS}
    parent = tmp_path / "measure"
    parent.mkdir()
    dest = tool.path(tmp_path, "measure", w)
    doc = dict(phase="measure", word=w, study=tag, rows=rows, stamp=d.stamp(rows))
    dest.write_bytes(d.encode(doc))
    tool.inventory(tmp_path, "measure", [w])
    assert tool.read(tmp_path, "measure", w, tag) == rows
    with pytest.raises(ValueError):
        tool.read(tmp_path, "measure", w, dict(version=2))
    dest.write_bytes(d.encode(dict(doc, stamp="b" * 64)))
    with pytest.raises(ValueError):
        tool.read(tmp_path, "measure", w, tag)
    (parent / "extra").write_bytes(b"")
    with pytest.raises(ValueError):
        tool.inventory(tmp_path, "measure", [w])
    for name in ("", "../", "4" * 16):
        with pytest.raises(ValueError):
            tool.path(tmp_path, "measure", name)


def test_control_from_archive():
    control = d.read(d.CONTROL, t.digest(d.CONTROL))
    log = d.read(d.archive(d.CONTROL), control["archive"], packed=True)
    measurements = {p: score.receiver(tool.f.unpack(log[d.REFERENCE][p])).pack() for p in t.PANELS}
    if d.PLAN.exists():
        tool.control(d.REFERENCE, measurements)
        measurements[t.PANELS[0]][2] = "a" * 64
        with pytest.raises(ValueError):
            tool.control(d.REFERENCE, measurements)
    else:
        assert set(log[d.REFERENCE]) == {"20fs", *t.PANELS}


def test_selected_fine_result():
    if not t.OUT.exists():
        pytest.skip("Awaiting fine-screen nominations")
    selection, doc, _ = t.read_fine(t.digest(t.OUT))
    assert doc["order"][0] == doc["nominations"]["search"]
    assert doc["nominations"]["learned"] == selection["learned"]
    assert doc["launches"] == doc["repeats"] == 1280 * len(selection["measure"])
