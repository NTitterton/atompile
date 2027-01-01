"""Protect working starts in each setting and check the precise improvement."""

import json

import numpy as np
import pytest

from atompile import shared_gains as g
from atompile.fetch import digest


def test_starts_do_not_wrap_in_the_final_byte():
    tests = np.zeros(128, bool)
    tests[[0, 65, 127]] = True
    assert g.mask(tests) == (1 << 127) + (1 << 65) + 1
    assert g.starts(g.mask(tests)) == [0, 65, 127]
    for bad in (tests.astype(int), tests[:-1], np.zeros((128, 1), bool)):
        with pytest.raises(ValueError):
            g.mask(bad)
    for bad in (1 << 128, -1, True):
        with pytest.raises(ValueError):
            g.starts(bad)


def test_a_common_gain_does_not_excuse_one_loss():
    b = dict(x=5, y=3)
    r = g.change(b, dict(x=13, y=9))
    assert r["shared"] == [3]
    assert r["settings"]["y"]["losses"] == [1]
    assert not r["strict"] and not r["confirmed"]
    with pytest.raises(ValueError):
        g.change(b, dict(y=1))


def test_the_improvement_may_change_its_identity():
    r = g.change(dict(x=1, y=2), dict(x=3, y=3))
    assert r["strict"] and not r["confirmed"]
    assert not r["shared"]
    assert g.change(dict(x=1, y=2), dict(x=5, y=6))["confirmed"]


def test_every_edit_must_be_considered_even_without_a_shared_field_gain():
    names = [[f"d{i:02d}" for i in range(49)]]
    m = {k: dict.fromkeys(g.FIELDS, 1) for k in names[0]}
    m["d01"] = dict.fromkeys(g.FIELDS, 5)
    m["d47"] = dict(zip(g.FIELDS, [9, 3, 3], strict=True))
    m["d48"] = dict(zip(g.FIELDS, [3, 5, 1], strict=True))
    report = g.screening(names, m)
    assert report == g.screening(names, m, True)
    assert report["counts"]["all_fields"]["cases"] == [[0, 0], [0, 46]]
    assert report["counts"]["same_fields"]["cases"] == [[0, 0]]
    assert report["counts"]["same_fine"]["edits"] == 2
    assert report["counts"]["20fs"]["edits"] == 3
    del m["d48"]
    with pytest.raises(ValueError):
        g.screening(names, m)


def mini():
    source, edit = "a", "b"
    fields = {k: dict.fromkeys(g.FIELDS, f"{j:032x}") for k, j in [(source, 1), (edit, 5)]}
    plan = dict(
        drawings=[source, edit],
        fields=fields,
        starts=256,
        measurements=512,
        choices=[
            dict(
                draft=4,
                move=2,
                original=source,
                edited=edit,
                field=g.change(dict.fromkeys(g.FIELDS, 1), dict.fromkeys(g.FIELDS, 5)),
            )
        ],
    )
    direct = {
        t: {(k, i): i == 0 or (k == edit and i == 2) for k, i in g.keys(plan)} for t in g.FINE
    }
    return plan, direct


def test_match_each_launch_and_require_an_identical_witness_across_all_five():
    plan, direct = mini()
    assert g.comparison(plan, direct)["passing"] == [[4, 2]]
    for t in g.FINE:
        direct[t]["b", 2] = False
        direct[t]["b", 9] = True
    r = g.comparison(plan, direct)
    assert r["strict"] == r["same_direct"] == 1
    assert r["confirmed"] == 0 and r["passing"] == []
    direct[g.FINE[0]]["b", 0] = False
    assert g.comparison(plan, direct)["strict"] == 0


def test_no_shortcuts_for_missing_or_misattributed_data():
    plan, direct = mini()
    del direct[g.FINE[1]]["a", 127]
    with pytest.raises(ValueError):
        g.comparison(plan, direct)
    plan, direct = mini()
    plan["fields"]["b"]["5fs"] = "0" * 32
    with pytest.raises(ValueError):
        g.comparison(plan, direct)


def test_complete_plan():
    assert g.settings()["originals"] == 32
    assert g.FIELDS == ("20fs", "5fs", "1.25fs")
    if not g.PLAN.exists():
        pytest.skip("Await the screening report")
    doc = g.load(digest(g.PLAN))
    assert doc["counts"]["all_fields"]["cases"] == g.settings()["eligible"]
    assert [doc["counts"][k]["edits"] for k in g.FIELDS] == [33, 30, 37]
    assert doc["counts"]["same_fields"]["edits"] == 4
    assert len(g.keys(doc)) == 1408
    assert len(set(g.keys(doc))) == 1408


def test_verified_report():
    if not g.OUT.exists():
        pytest.skip("Await all direct measurements")
    report = json.loads(g.OUT.read_bytes())
    assert report["archive"] == digest(g.OUT.with_name(g.OUT.name + ".gz"))
    assert report["plan"] == digest(g.PLAN)
    assert report["recorded"] == report["repeated"] == 2816
    assert report["controls"]
    score = report["results"]
    assert len(score["cases"]) == 6
    assert score["drafts"] <= score["confirmed"] <= score["same_direct"] <= score["strict"] <= 6
    assert score["confirmed"] == sum(t["confirmed"] for t in score["cases"])
