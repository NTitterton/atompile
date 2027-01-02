"""Test the source-only reader before any force or motion results are available."""

import json
from copy import deepcopy

import pytest

from atompile import gap_repairs as m
from nanollm.workshop import gap_archive as a

s = m.s


@pytest.fixture(scope="module")
def parts():
    stock, _, _ = a.reference.stock(dict(recipe=m.recipe.load()))
    benchmark = json.loads(s.s.s.RESULT.read_bytes())
    old = json.loads(s.s.RESULT.read_bytes())
    paths = list(m.prior.repairs.paths(s.e.stock().features))
    return (
        stock,
        paths,
        list(m.parents(benchmark, old)),
        list(m.previous(a.old_search(), old)),
        list(m.edits(json.loads(s.MENU.read_bytes()))),
    )


def test_sizes():
    assert m.sizes(34, False)["loads"]["middle"] == 272
    assert m.sizes(46, True)["intervals"] == {m.RUN: 384}
    for running in [False, True]:
        result = m.sizes(37, running)
        assert result["forecasts"]["search"] == 1536 and result["tickets"]["search"] == 20
        assert result["edits"]["geometry"] == 243
        assert ("starts" in result) == running
        assert result["plans"]["settings"] == len(m.PLANS) + 2 * running
    for v, w in [(33, True), (47, False), (False, False), (35, 1)]:
        with pytest.raises(ValueError):
            m.sizes(v, w)
    with pytest.raises(ValueError):
        m.evidence(sha256="no")


def test_all_groups(parts):
    f = m.factory(*parts)
    assert f.named(s.START)[1].signature() == f.starts[s.START]["follower"]
    assert f.named(m.REFERENCE)[1].signature() == f.starts[m.REFERENCE]["follower"]
    assert len(f.changes) == 243
    assert sum(x["seen_spring"] for x in f.changes.values()) == 3
    old = set(f.removed(s.START))
    body = a.reference.study.p.c.stock()[1]
    for key in s.GROUPS:
        block = [(k, v) for k, v in f.changes.items() if v["group"] == key]
        assert len(block) == s.TOTALS[key][1]
        for k, row in [block[0], block[-1]]:
            gone = set(f.removed(k))
            assert sorted(gone - old) == row["remove"] and sorted(old - gone) == row["fill"]
            driver, gear = f.named(k)
            assert driver.mass_mDa + gear.mass_mDa == s.formula(key)[-1]
            assert gear.signature() == a.indexed.t.m.f.signature(body.build(sorted(gone)).part)
    with pytest.raises(ValueError):
        f.named("nonexistent")


@pytest.mark.parametrize(
    "key",
    [
        "caps",
        "carbon_sha256",
        "turn",
        "group",
        "remove",
        "fill",
        "root",
        "parent",
        "seen_spring",
        "center_change_A",
    ],
)
def test_changed(parts, key):
    edits = deepcopy(parts[-1])
    row = edits[0]
    row[key] = dict(
        caps=0,
        carbon_sha256="f" * 64,
        turn=True,
        group="add-1",
        remove=[7],
        fill=row["fill"][:1],
        root=m.REFERENCE,
        parent="0" * 64,
        seen_spring=not row["seen_spring"],
        center_change_A=0.051,
    )[key]
    with pytest.raises(ValueError):
        m.factory(*parts[:-1], edits)


def test_missing(parts):
    stock, paths, roots, prior, edits = parts
    with pytest.raises(ValueError):
        m.factory(stock, paths, roots[:1], prior, edits)
    with pytest.raises(ValueError):
        m.factory(stock, paths, roots, prior[:-1], edits)
    with pytest.raises(ValueError):
        m.factory(stock, paths, roots, prior, edits[:-1])
    with pytest.raises(ValueError):
        m.factory(stock, paths, roots, prior, edits + [edits[0]])
    with pytest.raises(ValueError):
        m.factory(stock, paths, roots, list(reversed(prior[:-1])) + [prior[0]], edits)
