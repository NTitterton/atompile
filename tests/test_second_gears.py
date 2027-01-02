"""Round trips from signed surfaces to actual carbon and hydrogen coordinates."""

import json

import pytest

from atompile import second_gears as m
from nanollm.workshop import second_archive as a

s = m.s


@pytest.fixture(scope="module")
def geometry():
    roots = json.loads(s.s.RESULT.read_bytes())
    stock, _, _ = a.reference.stock(dict(recipe=m.recipe.load()))
    paths = list(m.prior.repairs.paths(s.e.stock().features))
    menus = json.loads(s.MENU.read_bytes())
    raw = {k: [dict(round=0, menus=[], rows=v["accepted"])] for k, v in menus["panels"].items()}
    return stock, paths, list(m.parents(roots)), list(m.edits(raw))


def test_sizes():
    case = m.sizes(3395, 51, 48, 18)
    assert case["forecasts"]["search"] == 1536 and case["loads"]["middle"] == 144
    assert case["tickets"]["search"] == 18
    for counts in [
        (3396, 51, 48, 18),
        (2243, 3, 1, 3),
        (3395, 52, 48, 18),
        (2243, 3, 3, 7),
        (3300, 51, 49, 18),
        (2243, True, 3, 4),
    ]:
        with pytest.raises(ValueError):
            m.sizes(*counts)
    with pytest.raises(ValueError):
        m.evidence(sha256="bad")


def test_all_roots(geometry):
    lab = m.factory(*geometry)
    assert lab.named(s.START)[1].signature() == lab.starts[s.START]["follower"]
    body = a.reference.study.p.c.stock()[1]
    for (root, n), branch in lab.histories.items():
        assert len(branch) == m.INITIAL[n]
        for h in (next(iter(branch)), next(reversed(branch))):
            key = root, n, h
            driver, wheel = lab.build(*key)
            original = body.build(lab.removed(*key))
            assert a.indexed.t.m.f.signature(original.part) == wheel.signature()
            assert lab.named("second-" + h[:12])[1].signature() == wheel.signature()
            assert driver.mass_mDa + wheel.mass_mDa == s.formula(n)[-1]
            assert len(lab.trace(*key)) == 1
        with pytest.raises(ValueError):
            lab.trace(root, n, "0" * 64)
    with pytest.raises(ValueError):
        lab.named("second-" + "0" * 12)
    with pytest.raises(ValueError):
        lab.named("split-123")


@pytest.mark.parametrize(
    "bad",
    [
        dict(fill=[1]),
        dict(turn=1),
        dict(loss=3),
        dict(generation=2),
        dict(center_change_A=0.051),
        dict(parent="f" * 64),
        dict(carbon_sha256="0" * 64),
        dict(margin=0),
    ],
)
def test_reject_changed_roots(geometry, bad):
    edits = list(geometry[-1])
    edits[0] = dict(edits[0], **bad)
    with pytest.raises(ValueError):
        m.factory(*geometry[:-1], edits)


def test_missing(geometry):
    with pytest.raises(ValueError):
        m.factory(*geometry[:-1], geometry[-1][:-1])
