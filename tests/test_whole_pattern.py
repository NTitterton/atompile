"""The design brief does not reveal any chosen cuts or measured torques."""

import pytest

from atompile import whole_pattern as g


def test_indexing():
    assert g.action("01" * 8, 5) == (0x11111111, 5)
    assert g.name(2**32 - 1) == "3" * 16
    for bad in ("01" * 7, "0011 011" * 2, "4" * 16, [0] * 16, "1" * 17):
        with pytest.raises(ValueError):
            g.action(bad, 1)
    for bad in (True, None, 0.0, 8, -1):
        with pytest.raises(ValueError):
            g.action("2" * 16, bad)


def test_no_shared_placements_or_loads():
    a, b = g.requests("train"), g.requests("test")
    assert (len(a), len(b)) == (1024, 480)
    assert len(set(map(g.prompt, a + b))) == 1504
    assert len({(q.span, q.axial, q.register) for q in a + b}) == 96
    assert not {v for q in a for v in q.loads} & {v for q in b for v in q.loads}
    assert a[0].loads == (700, -700, 725, -725, 750, -750, 775, -775)
    assert a[-1].loads[-1] == -1150 and b[-1].loads[-1] == -1137
    assert len(set(g.MARKERS)) == 17
    assert g.NOMINAL["nominal-indexed"] not in g.prompt(a[0])


def test_integer_distance_and_order():
    q = g.Request(81500, -5750, 0, 0, 700)
    z = g.Request(81600, -5450, 0, 1, 1075)
    assert q.distance(z) == 3 * 1500**2
    assert g.nearest(g.requests("test")[0]) == 128
    assert g.nearest(g.requests("train")[-1]) == 1023
    # The midpoint of two consecutive mounts at register zero goes to the first.
    assert g.nearest(g.Request(81585, -5645, 0, 1, 700)) == 0
    with pytest.raises(ValueError):
        q.distance(g.requests("test")[-1])


@pytest.mark.parametrize(
    "field, val",
    [("axial", -5450.0), ("span", 81400.1), ("first", 1076), ("phase", True), ("register", 8)],
)
def test_invalid_request(field, val):
    args = dict(span=81500, axial=-5750, register=5, phase=0, first=925)
    args[field] = val
    with pytest.raises(ValueError):
        g.Request(**args)


def test_balance_is_sealed():
    with pytest.raises(ValueError, match="Changed"):
        g.balance(list(range(17619)))
    with pytest.raises(ValueError, match="sorted"):
        g.balance(list(range(17619))[::-1])
