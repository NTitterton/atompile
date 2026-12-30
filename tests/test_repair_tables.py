"""Round trips through independent observed and counterfactual game tables."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import repair_tables as t


def included():
    # Alternatives at two adjacent sites look good alone but clash together.
    y = np.zeros((8, 16, 256), dtype=np.int64)
    a, b = t.c.LETTERS[:, :2].T
    y[:, 15, :] = (a != 1) * 100 + (b != 3) * 200 + ((a == 1) & (b == 3)) * 500
    p = t.q.Feedback.measure("0" * 16, y, 2)
    words = t.g.drawings(p)
    vals = t.q.observed(y, words)
    zero = np.zeros_like(vals)
    return p, list(t.answer_rows(0, p, set(), vals, zero, zero))


def test_play():
    p, rows = included()
    episode = t.recover(0, p, set(), rows)
    assert episode.best == 46
    assert rows[46]["visible"] and rows[46]["best"]
    assert rows[0]["additive"] == [0] * 8 and rows[0]["measured"] == [500] * 8
    assert not rows[0]["visible"]
    assert t.submit(p, 46) == "3" + "0" * 15
    assert episode.payoff(46, 2) == pytest.approx(400 / (2 * t.c.DENOM * t.g.SCALE), abs=1e-20)
    assert episode.payoff(0, 5) == 0
    for k in (-1, 49, True):
        with pytest.raises(ValueError):
            episode.payoff(k, 5)


@pytest.mark.parametrize(
    "field,value",
    [
        ("rank", 3),
        ("illegal", 1),
        ("visible", True),
        ("word", "abcd"),
        ("best", True),
        ("missed", [1] * 8),
        ("additive", [200] * 8),
    ],
)
def test_tampering(field, value):
    p, rows = included()
    records = deepcopy(rows)
    records[0][field] = value
    with pytest.raises(ValueError):
        t.recover(0, p, set(), records)


def test_observation_disjoint():
    pyarrow = pytest.importorskip("pyarrow")
    p, records = included()

    class Batch:
        def __init__(self):
            self.first = True

        def batches(self, kind, split, *, offset, take):
            if self.first:
                assert kind == "games" and (offset, take) == (0, 1)
            assert split == "test"
            if kind == "games":
                yield pyarrow.Table.from_pylist([t.source.question("test", 0, p)])
            else:
                assert kind == "repairs" and (offset, take) == (0, 49)
                yield pyarrow.Table.from_pylist(records[:8])
                yield pyarrow.Table.from_pylist(records[8:])

    db = Batch()
    assert t.feedback(db, "test", 0).pack() == p.pack()
    db.first = False
    assert t.play(db, "test", 0, set()).best == 46


def test_inventory():
    assert t.COUNTS["repairs"] == dict(train=50176, test=23520)
    assert t.COUNTS["decisions"] == dict(plain=6240, guided=6240)
    with pytest.raises(ValueError):
        t.evidence("missing", sha256="x")
