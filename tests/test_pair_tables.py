"""Round-trip a synthetic training neighborhood without the model or score files."""

import copy

import numpy as np
import pytest

from atompile import pair_tables as t


def sample():
    g = t.g
    p = t.q.Feedback("0" * 16, 1, np.full((16, 4, 8), 100 * g.c.DENOM, dtype=np.int64))
    seq = g.catalog(p.draft)
    idx = t.K + g.order(p)[1]
    blocked = {int(seq[idx[-1]] @ t.q.WEIGHTS)}
    values, bad = g.guess(p, blocked)
    values[idx[0]] = 80 * g.c.DENOM
    values[idx[0], 3] = 90 * g.c.DENOM
    values[idx[2], 0] = g.c.MISS**2
    lost = np.zeros_like(values)
    lost[idx[2], 0] = 1
    stats = (values, bad, lost, np.zeros_like(values))
    records = list(t.answers(0, p, blocked, stats))
    return p, blocked, records, t.proof(0, *stats)


def test_accepted_and_rejected_one_trial():
    p, banned, records, check = sample()
    item = t.recover(0, p, banned, records, check)
    assert item.index == 0 and item.incumbent == 0 and item.best_trial() == 0
    good = item.play(0, 3)
    assert good["installed"] == t.submit(p, 0) == "11" + "0" * 14
    assert good["gain"] == 10 and good["accepted"]
    assert good["designer"] == -good["tester"] == 10 / t.g.SCALE
    assert item.play(0, 2)["designer"] == 15 / t.g.SCALE
    for j in (1, 2, 431):
        bad = item.play(j, 7)
        assert bad["installed"] == p.draft and not bad["accepted"]
        assert bad["designer"] == bad["tester"] == 0 and bad["cost"] == 100
    for bad in (True, -1, 432, "0"):
        with pytest.raises(ValueError):
            item.play(bad, 0)
    with pytest.raises(ValueError):
        item.play(0, 8)
    assert not item.outcomes[0].flags.writeable


def test_archive_rejects_corruption():
    p, banned, records, check = sample()
    for key, value in (
        ("word", p.draft),
        ("code", 20),
        ("illegal", True),
        ("id", 1),
        ("action", 10),
        ("missed", [257] * 8),
        ("measured", [0] * 8),
    ):
        tmp = copy.deepcopy(records)
        tmp[0][key] = value
        with pytest.raises(ValueError):
            t.recover(0, p, banned, tmp, check)
    with pytest.raises(ValueError):
        t.recover(0, p, banned, records, dict(check, exceptions=[[0, 0, 1, 0]]))
    with pytest.raises(ValueError):
        t.recover(0, p, banned, records[::-1], check)


def test_observe_reads_no_trials():
    p, banned, _, _ = sample()
    row = t.question("train", 0, p, banned)

    class Batch:
        def to_pylist(self):
            return [row]

    class Panel:
        def batches(self, name, part, offset, take):
            assert (name, part, offset, take) == ("games", "train", 0, 1)
            yield Batch()

    assert t.observe(Panel(), "train", 0, banned).pack() == p.pack()
    row["word"] = "1" * 16
    with pytest.raises(ValueError):
        t.observe(Panel(), "train", 0, banned)


def test_sparse_counts_at_known_drawings():
    p, _, _, _ = sample()
    data = p.costs.copy()
    data[0, 3, 0] = t.g.c.MISS**2
    p = t.q.Feedback(p.draft, 1, data)
    actual, bad = t.g.guess(p, set())
    missed = np.zeros_like(actual)
    missed[:, 0] = actual[:, 0] >= t.g.c.MISS**2
    values = (actual, bad, missed, np.zeros_like(missed))
    rows = list(t.answers(0, p, set(), values))
    note = t.proof(0, *values)
    assert note["exceptions"]
    result = t.recover(0, p, set(), rows, note)
    assert np.array_equal(result.outcomes[2], missed)
