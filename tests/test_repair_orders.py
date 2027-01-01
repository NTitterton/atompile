"""Stable ties and the choice of when to look for a gain."""

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from atompile import repair_orders as q
from atompile.fetch import digest


def test_lower_indices_win_a_tie():
    scores = np.zeros((3, 48), np.float64)
    scores[1, [10, 14]] = 2
    assert q.ranking(scores)[1, :4].tolist() == [10, 14, 0, 1]
    scores[2, 1] = np.nan
    with pytest.raises(ValueError):
        q.ranking(scores)


def test_order_eligible_then_failed():
    signal = np.arange(128, dtype=float)[None, None, :]
    scores = np.broadcast_to(signal, (2, 48, 128))
    status = np.zeros((2, 128), bool)
    status[0, [4, 8, 27]] = True
    status[1, [3, 5]] = True
    order = q.inspect(status, scores, -scores)
    assert order[0, 0, :6].tolist() == [27, 8, 4, 0, 1, 2]
    assert order[1, -1, :6].tolist() == [5, 3, 0, 1, 2, 4]
    assert order.dtype == np.uint8 and np.all(np.sort(order) == np.arange(128))


def expected(risks, odds, k):
    # Enumerate joint outcomes independently, counting each short-circuited decision.
    total = 0.0
    for flags in itertools.product((0, 1), repeat=len(risks) + len(odds)):
        prob = np.prod([p if x else 1 - p for x, p in zip(flags, risks + odds, strict=True)])
        losses = flags[: len(risks)]
        gain = flags[len(risks) :]
        if any(losses[:k]):
            cost = losses.index(1) + 1
        else:
            cost = k + (gain.index(1) + 1 if any(gain) else len(gain))
            if any(gain):
                cost += losses[k:].index(1) + 1 if any(losses[k:]) else len(losses) - k
        total += prob * cost
    return total


@pytest.mark.parametrize("odds", [[0.0, 0.0], [0.9, 0.1], [0.4, 0.1], [1.0, 1.0], [0.7, 0.6]])
def test_historical_placement(odds):
    risk = [0.85, 0.3, 0.08]
    seen = np.array([[True, True, True, False, False]])
    lost = np.array([[risk + [0.0, 0.0]]])
    gained = np.array([[[0.0, 0.0, 0.0] + odds]])
    pos = int(q.timing(seen, lost, gained)[0, 0])
    reference = [expected(risk, odds, k) for k in range(4)]
    assert reference[pos] == pytest.approx(min(reference))
    gained[0, 0, 1] = 0.01
    with pytest.raises(ValueError):
        q.timing(seen, lost, gained)


def test_original_sources():
    cfg = q.settings()
    assert cfg["sources"][str(q.p.PLAN)] == digest(q.p.PLAN)
    assert cfg["players"] == digest(q.p.PICKS)
    if not q.PLAN.exists():
        pytest.skip("Awaiting both ranking checks")
    obj = json.loads(q.PLAN.read_bytes())
    assert obj["reader"] == digest(Path(q.__file__)) and obj["protocol"] == q.PIN
    assert sorted(obj["designers"]) == list(q.DESIGN)
    assert sorted(obj["testers"]) == list(q.PROBE)
    assert obj["rows"] == 2048 and obj["edits"] == 48 and obj["starts"] == 128
