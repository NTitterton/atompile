"""Keep launch-index bits, selection order and every balanced candidate reproducible."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import motion_search as s


def gear():
    return json.loads(Path("configs/indexed-motion.json").read_text())["control"]


def basic(k):
    return s.Outcome(k, k, "5" * 64)


def test_eligibility_and_direction_masks():
    assert s.N == 128 and sum(s.TYPES) == s.ALL
    assert s.BUDGET[0] == s.INITIAL + s.BATCH * s.ROUNDS
    for k in range(128):
        flags = s.flags(1 << k)
        assert flags.sum() == 1 and flags[k] and s.mask(flags) == 1 << k
        assert bool((1 << k) & s.REVERSE) == (s.pilot.start(k)[1:] == ("torque", "cold_reverse"))
    for bad in (True, -1, 1 << 128):
        with pytest.raises(ValueError):
            s.flags(bad)
    for bad in ("0" * 15, "4" * 16, " "):
        with pytest.raises(ValueError):
            s.number(bad)


def test_canonical_row():
    for item in (basic(0), basic(s.ALL), basic(s.TORQUE)):
        assert s.Outcome.unpack(item.pack()) == item
    for bad in (
        [0, 0, "0" * 64],
        ["f", "0", "1" * 64],
        ["0" * 32, "f" * 32, "2" * 64],
        ["f" * 32, "0" * 32, "?"],
    ):
        with pytest.raises(ValueError):
            s.Outcome.unpack(bad)
    good = np.zeros((128, 16))
    good[:, [0, 2, 3, 4, 6, 8, 10, 11, 12, 13, 14]] = 1
    good[7, 4] = 0.905
    good[5, 6] = 0.681
    good[0, 4] = 0.03
    good[9, 7] = 7.95
    good[12, 4] = 0.7
    r = s.tally(good)
    assert r.passed == s.ALL ^ (1 << 12)
    assert r.reserve == r.passed ^ (1 << 7) ^ (1 << 5) ^ (1 << 9)


def test_initial_and_evolved():
    initial = s.initial(gear(), set())
    assert len(set(initial)) == 512 and initial == sorted(initial)
    assert sum(map(s.short, initial)) == 256
    values = {w: [basic(s.number(w))] for w in initial}
    group = s.children(values, 1, set())
    assert len(set(group)) == 256 and set(group).isdisjoint(initial)
    assert s.children(dict(reversed(list(values.items()))), 1, set()) == group
    assert group[0] not in s.children(values, 1, {s.number(group[0])})
    with pytest.raises(ValueError):
        s.children(values, 2, set())
    with pytest.raises(ValueError):
        s.initial(gear(), {0})


def test_selection_requires_both_steps():
    paired = s.summaries([basic(s.ALL), basic(s.ALL), basic(s.ALL ^ s.REVERSE), basic(s.ALL)])
    assert paired["joint"] == 112 and paired["finest"] == 128
    assert paired["reverse"] == paired["weakest"] == 0
    fresh = [w for w in s.initial(gear(), set()) if w not in set(gear()) | set(s.STATIC.values())]
    shorter = [w for w in fresh if s.short(w)][:14]
    rest = [w for w in fresh if not s.short(w)][:23]
    words = [*gear(), *s.STATIC.values(), *shorter, *rest]
    data = {w: [basic(0)] * 4 for w in words}
    data[rest[1]] = [basic(s.ALL)] * 4
    data[rest[2]] = [basic(s.REVERSE)] * 4
    data[rest[4]] = [basic(s.ALL ^ s.REVERSE)] * 4
    data[shorter[3]] = [basic(s.ALL ^ 1)] * 4
    data[gear()[0]] = [basic(s.ALL)] * 4
    selected = s.choose(data, gear())
    assert selected == dict(
        primary=rest[1], reverse=rest[2], reserve=rest[4], **{"period-four": shorter[3]}, **s.STATIC
    )
    with pytest.raises(ValueError):
        s.choose(dict(list(data.items())[1:]), gear())
    with pytest.raises(ValueError):
        s.replay([], gear(), set())
