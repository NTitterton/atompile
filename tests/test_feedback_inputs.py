"""Make sure new signed panels cannot disclose an unmeasured two-tooth result."""

import importlib

import numpy as np
import pytest

pytest.importorskip("torch")
f = importlib.import_module("nanollm.workshop.feedback_inputs")
api = f.api
WORD = "0000000000000000"


def panel(phase, *, other=False):
    scopes = ((0, 15), (3,), (), (10, 11, 12)) * 64
    size = sum(4 ** len(x) for x in scopes)
    ticks = np.arange(size * 36, dtype="<i4").reshape(size, 36)
    ticks = ticks % 127 + phase
    ticks[0, 1] = f.c.MIN
    ticks[1, 0] = f.c.CLIP + 17
    if other:
        # Only the joint change at the wraparound has this index.
        ticks[5] += 512
    return api.Responses(0, phase, scopes, ticks)


def test_initial_only():
    a, b = panel(1), panel(3)
    original = f.at_site([a, b], WORD)
    alt = f.at_site([b, panel(1, other=True)], WORD)
    assert f.stamp(original) == f.stamp(alt)
    assert len(original) == 15 and all(len(p.pack()["costs"]) == 49 for p in original)
    assert f.stamp(f.at_site([panel(1), panel(3, other=True)], "1" * 16)) != f.stamp(
        f.at_site([a, b], "1" * 16)
    )
    with pytest.raises(ValueError):
        f.at_site([a, a], WORD)


def test_adjacent_questions_share_readings():
    group = f.at_site([panel(1), panel(3)], WORD)
    rows = list(group) * 64
    assert f.check(rows, [WORD] * 8) == rows
    with pytest.raises(ValueError, match="order"):
        f.check(rows[:-1], [WORD] * 8)
    with pytest.raises(ValueError, match="draft"):
        f.check(rows, [WORD] * 7 + ["2" * 16])
    rows[8], rows[9] = rows[9], rows[8]
    with pytest.raises(ValueError, match="overlapping"):
        f.check(rows, [WORD] * 8)


def test_released_contexts():
    if not f.TOKENS.exists():
        pytest.skip("Awaiting held-out observation records")
    pin = f.digest(f.REPORT)
    rows = f.observations(pin)
    history = f.m.s.verify_file(f.TOKENS, f.digest(f.TOKENS))
    assert len(rows) == 960
    for name in f.TREATMENTS:
        informed = name == "informed"
        prompts = f.q.prompts(api.REQUESTS, rows, informed=informed)
        assert history[name]["tokens"]["prompts"] == f.b.a.stamp(prompts)
        assert history[name]["feedback"] == pin and history[name]["informed"] is informed
        assert history[name]["tokens"]["rows"] == 960
        assert history[name]["tokens"]["longest"] <= 400
