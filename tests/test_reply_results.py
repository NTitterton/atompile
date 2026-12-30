"""Test paired fallback, raw drawing identity and direction-block calculations."""

import importlib
from copy import deepcopy

import numpy as np
import pytest

from atompile import reply_results as s

m, g, N = s.m, s.g, s.N


def fixture():
    unit = s.COST
    obs = g.q.Feedback("0" * 16, 2, np.full((16, 4, 8), 100 * unit, dtype=np.int64))
    seq = g.catalog(obs.draft)
    ix = g.KNOWN + g.order(obs)[1]
    y = np.full((len(seq), 8), 100 * unit, dtype=np.int64)
    # Trial 1 is the oracle. Trials 2 and 3 are new. Trial 3 would lose without fallback.
    y[ix] = 120 * unit
    y[ix[0]] = 95 * unit
    y[ix[1]] = 80 * unit
    y[ix[2]] = 83 * unit
    y[ix[2], 3] = 90 * unit
    readings = (y, np.zeros(len(y), bool), np.zeros_like(y), np.zeros_like(y))

    def prepare(actions, cols):
        return dict(
            actions=actions,
            words={k: [g.q.encode(seq[ix[row[0]]])] * N for k, row in actions.items()},
            scores={v: {k: "0" * 64 for k in cols(v)} for v in m.MODES},
            logits=N * sum(sum(cols(v).values()) for v in m.MODES),
        )

    previous = prepare({k: [0] * N for k in m.ref.METHODS}, m.ref.columns)
    previous.update(
        incumbent=[0] * N,
        testers={k: [0] * N for k in m.ref.TESTERS},
        tester_residuals={k: "00" * (N * 8 * 4) for k in m.ref.TESTERS},
        ties={k: 0 for k in (*m.ref.RAW, *m.ref.DESIGNERS)},
    )
    actions = {k: [0] * N for k in m.DESIGNERS}
    for j, seed in enumerate(m.SEEDS):
        actions[m.key("plain", seed, "reply")] = [j + 1] * N
    choices = prepare(actions, m.columns)
    choices["ties"] = {k: 0 for k in m.DESIGNERS}
    old = s.ref.measure(0, obs, readings, previous)
    combined = s.join(previous, choices)
    out = s.measure(0, obs, readings, old, combined)
    return obs, readings, previous, choices, combined, old, out


def test_only_the_new_readings():
    obs, measured, prev, picks, combined, row, extra = fixture()
    assert len(extra["added"]) == 2
    data, bad = s.checked(row, extra, obs, set(), prev, combined)
    assert not any(bad.values()) and set(data) == {"incumbent", *s.ref.METHODS, *m.DESIGNERS}
    for name, change in (
        ("id", 2),
        ("sha256", "1" * 64),
        ("added", []),
        ("added", extra["added"] * 2),
    ):
        with pytest.raises(ValueError):
            s.checked(row, {**extra, name: change}, obs, set(), prev, combined)
    for field, v in (
        ("cost", [0] * 8),
        ("drawing", "3" * 16),
        ("illegal", True),
        ("missed", [99] * 8),
    ):
        corrupt = deepcopy(extra)
        corrupt["added"][0][field] = v
        with pytest.raises(ValueError):
            s.checked(row, corrupt, obs, set(), prev, combined)
    measured[0][-1, 0] += 1
    with pytest.raises(ValueError, match="digest|reading"):
        s.measure(0, obs, measured, row, combined)


def test_primary_sign_fallback_and_counts():
    obs, _, prev, picks, combined, row, extra = fixture()
    old = [dict(row, id=i) for i in range(N)]
    added = [dict(extra, id=i) for i in range(N)]
    scores = s.grade(old, added, [obs] * N, set(), prev, picks)
    primary = scores["primary"]
    assert primary["seeds"] == [15, 5, -5] and primary["gain"] == 5
    assert primary["wins"] == 2 * N and primary["losses"] == N
    assert primary["request_wins"] == N and primary["same"] == 0
    assert primary["total_units"] == primary["denominator"] * 5
    assert primary["omitted"] == [5] * 4
    assert scores["modes"]["informed"]["paired"]["reply"]["league"]["changed"] is None
    methods = scores["modes"]["plain"]["methods"]
    assert methods["reply"]["helped_by_seed"] == [N, N, 0]
    assert methods["reply"]["best"] == N and methods["reply"]["harmful"] == N
    assert methods["reply"]["fraction"] == 0.5 and methods["reply"]["final"] == 90
    assert methods["floor"]["gain"] == 5 and methods["reply"]["gain"] == 10
    assert scores["added"] == 2 * N
    assert scores["modes"]["plain"]["paired"]["floor"]["direct"]["same"] == 3 * N


def test_delete_both_radii_and_avoid_overflow():
    gain = np.zeros((3, N), np.int64)
    values = dict(a=gain, b=gain.copy())
    choices = dict(a=gain.copy(), b=gain.copy())
    possible = np.full(N, 36_000_000 * s.COST, np.int64)

    def compare():
        return s.compare("a", "b", choices, values, possible)

    assert compare()["either_improved"] is None
    gain[:, :120] = s.COST
    gain[:, 480:600] = 3 * s.COST
    with pytest.raises(ValueError, match="Same trial"):
        compare()
    choices["a"][:] = 1
    assert compare()["omitted"] == pytest.approx([0, 2 / 3, 2 / 3, 2 / 3])
    assert compare()["radius"] == [0.25, 0.75]
    assert compare()["direction"] == [2, 0, 0, 0]
    gain[:] = possible
    assert compare()["total_units"] == 36_000_000 * s.COST * N * 3
    gain[0, 0] += 1
    with pytest.raises(ValueError, match="bounds"):
        compare()


def test_published_measurements():
    pytest.importorskip("torch")
    p = importlib.import_module("nanollm.workshop.reply_results")
    if not p.OUT.exists():
        pytest.skip("Need the final submissions and complete grid")
    note = p.b.sweep.verify_file(p.OUT, p.digest(p.OUT))
    assert note["choices"] == p.digest(p.players.PICKS) and note["earlier"] == p.digest(p.prior.OUT)
    assert note["raw"] == p.digest(p.DETAIL)
    p.reconcile(note["results"], p.b.sweep.verify_file(p.prior.OUT, note["earlier"]))
    assert len(p.stored()) == N
