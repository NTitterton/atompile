"""Test the new grading code without reading any unsubmitted alternate measurements."""

import gzip
import json

import numpy as np
import pytest

from atompile import neighbor_results as s

m, p, g = s.m, s.panel, s.game


def test_pairing_keeps_drawings_together():
    a = [1, 3, 6, 0, 6, 7, 0]
    b = [1, 5, 5, 0, 4, 4, 5]
    v = s.contrast(a, b)
    assert v["wins"] == 3 and v["ties"] == 2 and v["losses"] == 2
    assert v["total"] == sum(a) - sum(b)
    d = np.array(a) - b
    rng = np.random.default_rng(260102732)
    means = np.sort(d[rng.integers(0, len(d), size=(10000, len(d)))].mean(1))
    assert v["paired95"] == [means[249], means[9749]]
    assert v["omit_one"] == [(sum(d) - max(d)) / 6, (sum(d) - min(d)) / 6]
    assert s.contrast(a, a)["paired95"] == [0, 0]
    assert "paired95" not in s.contrast([5], [1], interval=False)
    for wrong in ([], [4.0] * 7, [False] * 7, [129] * 7, [[0]] * 7):
        with pytest.raises(ValueError):
            s.contrast(a, wrong)
    with pytest.raises(ValueError):
        s.contrast([1], [1])


def outcome(n):
    return g.screen.Outcome(n, 0, "d" * 64)


def test_net_gain_and_fallback_are_separate():
    # Initially 0 and 1 work. 0, 2 and 5 pass after option zero.
    before = outcome(3)
    after = outcome(1 + 4 + 32)
    rows = [before, after, outcome(4), outcome(12)] + [before] * 45
    actions = {k: 1 for k in m.DESIGNERS}
    actions.update(table=2, neighbors=0)
    r = s.entry("0" * 16, rows, actions)
    assert (r["beneficial"], r["unchanged"], r["uniform_gain_sum"], r["uniform_change_sum"]) == (
        1,
        46,
        1,
        0,
    )
    assert r["methods"]["base"]["gain"] == 0 and r["methods"]["base"]["change"] == -1
    assert r["methods"]["best"]["action"] == 0
    assert r["methods"]["neighbors"]["gain"] == 1
    assert r["methods"]["neighbors"]["added"] == 2 and r["methods"]["neighbors"]["lost"] == 1
    assert r["methods"]["table"]["gain"] == 0 and r["methods"]["table"]["added"] == 2
    paired = s.paired([r["methods"]["neighbors"]], [r["methods"]["base"]], interval=False)
    assert paired["fallback"]["mean"] == 1 and paired["committed"]["mean"] == 2
    with pytest.raises(ValueError):
        s.entry("0" * 16, rows[:-1], actions)
    actions["neighbors"] = True
    with pytest.raises(ValueError):
        s.entry("0" * 16, rows, actions)


def test_end_to_end_on_synthetic_outcomes_with_no_preference():
    words, _, table = p.training()
    # A constant mock training result and identical logits enforce a tie on every option.
    estimates = dict(
        rules=p.PIN,
        coefficient_scale=p.model.SCALE,
        weights={
            k: [0] * p.model.design(words[:1], dist).shape[1] for k, dist in p.OFFSETS.items()
        },
    )
    sample = {
        k: np.zeros(
            (s.N, m.old.raw.width(k.partition("-")[2] if k != "base" else k)), dtype=np.float32
        ).tolist()
        for k in m.RAW
    }
    data = {case: sample for case in m.CASES}
    picks, prob = m.propose(words, estimates, table, data)
    note = dict(
        picks=picks, words=g.stamp(words), rules=p.PIN, payload=g.stamp(data), questions=s.N
    )
    start = [[outcome(1)]] * s.N
    changes = [[outcome(258 + 4), outcome(0)] + [outcome(1)] * 46] * s.N
    result, rows = s.evaluate(words, start, changes, note, prob, estimates)
    assert len(s.encode(rows)) < s.DETAIL_LIMIT
    assert result["uniform"]["mean"] == 2 / 48 and result["uniform"]["signed_mean"] == 1 / 48
    assert result["trials"] == 25088 and result["improvable"] == 512
    for case in m.CASES:
        doc = result["cases"][case]
        assert doc["prior"]["free"] == 512 and doc["prior"]["ties"] == 512
        assert doc["methods"]["best"]["gain"] == 1024
        assert doc["methods"]["corrected-league"]["accepted_new"] == 1536
        assert doc["methods"]["neighbors"]["accepted_losses"] == 512
        assert doc["methods"]["corrected-league"]["gain"] == 1024
        assert doc["comparisons"]["corrected-league-minus-neighbors"]["fallback"]["paired95"] == [
            0,
            0,
        ]
    assert result["feedback"]["corrected-league"]["identical"] == 512
    picks["cases"]["observed"]["actions"]["original-league"][4] = 3
    with pytest.raises(ValueError, match="chosen action"):
        s.evaluate(words, start, changes, note, prob, estimates)
    with pytest.raises(ValueError, match="Different choices"):
        m.verify(note, words, estimates, table, data)


def test_archive_change_or_oversize(tmp_path):
    f = tmp_path / "measurements.gz"
    f.write_bytes(gzip.compress(b"[]"))
    pin = s.digest(f)
    assert s.archive(f, pin, 32) == []
    f.write_bytes(gzip.compress(b"[  ]"))
    with pytest.raises(ValueError, match="Changed archive"):
        s.archive(f, pin, 32)
    with pytest.raises(ValueError, match="Noncanonical"):
        s.archive(f, s.digest(f), 32)
    f.write_bytes(gzip.compress(b" " * 1000))
    with pytest.raises(ValueError, match="Oversized"):
        s.archive(f, s.digest(f), 64)


def test_recalculate_results_if_published():
    if not s.OUT.exists():
        pytest.skip("No grading before submissions and simulations")
    doc = json.loads(s.OUT.read_bytes())
    report, body = s.grade(doc["picks"], doc["measurements"])
    assert s.encode(dict(**report, archive=s.digest(s.DETAIL))) == s.OUT.read_bytes()
    assert s.encode(s.archive(s.DETAIL, doc["archive"], s.DETAIL_LIMIT)) == body
