"""Fixed decisions, reassigned decisions, altered reports, and unchanged outcomes."""

from itertools import permutations

import numpy as np
import pytest

from atompile import launch_feedback as f
from scripts.workshop import launch_feedback as cli

g, c, s = f.g, f.c, f.g.screen


def example(x):
    return s.Outcome(x, 0, "1" * 64)


def test_readings():
    rows = [example(1 << i) for i in range(f.N)] + [example(379)] * g.DEMO
    assert f.masks(rows, "next") == [r.passed for r in rows[1 : f.N]] + [1] + [379] * 16
    opposite = f.masks(rows, "opposite")
    assert opposite == [1 << ((i + 64) % 128) for i in range(f.N)] + [379] * 16
    doubled = f.masks([example(x) for x in opposite], "opposite")
    assert doubled == [r.passed for r in rows]
    assert f.masks(rows, "ones") == [s.ALL] * 128 + [379] * 16
    with pytest.raises(ValueError):
        f.masks(rows, "unknown")
    with pytest.raises(ValueError):
        f.masks(rows[:-1], "next")


def test_only_flags():
    panel = cli.io.search.load(cli.io.PLAN)
    points = {i: [example(pow(2, i % 128))] for i in range(g.TRAIN, g.TOTAL)}
    original = [g.prompt(g.draft(panel, i), v[0]) for i, v in points.items()]
    for method in f.MODES:
        new, note = f.texts(panel, points, method)
        assert new[128:] == original[128:]
        assert note["rows_changed"] == 128
        assert note["bits_changed"] == (128 * 127 if method == "ones" else 256)
        for source, changed in zip(original[:128], new[:128], strict=True):
            a, b = source.splitlines(), changed.splitlines()
            assert a[:4] == b[:4] and a[12:] == b[12:]
            for left, right in zip(a[4:12], b[4:12], strict=True):
                assert left[:-16] == right[:-16]
                if method == "opposite":
                    assert right[-16:] == left[-8:] + left[-16:-8]
    points[512].append(example(0))
    with pytest.raises(ValueError, match="alternative"):
        f.texts(panel, points, "ones")


def test_unchanged_controls():
    a = {k: np.zeros((144, c.raw.width(k)), np.float32) for k in c.PLAYERS}
    b = {k: v.copy() for k, v in a.items()}
    b["base"][127, 19] = 2
    f.confirmed(a, b)
    b[c.TESTERS[-1]][128, 7] = 3
    with pytest.raises(ValueError, match="familiar"):
        f.confirmed(a, b)
    del b[c.TESTERS[-1]]
    with pytest.raises(ValueError):
        f.confirmed(a, b)


def test_fixed_policy():
    # Fallback matters. One action loses a start most of the time.
    base = [example(1)] * 49
    data = {i: base.copy() for i in range(g.TRAIN)}
    for i, row in data.items():
        row[3] = example(0 if i % 2 else 15)
        row[5] = row[3]
        row[7] = example(3)
    data[512] = [example(0), example(s.ALL)]
    train = f.training(data)
    assert train["action"] == 2
    assert train["gains"][2] == train["gains"][4] == 768
    assert train["gains"][6] == 512


def test_expectation_including_repeated_action():
    rng = np.random.default_rng(11)
    vals = rng.integers(-128, 129, size=(5, 48))
    idx = np.array([0, 3, 3, 47, 0])
    gain, raw = f.reassigned(vals, idx)
    # Compare against all 120 equally weighted reassignments.
    scored = np.asarray([vals[np.arange(5), list(q)] for q in permutations(idx)])
    assert np.array_equal(24 * gain, np.maximum(scored, 0).sum(axis=0))
    assert np.array_equal(24 * raw, scored.sum(axis=0))
    bad = idx.copy()
    bad[-1] = -1
    with pytest.raises(ValueError):
        f.reassigned(vals, bad)
    with pytest.raises(ValueError):
        f.reassigned(vals, idx[:-1])


def test_seed_grouping_before_fallback_comparison():
    original = {"a": [1] * 144, "b": [2] * 144, "c": [0] * 144}
    changed = {k: [0] * 144 for k in original}
    delta = np.zeros((128, 48), dtype=np.int64)
    delta[:64, :3] = [2, 9, -7]
    delta[64:, :3] = [5, -1, -1]
    result = f.contrast(delta, list(original), original, {"next": changed}, {"constant": 0})
    assert result["decisions"] == 384
    assert result["original"]["mean"] == 16 / 6
    assert result["original"]["mean_raw"] == 7 / 6
    left = result["controls"]["next"]
    assert left["changes"] == 256
    assert left["scores"]["mean"] == 3.5
    assert left["pair"]["better"] == left["pair"]["worse"] == 64
    assert left["pair"]["mean"] == -5 / 6
    assert left["raw_pair"]["worse"] == 128
    assert left["pair"] == result["controls"]["constant"]["pair"]
    assert result["controls"]["mixture"]["pair"]["same"] == 128
    changed["c"][1] = 48
    with pytest.raises(ValueError):
        f.contrast(delta, list(original), original, {"next": changed}, {"constant": 0})


def test_exact_marginal():
    a = {k: [f.MODAL] * 64 + [1] * 64 + [7] * 16 for k in c.SINGLE}
    delta = np.zeros((128, 48), dtype=np.int64)
    delta[:64, 31] = 4
    delta[64:, 1] = 4
    result = f.contrast(delta, ["ensemble"], a, {}, {})
    assert result["original"]["mean"] == 4
    assert result["controls"]["mixture"]["scores"]["mean"] == 2
    assert result["controls"]["mixture"]["pair"]["better"] == 128


def test_protocol():
    assert cli.digest(cli.cfg) == cli.PIN
    original, (_, _, observed), scores = cli.load()
    f.confirmed(scores, scores)
    assert original["picks"]["moves"]["ensemble"][:128].count(31) == 60
    assert sum(f.training(observed)["gains"]) > 0


def test_public_scores():
    if not cli.PICKS.exists():
        pytest.skip("No public interventions yet")
    data = cli.load()
    pin = cli.digest(cli.PICKS)
    record = cli.locked(data, pin)
    assert all(v["changed"]["moves"]["table"] == 0 for v in record["modes"].values())
    if cli.RESULT.exists():
        # Use the smallest supported reserve even when rechecking an existing file.
        before = cli.digest(cli.RESULT)
        cli.grade(data, record, pin, cli.digest(cli.MAIN), 1, True)
        assert cli.digest(cli.RESULT) == before
