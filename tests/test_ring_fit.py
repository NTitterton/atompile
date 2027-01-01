"""Compare integer backfitting against the full sum of the other fifteen tables."""

import itertools
import json

import numpy as np
import pytest

from atompile import ring_fit as f


def test_start_definition_and_seam():
    data = np.zeros((2, 16, 8), bool)
    data[0, :, :] = True
    data[1, 4, [2, 3, 4, 6]] = True
    assert f.counts(data).tolist() == [[96, 32], [3, 1]]
    with pytest.raises(ValueError):
        f.counts(data.reshape(2, 128))
    words = ["0123012301230123", "3102100323020002", "3" * 16, "0" * 16]
    got = f.keys(words)
    for w, v in zip(words, got.T, strict=True):
        assert list(v) == [int((w + w)[i : i + 3], 4) for i in range(16)]
    assert f.nearest(np.arange(-6, 7), 4).tolist() == [-2, -1, -1, -1, -1, 0, 0, 0, 1, 1, 1, 1, 2]


def test_independent_fit():
    words = ["".join(p) + "310321211020" for p in itertools.product("013", repeat=4)]
    x = f.keys(words)
    y = np.array([[(i * 35) % 97, (i * 13) % 33] for i in range(len(words))], np.int64)
    model = f.fit(x, y)

    def round_away(a, b):
        return (1 if a >= 0 else -1) * ((2 * abs(a) + b) // (2 * b))

    for j, key in enumerate(f.PARTS):
        truth = [int(n) * f.SCALE for n in y[:, j]]
        mean = round_away(sum(truth), len(truth))
        assert model["mean"][j] == mean
        tables = [[0] * 64 for _ in range(16)]
        for sweep in range(4):
            for i in range(16)[:: 1 - 2 * (sweep % 2)]:
                totals = [0] * 64
                counts = [32] * 64
                for w, v in zip(words, truth, strict=True):
                    codes = [int((w + w)[k : k + 3], 4) for k in range(16)]
                    estimate = sum(table[codes[k]] for k, table in enumerate(tables) if k != i)
                    totals[codes[i]] += v - mean - estimate
                    counts[codes[i]] += 1
                tables[i] = [round_away(a, b) for a, b in zip(totals, counts, strict=True)]
        assert model["tables"][key] == tables
    for ratio in (4, 5, 6, 8, 16):
        rule = f.weighted(model, ratio)
        for w, k in zip(words, x.T, strict=True):
            a, b = (sum(model["tables"][name][i][v] for i, v in enumerate(k)) for name in f.PARTS)
            assert rule.score(w) == 4 * a + ratio * b
    with pytest.raises(ValueError):
        f.weighted(model, 0)
    with pytest.raises(ValueError):
        f.fit(x.astype(int), y)
    y[-1, 1] = 33
    with pytest.raises(ValueError):
        f.fit(x, y)


def test_published_predictor():
    cfg = f.settings()
    if not f.FIT.exists():
        pytest.skip("Awaiting predictor")
    receipt = json.loads(f.FIT.read_bytes())
    assert f.describe(*f.bank(cfg)) == receipt
    assert receipt["maximum"] == 118
    assert receipt["best_cold"] == 24
    assert len(receipt["leaders"]) == 7
    assert receipt["donor"] == "1212010132331220"
    assert [i for i, n in enumerate(receipt["both_cold"]) if not n] == [3, 6, 9]
