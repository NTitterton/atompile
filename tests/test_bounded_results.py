"""Test family weights, nonlinearity, unresolved children, two grids and sealed grading."""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atompile import bounded_results as g
from atompile.fetch import digest


def fixture():
    rows = []
    parent = "a" * 64
    for name in g.b.FAMILIES:
        for i in range(32):
            items = [[-1, [2 * j, 2 * j + 1], 85, 255, 10, j] for j in range(20)]
            items.append([1, [100, 101], 165, 280, 13, 4_000_000_000 if i == 0 else 500])
            chains = sorted(items, key=lambda e: g.b.t.order(parent, *e[:2]))
            pairs = [[chains.index(item), chains.index(items[-1])] for item in items[:-1]]
            rows.append(
                dict(
                    id=f"{name}.{i:03d}", parent=parent, chains=chains, pairs=pairs, screen="+" * 20
                )
            )
    logits = {k: [0] * 96 for k in g.choices.DESIGNERS}
    proposals = {method: dict(designers=deepcopy(logits)) for method in g.choices.WAYS}
    for i, seed in enumerate(g.b.SEEDS):
        proposals["unshared"]["designers"][f"bounded-league-{seed}"] = [i + 1] * 96
    receipt = dict(ids=[r["id"] for r in rows], estimate=[0] * 96, answers=proposals)
    gains = np.zeros((96, 20, 16), dtype=np.int64)
    gains[:32, 1:4] = 2000
    gains[32:64, 1:4, :8] = -2000
    gains[64:, 1] = g.t.FAILED
    return rows, gains, receipt


def test_groups():
    rows, data, receipt = fixture()
    report, ledger = g.analyze(rows, data, receipt)
    primary = report["primary"]
    assert primary["drawings"] == 96 and primary["mean"] == pytest.approx(-1 / 9)
    assert primary["improved"] == 32 and primary["worse"] == 64
    assert primary["seeds"][str(g.b.SEEDS[0])] == pytest.approx(-1 / 3)
    assert report["results"]["original"]["shared"]["all"]["limited_vs_prior"]["tied"] == 96
    assert report["results"]["shifted"]["unshared"]["all"]["limited_vs_prior"][
        "mean"
    ] == pytest.approx(1 / 18)
    assert len(report["large"]["over"]) == 3
    all_wheels = report["results"]["original"]["unshared"]["all"]
    assert all_wheels["none"] == 64 and all_wheels["players"]["best"]["passes"] == 32
    assert all_wheels["players"]["uniform"]["pass_rate"] == pytest.approx(1 / 20)
    assert all_wheels["players"]["bounded-league"]["unresolved"] == 32
    assert all_wheels["changes"]["bounded-league_vs_post-league"]["changed"] == 288
    assert ledger["original"]["decisions"]["unshared"]["changes"][32]["delta"] == -0.5
    assert g.b.t.canonical(report)
    receipt["estimate"][2] = 3
    with pytest.raises(ValueError):
        g.analyze(rows, data, receipt)


def test_exact_ties():
    d = g.contrast(0, [2000, 0, -2000])
    assert not d["better"] and not d["worse"] and d["delta"] == 0
    assert g.contrast(1, [1, 1, 1])["delta"] == 0
    for q in ([0, 0], [0, g.t.FAILED - 1, 1], [100, 0, True]):
        with pytest.raises(ValueError):
            g.contrast(0, q)


def test_report():
    f = Path("reports/bounded-chains.json")
    if not f.exists():
        pytest.skip("Before fresh gears are scored")
    from nanollm.workshop import bounded_players as p
    from nanollm.workshop import new_loads as loads

    data = json.loads(f.read_bytes())
    note, rows, _, _ = p.locked(data["picks"])
    results, detail = g.analyze(
        rows, loads.measured(data["plan"], data["picks"], data["loads"]), note
    )
    path = f.with_suffix(".json.gz")
    assert data["engine"] == digest(Path(g.__file__)) and data["detail"] == digest(path)
    assert detail == json.loads(gzip.decompress(path.read_bytes()))
    for k, v in results.items():
        assert v == data[k]
