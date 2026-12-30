"""A tied estimate stays deterministic and cannot be reranked with future force data."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atompile import trim_exchange as t


def test_rules():
    cfg = json.loads(Path("configs/trim-exchange.json").read_bytes())
    source = json.loads(Path("reports/trim-service-plan.json").read_bytes())
    t.check_rules(cfg, source)
    assert t.MASSES[0] < t.trim.LIMITS["matched"] and t.MASSES[1] < t.trim.LIMITS["small"]
    for key, value in (
        ("methods", []),
        ("parents", list(reversed(t.PARENTS))),
        ("directions", 7),
        ("excluded_training", 128),
        ("profile", 975),
    ):
        with pytest.raises(ValueError):
            t.check_rules({**cfg, key: value}, source)
    source["drawings"][t.PARENTS[0]]["removed"].pop()
    with pytest.raises(ValueError):
        t.check_rules(cfg, source)


def example(name):
    parent = "3" * 64
    c = [
        [-1, [1, 3], 0, 261, 12, 300],
        [-1, [1, 5], 0, 261, 12, 1500],
        [1, [7, 8], 30, 255, 42, 1800],
    ]
    chains = sorted(c, key=lambda item: t.game.order(parent, *item[:2]))
    pairs = [[chains.index(a), chains.index(c[2])] for a in c[:2]]
    row = dict(id=name, parent=parent, chains=chains, pairs=pairs, screen="++")
    children = [
        dict(carbon_sha256=str(i) * 64, k_A2=None if i == 0 else [240.0] * 4) for i in range(2)
    ]
    return dict(row=row, children=children)


def board():
    cases = {n: example(n) for n in t.PARENTS}
    rows = [v["row"] for v in cases.values()]
    panel = t.task.catalog(rows)
    n = len(panel.labels)
    scores = {k: np.zeros((n, w), dtype="f") for k, w in t.q.READS.items()}
    second = panel.index[0, rows[0]["pairs"][1][0]]
    for seed in t.SEEDS[:2]:
        scores[f"guided-league-{seed}"][second, 0] = 10.0
    calibration = json.loads(Path("reports/service-loads-plan.json").read_bytes())["calibration"]
    return dict(cases=cases), rows, t.q.encode(scores, n), calibration


def test_votes_controls_and_missing_springs():
    plan, rows, raw, refs = board()
    meta = t.endpoints(rows, raw)
    prior = deepcopy(meta)
    out = t.picks(plan, meta, refs)
    for name, item in out.items():
        assert meta["votes"][name]["guided-league"]["nominations"] == [1, 1, 0]
        assert item["moves"] == {
            "guided-league": 1,
            "guided-direct": 0,
            "prior": 0,
            "estimate": 0,
            "spring": 1,
        }
        assert item["net_ppm"] == [1500, 300] and item["unique"] == [0, 1]
        assert item["forecast_mdeg"][0] is None
        plan["cases"][name]["children"][1]["k_A2"] = None
    assert all(x["moves"]["spring"] == 0 for x in t.picks(plan, meta, refs).values())
    assert t.endpoints(rows, raw) == meta == prior
    raw["guided-direct-2731503"].pop()
    with pytest.raises(ValueError):
        t.endpoints(rows, raw)
