"""Check the periodic carbon census, contact-site joins and original split boundaries."""

import csv
import importlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("contact_sites")


def test_two_images_ties_and_missing_neighbors(check):
    cov = check.coverage
    with cov.kernel() as scan:

        def find(pos, z=None, box=None, pbc=(0, 0, 0)):
            return cov.search(
                scan,
                np.array([len(pos)]),
                np.asarray(z if z is not None else [1] + [6] * (len(pos) - 1)),
                np.asarray(pos),
                np.asarray([pbc]),
                np.asarray([np.zeros((3, 3)) if box is None else box]),
                2.5,
            )

        actual = find([[0, 0, 0], [1, 0, 0]], box=np.diag([2, 8, 8]), pbc=(1, 0, 0))
        assert actual.tolist() == [
            [0, 0, 1, -1, 0, 0, 1, 0, 0, 0, 1_000_000, 1_000_000, 2_000_000, -1]
        ]
        assert find([[0, 0, 0], [1, 0, 0]])[0, 10:].tolist() == [1_000_000, -1, -1, -1]
        assert find([[0, 0, 0], [1, 0, 0]], z=[6, 6]).shape == (0, 14)
        c = find([[0, 0, 0], [1.0000003, 0, 0], [0, 1, 0], [0, -1, 0]])[0]
        assert c[[2, 6, 10, 11, 12, 13]].tolist() == [
            1,
            2,
            1_000_000,
            1_000_000,
            1_414_214,
            1_000_000,
        ]
        assert find([[0, 0, 0], [2.5, 0, 0], [2.501, 0, 0]])[0, 10:].tolist() == [
            2_500_000,
            -1,
            -1,
            -1,
        ]
        with pytest.raises(ValueError, match="arrays"):
            find([[0, 0, 0], [1, 0, 0]], z=[1, 8])
        with pytest.raises(ValueError, match="arrays"):
            find([[0, 0, 0], [np.nan, 0, 0]])
        with pytest.raises(ValueError, match="search failed"):
            find([[0, 0, 0], [1, 0, 0]], pbc=(1, 1, 1))


def test_ase_agreement_in_skew_cells(check):
    pytest.importorskip("ase")
    cov = check.coverage
    rng = np.random.default_rng(4517)
    with cov.kernel() as scan:
        for pbc in ((0, 0, 0), (1, 0, 1), (1, 1, 1)):
            for sense in (-1, 1):
                cell = np.array([[3.2, 0, 0], [1.85, 2.20, 0], [-1, 0.8, 3.4 * sense]])
                pos = rng.uniform(-2, 3, (16, 3)) @ cell
                numbers = np.array([1] * 5 + [6] * 11)
                measured = cov.search(
                    scan, np.array([16]), numbers, pos, np.asarray([pbc]), cell[None, :, :], 2.5
                )
                expected = check.reference(numbers, pos, pbc, cell, 2.5)
                assert np.array_equal(measured[:, 1:], expected)


def test_reference_and_census(check):
    cov = check.coverage
    data = json.loads(check.CENSUS.read_bytes())
    cfg = json.loads(cov.CFG.read_bytes())
    assert cfg == data["settings"] and data["kernel"] == digest(cov.SOURCE)
    assert data["reader"] == digest(Path(cov.__file__))
    assert cov.targets(cfg) == data["references"]
    assert cov.table(data) == Path("reports/contact-coverage.csv").read_text()
    totals = Counter()
    for split, stats in data["splits"].items():
        rows = stats["groups"]
        counts = sum((Counter(g["counts"]) for g in rows.values()), Counter())
        original = cov.load_carbon()[split]
        assert dict(counts) == stats["counts"]
        assert counts["hydrogen"] == original["atoms"] - original["carbon"]
        assert counts["frames"] == original["frames"]
        assert counts["short_pair"] <= counts["two_carbon"] <= counts["hydrogen"]
        for k in data["references"]:
            assert counts[k + "_020"] <= counts[k + "_050"] <= counts[k + "_100"]
        for name, bucket in rows.items():
            assert bool(bucket["counts"].get("hydrogen")) == (name in stats["examples"])
            for key, best in bucket["best"].items():
                q = best["record"]
                assert best["error"] == max(
                    abs(x - y)
                    for x, y in zip(q[10:13], data["references"][key]["edges"], strict=True)
                )
                for t in (20, 50, 100):
                    assert (best["error"] <= 1000 * t) == bool(bucket["counts"][f"{key}_{t:03d}"])
        totals.update(counts)
    assert totals["hydrogen"] == 41_728_839 and totals["atoms"] == 109_862_867


def test_every_reported_site(check):
    d = json.loads(check.CENSUS.read_bytes())
    p = Path("reports/contact-sites.csv")
    sites = json.loads(Path("reports/contact-sites.json").read_bytes())
    assert sites["sites"] == digest(p) and sites["census"] == digest(check.CENSUS)
    with p.open(newline="") as f:
        rows = [
            {k: v if k in check.FIELDS[:3] else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]
    assert len(rows) == 2896
    assert check.table(rows, d["references"]) == p.read_text()
    for r in rows:
        assert 0 <= r["row"] < d["splits"][r["split"]]["counts"]["frames"]
        assert len(r["geometry_sha256"]) == 64
        assert r["hydrogen"] not in (r["carbon_1"], r["carbon_2"])
        assert r["h_c1"] <= r["h_c2"] <= 2_500_000
        assert r["h_c3"] == -1 or r["h_c3"] >= r["h_c2"]
        assert r["h_c2"] - r["h_c1"] - 1 <= r["c1_c2"] <= r["h_c1"] + r["h_c2"] + 1
        for k, ref in d["references"].items():
            delta = [
                abs(r[col] - edge)
                for col, edge in zip(("h_c1", "h_c2", "c1_c2"), ref["edges"], strict=True)
            ]
            assert max(delta) == r[k]
        assert min(r[k] for k in d["references"]) <= 50_000
    assert check.summarize(rows, d) == sites["summary"]
    train = sites["summary"]["train"]
    assert train["damped"]["sites"] == 57 and train["damped"]["distinct_geometries"] == 56
    assert train["opened"]["sites"] == 2389
    assert len(sites["fitting"]["hits"]) == 2
    assert all(
        h["preparation"] == "opened" and h["task"] == "population" for h in sites["fitting"]["hits"]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        check.summarize([*rows, rows[0]], d)
