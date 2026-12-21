"""Replay reviewed question and frame selections from the small tracked tables."""

import csv
import gzip
import importlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest

from atompile.fetch import digest
from atompile.proximity import PairReview
from atompile.records import SYMBOLS

REPORTS = Path("reports")


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("element_pairs")


def test_pair_lookup(report):
    keys = report.count(report.records(), "C", "H", 2)
    tally = list(report.display(keys, "train"))[-1]
    assert tally["frames"] == 17802068 and tally["force"] == 12650802
    assert tally["first"] == 17530420
    probe = [["fit", "fitting", "H", "C", 19, 2, 5, 2, *([0] * 28)]]
    assert report.count(probe, "H", "C", 0.5, "fit") == {"fitting": {"eligible": 28, "frames": 19}}
    assert report.count(probe, "C", "H", 1.0, "fit") == {"fitting": {"eligible": 28, "frames": 21}}
    assert not report.count(probe, "C", "H", 1.0, "all")


def test_closest_bin_matches_the_separate_ase_count(report):
    meta = json.loads((REPORTS / "close-pairs.json").read_bytes())
    separate = Counter()
    flags = set()
    with gzip.open(REPORTS / "close-pairs.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            a, b = sorted([r["a"], r["b"]], key=SYMBOLS.index)
            assert 0 <= float(r["angstrom"]) <= 0.5
            identifier = r["lock_id"], r["frame_row"], a, b
            if identifier not in flags:
                separate[r["split"], r["source"], a, b] += 1
                flags.add(identifier)
    direct = Counter()
    fitted = 0
    for role, s, a, b, n, *_ in report.records():
        if role == "fit":
            fitted += int(n)
        elif int(n):
            direct[role, s, a, b] += int(n)
    assert separate == direct
    assert sum(direct.values()) == meta["element_pair_frames"] == 1395
    assert fitted == 22


def test_question_exclusion_and_snapshots():
    meta = json.loads((REPORTS / "close-pairs.json").read_bytes())
    flag = PairReview(SimpleNamespace(sha256=meta["parent"]), REPORTS)
    with pytest.raises(ValueError, match="No close-pair"):
        PairReview(SimpleNamespace(sha256="a" * 64), REPORTS)
    with gzip.open(REPORTS / "close-questions.csv.gz", "rt", newline="") as f:
        q = next(row for row in csv.DictReader(f) if row["config"] == "force_local")
    ids = pa.record_batch({"id": ["a" * 64, q["id"], "b" * 64]})
    assert flag.flags(ids, "force_local").to_pylist() == [False, True, False]
    assert flag.exclude(ids, "force_frames")["id"].to_pylist() == ["a" * 64, "b" * 64]
    with pytest.raises(ValueError, match="Include"):
        flag.exclude(ids, "frames")
    with pytest.raises(ValueError, match="not included"):
        flag.exclude(ids, "tasks")
    coordinates = pa.record_batch({"geometry_sha256": [q["geometry"], "a" * 64]})
    assert flag.exclude(coordinates, "frames")["geometry_sha256"].to_pylist() == ["a" * 64]
    m = PairReview(SimpleNamespace(sha256=meta["matched"]), REPORTS)
    with gzip.open(REPORTS / "close-blocks.csv.gz", "rt", newline="") as f:
        groups = list(csv.DictReader(f))
    assert len(groups) == 296 and sum(int(g["direct"]) for g in groups) == 50
    masked = pa.record_batch({"id": [r["id"] for r in groups] + ["a" * 64]})
    assert m.exclude(masked, "matched_questions")["id"].to_pylist() == ["a" * 64]
    audit = json.loads((REPORTS / "close-audit.json").read_bytes())
    assert audit["input"] == digest(REPORTS / "close-pairs.json")
    assert audit["tables"]["sft"]["science"]["train"] == {
        "input": 2481800,
        "retained": 2481495,
        "excluded": 305,
    }


def test_recover_all_flagged_pairs_at_source_precision():
    root = REPORTS
    summary = json.loads((root / "close-origins.json").read_bytes())
    table = root / "close-pairs.csv.gz"
    assert summary["pair_table"] == digest(table)
    assert summary["parent"] == json.loads((root / "close-pairs.json").read_bytes())["parent"]
    with (
        gzip.open(root / "close-distances.csv.gz", "rt", newline="") as raw,
        gzip.open(table, "rt", newline="") as f,
    ):
        seen = []
        files = {}
        for combined, ref in zip(csv.DictReader(raw), csv.DictReader(f), strict=True):
            key = combined["source"] + "/" + combined["object"]
            checksum = combined.pop("object_sha256")
            assert (
                files.setdefault(key, checksum) == checksum and len(bytes.fromhex(checksum)) == 32
            )
            d = float(combined.pop("upstream_angstrom"))
            p = float(combined.pop("upstream_max_force_ev_a"))
            assert ref == combined
            assert p == pytest.approx(float(ref["max_force_ev_a"]), rel=2e-6, abs=1e-6)
            assert 0 < d <= 0.5
            seen.append((d, p, abs(d - float(ref["angstrom"])), key, ref["source_row"]))
    totals = summary["total"]
    assert len(files) == summary["objects"] == 535
    assert len(summary["by_source"]) == 18
    assert summary["bytes"] == 594856820057
    assert len(seen) == totals["pairs"] == 1790
    assert len({r[3:] for r in seen}) == totals["frames"] == 1365
    assert totals["above_half"] == 0 and not summary["crossed"]
    assert max(r[1] for r in seen) == totals["maximum_force"]
    assert min(r[0] for r in seen) == totals["minimum"]
    assert max(r[2] for r in seen) == totals["largest_change"] < 1.3e-5
