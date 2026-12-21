"""The label guide must count intersections on observations and keep audit frames separate."""

import importlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pytest

from atompile.fetch import digest
from atompile.stream import SCHEMA


@pytest.fixture
def labels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("label_inventory")


def example(i):
    n = i % 4 + 1
    force = bool(i & 2)
    return dict(
        source="test",
        n_atoms=n,
        atomic_numbers=([6], [6, 1], [1, 7, 6], [1, 7, 1, 14])[n - 1],
        pbc=[k < n - 1 for k in range(3)],
        energy_ev=0 if i & 1 else None,
        forces_ev_a=[[0.0] * 3] * n if force else None,
        charges_e=[0.0] * n if i & 8 else None,
        stress_native=[[0.0] * 3] * 3 if i & 4 else None,
        force_origin="frame" if force else None,
        first=True,
        first_within_source=True,
        composition_split="train",
        method="PBE",
        software="example",
        stress_convention="native",
    )


def test_all_intersections_and_resume(labels, tmp_path):
    records = [example(i) for i in range(16)] * 2
    b = pa.RecordBatch.from_pylist(records, schema=SCHEMA)
    counted = {}
    for part in (b.slice(0, 8), b.slice(8, 12), b.slice(20)):
        for row in labels.cells(part, "train"):
            labels.merge(counted, row)
    single = list(labels.cells(b, "train"))
    assert len(single) == len(counted) == 16

    def order(v):
        return v["labels"]

    assert sorted(counted.values(), key=order) == sorted(single, key=order)
    assert set(r["labels"] for r in single) == set(labels.MASKS)
    for r in single:
        assert r["frames"] == r["first"] == 2
        assert r["sites"] == 2 * (r["periodic_axes"] + 1)
        assert r["chemistry"] == labels.COMPOSITION[r["periodic_axes"]]
        assert (r["stress_convention"] == "native") == ("S" in r["labels"])
    file = tmp_path / "labels.csv"
    labels.save(file, single)
    assert labels.read(file) == single
    assert sum(r["frames"] for r in single if "E" in r["labels"] and "F" in r["labels"]) == 8
    assert sum(r["frames"] for r in single if r["labels"] == "EF") == 2
    with pytest.raises(ValueError, match="composition"):
        list(labels.cells(b, "test"))


@pytest.mark.parametrize(
    "bad,reason",
    [
        (dict(energy_ev=float("nan")), "Nonfinite"),
        (dict(force_origin=None), "aligned"),
        (dict(charges_e=[0.0]), "Incomplete"),
        (dict(force_discrepancy=True), "alignment"),
        (dict(forces_ev_a=[[1, 2, 3]]), "Incomplete"),
        (dict(stress_native=[[1, 2, 3]]), "Incomplete"),
        (dict(n_atoms=8), "complete"),
    ],
)
def test_reject_malformed_group(labels, bad, reason):
    b = pa.RecordBatch.from_pylist([dict(example(15), **bad)], schema=SCHEMA)
    with pytest.raises(ValueError, match=reason):
        list(labels.cells(b, "train"))


def test_reconstruct_source_split_and_element_margins(labels):
    folder = Path("reports")
    path = folder / labels.TABLE
    rows = labels.read(path)
    report = json.loads((folder / "label-coverage.json").read_bytes())
    assert report == dict(**labels.inventory(rows, report["snapshot"], folder), sha256=digest(path))
    assert sum(r["frames"] for r in rows) == 36_028_913
    assert sum(r["sites"] for r in rows if "F" in r["labels"]) == 982_292_038
    assert len({r["source"] for r in rows}) == 60
    totals = Counter()
    for r in rows:
        if r["chemistry"] in ("C", "CH") and "F" in r["labels"]:
            totals[r["split"]] += r["frames"]
    assert sum(totals.values()) == 2_073_047
    with pytest.raises(ValueError, match="repeated"):
        labels.inventory(rows + [rows[0]], report["snapshot"], folder)
    with pytest.raises(ValueError, match="Different raw"):
        labels.inventory(rows[1:], report["snapshot"], folder)
