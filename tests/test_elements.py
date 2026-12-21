"""Reconcile stored atomic numbers, force labels, fitted geometries and display counts."""

import csv
import importlib
import json
from pathlib import Path

import pyarrow as pa
import pytest

from atompile.fetch import digest
from atompile.records import SYMBOLS


@pytest.fixture
def counts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("elements")


def batch():
    return pa.record_batch(
        dict(
            atomic_numbers=[[6, 6], [6, 1, 1], [6, 7], [1, 1], [6, 8], [14, 32], [26]],
            n_atoms=[2, 3, 2, 2, 2, 2, 1],
            first=[True, False, True, True, False, True, True],
            force_origin=["frame", None, None, None, "frame", "frame", None],
            forces_ev_a=[
                [[0.1, 0.2, 0.3]] * 2,
                None,
                [],
                [],
                [[1.0, 2.0, 3.0]] * 2,
                [[0.1, 0.2, 0.3]] * 2,
                None,
            ],
            pbc=[[True] * 3, [False] * 3, [True, False, True], [False, True, False]]
            + [[False] * 3] * 3,
            source=["fixture"] * 7,
        )
    )


def test_mixture_and_labels(counts):
    b = batch()
    x = counts.Scope()
    x.update(b)
    r = x.summary()
    assert r["totals"] == dict(frames=7, sites=14, force_frames=3, force_sites=6)
    assert r["sites"]["C"] == 5 and r["frames"]["C"] == 4 and r["distinct"]["C"] == 2
    assert r["force_sites"] == dict(C=3, O=1, Si=1, Ge=1)
    assert [v["frames"] for v in r["by_composition"].values()] == [1, 1, 3, 1, 1]
    assert r["periodic_axes"] == [4, 1, 1, 1]
    assert r["sizes"]["50"] == 2
    for field, values in (
        ("atomic_numbers", [[0, 1]]),
        ("n_atoms", [1]),
        ("forces_ev_a", [[]]),
        ("pbc", [[True]]),
    ):
        changed = b.slice(0, 1).set_column(b.schema.get_field_index(field), field, pa.array(values))
        with pytest.raises(ValueError):
            counts.Scope().update(changed)


def test_complete_census(counts):
    folder = Path("reports")
    tab = json.loads((folder / "elements.json").read_bytes())
    ref = json.loads((folder / "frame-stream.json").read_bytes())
    fit = json.loads((folder / "science-sources.json").read_bytes())["fitting"]
    assert tab["snapshot"] == ref["snapshot"]
    assert tab["csv"] == digest(folder / "elements.csv")
    assert tab["fit"]["geometries"] == fit["distinct_geometries"]
    assert tab["fit"]["sites"] == fit["sites_in_distinct_geometries"]
    with (folder / "elements.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["Z"] for r in rows}) == tab["all"]["elements"]
    for r in rows:
        element = r["element"]
        assert SYMBOLS[int(r["Z"])] == element
        assert int(r["frames"]) == sum(int(r[k + "_frames"]) for k in counts.SPLITS)
        assert (
            0
            <= int(r["fit_geometries"])
            <= int(r["geometries"])
            <= int(r["frames"])
            <= int(r["sites"])
        )
        assert 0 <= int(r["sites_with_forces"]) <= int(r["sites"])
        assert int(r["fit_geometries"]) == tab["fit"]["frames"].get(element, 0)
        for key, field in (
            ("sites", "sites"),
            ("force_sites", "sites_with_forces"),
            ("frames", "frames"),
            ("distinct", "geometries"),
        ):
            assert int(r[field]) == tab["all"][key].get(element, 0)
            assert int(r[field]) == sum(
                tab["splits"][s][key].get(element, 0) for s in counts.SPLITS
            )
    data = json.loads((folder / "carbon-audit.json").read_bytes())
    for label in ("all", *counts.SPLITS):
        group = tab["all"] if label == "all" else tab["splits"][label]
        actual = group["totals"]
        frames = ref if label == "all" else ref["splits"][label]
        assert actual["frames"] == frames["totals"]["frames"] == sum(group["periodic_axes"])
        assert actual["sites"] == frames["totals"]["atoms"] == sum(group["sites"].values())
        assert actual["force_frames"] == frames["totals"]["forces"]
        assert actual["force_sites"] == sum(group["force_sites"].values())
        for field, value in actual.items():
            assert sum(row[field] for row in group["by_composition"].values()) == value
        carbon = data if label == "all" else data["splits"][label]
        for column, key in (("force_frames", "retained"), ("force_sites", "sites")):
            assert sum(group["by_composition"][k][column] for k in ("C", "C_and_H")) == carbon[key]
    view = importlib.import_module("element_view")
    assert view.render(folder, folder / "frame-stream.json") == view.TEMPLATE.read_text()
