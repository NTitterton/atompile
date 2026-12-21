"""Exercise the selected hydrogen site, local force and source checks on a small frame."""

import importlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile import tasks
from atompile.fetch import digest


@pytest.fixture
def package(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("contact_training")


def example():
    z = [1, 6, 6, 1]
    g = tasks.composition(z)
    assert tasks.split_for(g) == "train"
    frame = dict(
        carbon_row=5,
        split="train",
        composition_split="train",
        source="omol25",
        group=g,
        geometry_sha256="abcd",
        in_audit=False,
        method="mock",
        large_residual=False,
        atomic_numbers=z,
        pbc=[True, False, False],
        cell_angstrom=np.diag([8, 11, 12]).tolist(),
        positions_angstrom=[[0, 0, 0], [1, 0, 0], [8, 1.5, 0], [0, 0, 2]],
        force_origin="frame",
        forces_ev_a=[[0, -2.0, 0]] + [[0.0, 0.0, 0.0]] * 3,
    )
    hit = dict(
        row=5,
        hydrogen=0,
        carbon_1=1,
        carbon_2=2,
        i1=0,
        j1=0,
        k1=0,
        i2=-1,
        j2=0,
        k2=0,
        h_c1=1_000_000,
        h_c2=1_500_000,
        c1_c2=1_802_776,
        split="train",
        geometry_sha256="abcd",
        source="omol25",
        **{"example-damped": 0},
    )
    ref = {"example-damped": dict(edges=[1_000_000, 1_500_000, 1_802_776])}
    return frame, hit, ref


def test_generated_hydrogen(package):
    f, h, refs = example()
    site, q = package.make_site(f, h, refs, 50_000)
    assert site["preparation"] == "damped" and site["outward_ev_a"] == 2
    assert q["completion"] == [{"role": "assistant", "content": "D"}]
    assert "C 0 1500 0 1500" in q["prompt"][0]["content"]
    assert site["components_ev_a"] == [0.0, -2.0, 0.0]
    f["forces_ev_a"][0] = [0.99, -1, 0]
    site, q = package.make_site(f, h, refs, 50_000)
    assert site["disposition"] == "ambiguous" and q is None
    f["forces_ev_a"][0] = [0, 0.04, 0]
    assert package.make_site(f, h, refs, 50_000)[0]["disposition"] == "magnitude"
    f["split"] = "test"
    with pytest.raises(ValueError, match="split"):
        package.make_site(f, h, refs, 50_000)
    f["split"] = "train"
    with pytest.raises(ValueError, match="Geometry"):
        package.make_site(f, dict(h, i2=0), refs, 50_000)


def test_check_sparse_table(package):
    pytest.importorskip("ase")
    audit = importlib.import_module("check_contact_training")
    f, h, refs = example()
    site, q = package.make_site(f, h, refs, 50_000)
    assert audit.check_rows([f], [site], [q], [h])["damped"]["D"] == 1
    q["completion"][0]["content"] = "A"
    with pytest.raises(ValueError, match="answer"):
        audit.check_rows([f], [site], [q], [h])


def test_ambiguous_and_duplicate(package):
    f, h, refs = example()
    a = pa.Table.from_pylist([f, dict(f, carbon_row=6)], schema=package.FRAMES)
    cases = [h, dict(h, row=6)]
    d = package.training(a, cases, refs, 50_000)
    assert d["sites"]["disposition"].to_pylist() == ["selected", "duplicate"]
    f2 = dict(f, carbon_row=6, forces_ev_a=[[0, 2.0, 0]] + [[0.0, 0.0, 0.0]] * 3)
    a = pa.Table.from_pylist([f, f2], schema=package.FRAMES)
    d = package.training(a, cases, refs, 50_000)
    assert d["sites"]["disposition"].to_pylist() == ["conflict", "conflict"]
    assert len(d["supervised"]) == 0


def test_checked_training_tables(package):
    d = json.loads(Path("reports/contact-training.json").read_bytes())
    audit = json.loads(Path("reports/contact-training-audit.json").read_bytes())
    settings, hits = package.selected()
    assert audit["parent"] and audit["manifest"] == d["sha256"]
    assert all(r["split"] == "train" for r in hits)
    assert audit["index"] == digest(package.INDEX)
    assert d["rows"]["frames"] == len({r["row"] for r in hits}) == 2445
    assert d["rows"]["sites"] == len(hits) == 2446
    assert d["rows"]["supervised"] == audit["verified"] == 2141
    assert d["all"]["answers"]["D"] == 1378
    assert d["all"]["disposition"] == dict(
        selected=2141, duplicate=57, ambiguous=21, v1_excluded_source=227
    )
    for key, counts in audit["planes"].items():
        assert counts["both_shown"] == counts["sites"] == d[key]["sites"]
        assert counts["positive"] + counts["negative"] == counts["sites"]
        assert {k: counts[k] for k in "ABCDEF"} == d[key]["answers"]
        assert sum(d[key]["answers"].values()) == d[key]["disposition"]["selected"]
    assert audit["planes"]["damped"]["positive"] == 46
    assert settings["settings"]["primary_angstrom"] == 0.05
