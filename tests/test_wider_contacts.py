"""Cross-check triangle coverage, frame addresses and neighbor visibility."""

import importlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile import stream


@pytest.fixture
def search(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("contact_context")


def batch(rows):
    names = ["atomic_numbers", "positions_angstrom", "pbc", "cell_angstrom"]
    return pa.RecordBatch.from_pylist(
        rows, schema=pa.schema([stream.SCHEMA.field(s) for s in names])
    )


def molecule(z, xy, *, lattice=None):
    return dict(
        atomic_numbers=z,
        positions_angstrom=xy,
        pbc=[lattice is not None, False, False],
        cell_angstrom=lattice,
    )


def test_recover_original_indices_and_carbon_only_ordinals(search):
    w = search.wide
    a = molecule([8, 1], [[0, 0, 0], [1, 0, 0]])
    b = molecule([6], [[0, 0, 0]])
    c = molecule(
        [7, 6, 8, 1, 6, 6], [[0, 8, 0], [1, 0, 0], [0, 0, 1], [0, 0, 0], [-1, 0, 0], [0, 2, 0]]
    )
    d = molecule([6, 1], [[0, 0, 0], [1, 0, 0]])
    e = molecule([1, 8, 6], [[0, 0, 0], [0, 0, 1], [1, 0, 0]], lattice=np.diag([2, 8, 8]).tolist())
    with w.cov.kernel() as scan:
        counts, pure, new = w.reduce_frames(scan, batch([a, b, c, d, e, c]), 2.5)
        assert counts == dict(
            frames=6,
            sites=20,
            hydrogen=5,
            without_carbon=1,
            carbon_frames=2,
            carbon_h=1,
            mixed_frames=3,
            mixed_h=3,
        )
        assert pure.tolist() == [[1, 1, 0, 0, 0, 0, -1, 0, 0, 0, 1_000_000, -1, -1, -1]]
        assert new.tolist() == [
            [i, 3, 1, 0, 0, 0, 4, 0, 0, 0, 1_000_000, 1_000_000, 2_000_000, 2_000_000]
            if i != 4
            else [4, 0, 2, -1, 0, 0, 2, 0, 0, 0, 1_000_000, 1_000_000, 2_000_000, -1]
            for i in (2, 4, 5)
        ]
        counts, pure, new = w.reduce_frames(scan, batch([a, b]), 2.5)
        assert counts["without_carbon"] == counts["carbon_frames"] == 1
        assert pure.shape == new.shape == (0, 14)


@pytest.mark.parametrize("r,shown,empty", [(1.2, 0, 0), (4.9, 1, 0), (5.1, 1, 1)])
def test_nearest_other_element_and_prompt_window(search, r, shown, empty):
    w = search.wide
    d = search.load(search.sites.CENSUS)
    refs, cfg = d["references"], d["settings"]
    ref = refs["h15558-2-damped"]
    pts = np.loadtxt(w.cov.TARGETS / "h15558-2-damped.xyz", skiprows=2, usecols=(1, 2, 3))
    pts -= pts[ref["center"]].copy()
    a, b = pts[ref["carbons"]]
    xy = [[0, 0, r], a, [0, 0, 0], b] + [[0, y, 0] for y in (2, 2.4, 2.8, 3.2, 3.6, 4.0)]
    mol = molecule([8, 6, 1, 6] + 6 * [1], np.array(xy).tolist())
    with w.cov.kernel() as scan:
        counts, _, new = w.reduce_frames(scan, batch([mol]), 2.5)
    selected, errors = w.matches(new, refs, cfg, counts)
    assert selected[0, 1] == 2 and errors[0, 0] == 0
    hit = dict(
        zip(
            w.HEADER[6:] + list(refs), [*selected[0, 1:].tolist(), *errors[0].tolist()], strict=True
        )
    )
    keys = dict(source="ani2x", frame_row=11, lock_id="abc", geometry_sha256="abc")
    hit.update(keys, ordinal=0, split="train")
    frame = dict(
        mol,
        **keys,
        force_origin="ani_reference",
        in_audit=False,
        composition_split="train",
        forces_ev_a=[(-b).tolist()] * 10,
    )
    info = search.context(hit, frame, refs, 50_000)
    assert info["valid_axes"] and info["carbons_shown"] and info["outward_ev_a"] > 0
    stats = search.summary([dict(hit, **info)])
    assert (stats["visible_ch_only"], stats["nothing_else_within_5"]) == (shown, empty)
    assert stats["nearest_other"] == {"none" if empty else "O": 1}
    assert info["preparation"] == "damped"
    with pytest.raises(ValueError, match="force source"):
        search.context(hit, dict(frame, force_origin="frame"), refs, 50_000)
    with pytest.raises(ValueError, match="assignment"):
        search.context(hit, dict(frame, composition_split="validation"), refs, 50_000)
    with pytest.raises(ValueError, match="triangle"):
        search.context(dict(hit, h_c1=0), frame, refs, 50_000)
    assert (
        search.context(dict(hit, split="audit"), dict(frame, in_audit=True), refs, 50_000) == info
    )


def test_all_36_distances_including_neighbor_pairs(search):
    from itertools import permutations

    shells = importlib.import_module("contact_shells")
    refs = shells.references(search.load(search.sites.CENSUS))
    for z, xyz, ids in refs.values():
        assert max(ids) < 32 and len(z) == 8
        order = [6, 2, 0, 4, 7, 1, 3, 5]
        # Pair distances deliberately allow reflections.
        other = xyz[order] * np.array([-1, 1, 1])
        perfect = shells.compare(z, xyz, z[order], other)
        assert perfect["maximum"] == 0 and perfect["radial"] == 0
        assert [order[k] for k in perfect["order"]] == list(range(8))
        wrong = z[order].copy()
        wrong[0] = 8
        assert shells.compare(z, xyz, wrong, other) is None
        other[-1] *= -1
        changed = shells.compare(z, xyz, z[order], other)
        assert changed["maximum"] > 0 and changed["radial"] == 0
    # Brute force all 8! permutations, rejecting element mismatches explicitly.
    x, y = np.random.default_rng(33002).normal(size=(2, 8, 3))
    a = np.asarray([1, 1, 6, 6, 1, 6, 6, 1])
    b = a[::-1]
    c = shells.compare(a, x, b, y)
    ds = shells.matrix(x)
    scores = []
    for p in permutations(range(8)):
        if all(a[i] == b[j] for i, j in enumerate(p)):
            scores.append(int(abs(ds - shells.matrix(y[list(p)])).max()))
    assert len(scores) == 576
    assert min(scores) == c["maximum"]
    assert c["radial"] <= c["maximum"]


def test_mixed_totals_and_source_breakdown(search):
    import csv
    from collections import Counter

    from atompile.fetch import digest

    w = search.wide
    refs = search.load(search.sites.CENSUS)
    census = search.load(w.META)
    report = search.load(Path("reports/wider-contacts.json"))
    p = report["plan"]
    assert p["source"] == digest(Path(w.__file__)) and p["parent"] == census["snapshot"]
    assert p["references"] == refs["references"] and p["carbon"] == digest(search.sites.CENSUS)
    table = Path("reports/wider-contacts.csv")
    assert report["table"] == digest(table)
    with table.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({(r["source"], r["split"], r["preparation"]) for r in rows}) == len(rows)
    total = Counter()
    for s, x in report["splits"].items():
        target = census["splits"][s]
        t = Counter(x["counts"])
        assert t["frames"] == target["totals"]["force_frames"]
        assert t["sites"] == target["totals"]["force_sites"]
        assert (
            t["hydrogen"]
            == target["force_sites"]["H"]
            == t["mixed_h"] + t["carbon_h"] + t["without_carbon"]
        )
        assert t["carbon_h"] == refs["splits"][s]["counts"]["hydrogen"]
        for name in refs["references"]:
            assert t[name + "_020"] <= t[name + "_050"] <= t[name + "_100"] <= t["with_pair"]
        assert t["hits"] == sum(x[k]["sites"] for k in search.KINDS)
        for k in search.KINDS:
            selected = [r for r in rows if r["split"] == s and r["preparation"] == k]
            d = x[k]
            assert len(selected) == len({r["source"] for r in selected})
            assert {r["source"]: int(r["sites"]) for r in selected if int(r["sites"])} == d[
                "sources"
            ]
            assert sum(int(r["mixed_h"]) for r in selected) == t["mixed_h"]
            assert sum(int(r["with_two_carbons"]) for r in selected) == t["with_pair"]
            for key in (
                "sites",
                "frames",
                "valid_axes",
                "carbons_shown",
                "visible_ch_only",
                "nothing_else_within_5",
            ):
                assert d[key] == sum(int(r[key]) for r in selected)
            assert (
                d["nothing_else_within_5"]
                <= d["visible_ch_only"]
                <= d["carbons_shown"]
                <= d["valid_axes"]
                <= d["sites"]
            )
            assert d["valid_axes"] == sum(d["nearest_other"].values())
        total.update(t)
    assert (total["frames"], total["sites"], total["hydrogen"]) == (
        29_805_485,
        982_292_038,
        293_221_731,
    )
    assert total["hits"] == 6584
    assert all(x["preparation"] == "opened" and not x["center"] for x in report["fitting"]["hits"])


def test_neighbor_summary_and_closest_example(search):
    from atompile.fetch import digest

    sh = importlib.import_module("contact_shells")
    report = search.load(Path("reports/contact-shells.json"))
    d = search.load(search.sites.CENSUS)
    mixed = search.load(sh.COVERAGE)
    assert report["triangle_reports"] == [digest(search.sites.CENSUS), digest(sh.COVERAGE)]
    assert report["reader"] == digest(Path(sh.__file__))
    limit = report["tolerance_microangstrom"]
    assert limit == 50000
    for name, (z, delta, indices) in sh.references(d).items():
        r = report["reference"][name]
        assert max(indices) < 32
        assert r["indices"] == indices.tolist() and r["numbers"] == z.tolist()
        assert r["distances"] == sh.matrix(delta)[sh.TRIANGLE].tolist()
        for k, row in report["groups"].items():
            stats = row[name]
            best = stats["best"]
            c = stats["counts"]
            assert (
                c["triangle"]
                >= c["complete"]
                >= c["composition"]
                >= c["radial"]
                >= c["all_distances"]
            )
            target = 0
            if k != "mixed":
                target += d["splits"]["train"]["counts"][name + "_050"]
            if k != "carbon":
                target += mixed["splits"]["train"]["counts"][name + "_050"]
            assert c["triangle"] == target
            assert c["radial"] == 0 and best["maximum"] > limit
            assert sorted(best["order"]) == list(range(8))
            edges = best["distances"]
            errors = np.abs(np.array(r["distances"]) - edges)
            assert len(edges) == 36 and max(errors) == best["maximum"]
            assert best["radial"] == max(
                abs(x - y)
                for a in (1, 6)
                for x, y in zip(
                    *[
                        sorted(vec[i] for i in np.flatnonzero(z == a))
                        for vec in [edges, r["distances"]]
                    ],
                    strict=True,
                )
            )
        combined = report["groups"]["combined"][name]
        assert combined["best"]["maximum"] == min(
            report["groups"][part][name]["best"]["maximum"] for part in ("carbon", "mixed")
        )
