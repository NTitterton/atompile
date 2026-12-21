"""Exercise minimum image distances, exactly on boundaries and in skew cells."""

from __future__ import annotations

import importlib
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def distances(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("separations")


def packed(z, xyz, pbc, cell):
    return np.array([len(z)]), np.array(z), np.asarray(xyz), np.asarray([pbc]), np.asarray([cell])


def reference(data):
    _, z, xyz, pbc, cell = data
    result = Counter()
    shifts = [range(-6, 7) if x else (0,) for x in pbc[0]]
    offsets = np.asarray(list(itertools.product(*shifts))) @ cell[0]
    best = {}
    for i, a in enumerate(z):
        for j in range(i, len(z)):
            if i == j and not pbc.any():
                continue
            pair = tuple(sorted([a, z[j]]))
            diff = xyz[j] - xyz[i] + offsets
            r = np.linalg.norm(diff, axis=1)
            if i == j:
                r[np.all(offsets == 0, axis=1)] = np.inf
            best[pair] = min(best.get(pair, np.inf), r.min())
    for pair, t in best.items():
        result[*pair, int(np.searchsorted([0.5, 1, 1.5, 2, 2.5, 3, 4], t))] += 1
    return result


def check(s, fn, data):
    seen = s.blank()
    s.measure(fn, seen, data, np.array([[0, 1, 1]]))
    assert not seen[:, :, 1].any()
    for i in [0, 2, 3]:
        bins = seen[:, :, i]
        observed = Counter({idx: bins[idx] for idx in zip(*bins.nonzero(), strict=True)})
        assert observed == reference(data)


def test_edges_and_periodic_replicas(distances):
    with distances.kernel() as fn:
        for r in (0, 0.5, 0.500001, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 4.0001, 8.0):
            check(distances, fn, packed([6, 1], [[0.0, 0, 0], [r, 0.0, 0]], [0] * 3, np.eye(3)))
        for periodic in ([1, 1, 1], [0, 1, 0], [0, 0, 0]):
            check(distances, fn, packed([6], [[0.0, 0, 0]], periodic, np.diag([0.4, 2, 7])))
        with pytest.raises(ValueError, match="image search"):
            check(distances, fn, packed([6], [[0.0, 0, 0]], [1] * 3, np.zeros((3, 3))))
        with pytest.raises(ValueError, match="Malformed"):
            check(distances, fn, packed([119], [[0.0, 0, 0]], [0] * 3, np.eye(3)))


def test_skew_and_unwrapped_sites(distances):
    rng = np.random.default_rng(3914)
    cell = np.array([[3.3, 0, 0], [2.7, 1.3, 0], [1.0, -1.2, 2.0]])
    with distances.kernel() as fn:
        for pbc in itertools.product([False, True], repeat=3):
            for _ in range(3):
                data = packed(
                    [6, 6, 8, 14, 1, 1, 1], rng.uniform(-1.5, 1.5, (7, 3)) @ cell, pbc, cell
                )
                check(distances, fn, data)


def test_minimum_per_frame_reset_and_force_counts(distances):
    data = (
        np.array([3, 2, 2]),
        np.array([6, 1, 1, 1, 6, 6, 1]),
        np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0], [2, 0, 0]]),
        np.zeros((3, 3)),
        np.zeros((3, 3, 3)),
    )
    counts = distances.blank()
    with distances.kernel() as fn:
        distances.measure(fn, counts, data, np.array([[0, 1, 1], [1, 0, 1], [1, 1, 1]]))
    assert counts[1, 6, :, 1].tolist() == [2, 1, 1, 2]
    assert counts[1, 6, :, 3].tolist() == [1, 1, 1, 1]
    assert counts[1, 1, :, 1].tolist() == [1, 0, 1, 1]
    assert counts[:, :, 0].sum() == 4


def test_close_pairs_ase(distances):
    pytest.importorskip("ase")
    c = importlib.import_module("close_pairs")
    data = packed(
        [6, 1, 6], [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.89, 0, 0]], [1] * 3, np.eye(3) * 2
    )
    _, numbers, pos, pbc, cell = data
    record = dict(
        atomic_numbers=numbers.tolist(),
        positions_angstrom=pos.tolist(),
        pbc=pbc[0].tolist(),
        cell_angstrom=cell[0].tolist(),
    )
    with c.kernel() as fn:
        assert c.screen(fn, data).tolist() == [True]
        assert c.near(record) == [dict(i=0, j=2, a="C", b="C", image=[-1, 0, 0], angstrom=0.11)]
        assert c.screen(fn, packed([6], [[0.0, 0.0, 0.0]], [1] * 3, np.diag([0.4, 1, 1]))).item()
        assert not c.screen(
            fn, packed([6, 1], [[0, 0, 0], [0.51, 0, 0]], [0] * 3, np.eye(3))
        ).item()


def test_symbols_only_count_when_the_prompt_identifies_the_pair(distances):
    text = importlib.import_module("prompt_pairs")

    def ask(name, body):
        return text.minima(name, body + "\nReturn one letter.")

    x = ask("species", "Masked carbon\nOffsets\n? 0 0 0.25\nC -1.000 0 0\nH 1.000 0 0\nA C  B O")
    assert x == {("H", "C"): 3}
    assert ask(
        "energy",
        "Coordinate comparison\nA\nC 0 0 0\nC 3 0 0\nB\nC 0.1 0 0\nC 2.6 0 0\nA first  B second",
    ) == {("C", "C"): 4}
    assert ask("population", "Compare charges\nA H near C 1.28 H 1.09  B O near C 0.99") == {
        ("H", "C"): 2,
        ("H", "H"): 2,
        ("C", "O"): 1,
    }
    assert ask("density", "Test\nA N–C at 1.5 Å  B H–N at 2.2 Å") == {("C", "N"): 2, ("H", "N"): 4}
    assert ask(
        "force_local",
        "Direction on C at the origin\naxes\nunits\nH 1000 0 0 1000\nC 0 1000 0 1000\nchoices",
    ) == {("H", "C"): 1, ("C", "C"): 1}
    assert ask("phonon", "First B site has neighbors in Å of N 1.500, N 1.501.\nOptions") == {
        ("B", "N"): 2
    }


def test_prompt_pair_table(distances):
    import csv
    import gzip
    import json

    from atompile.fetch import digest

    text = importlib.import_module("prompt_pairs")
    p = Path("reports")
    d = json.loads((p / text.REPORT).read_bytes())
    assert digest(p / text.TABLE) == d["sha256"]
    assert d["parent"] == json.loads((p / "elements.json").read_bytes())["snapshot"]
    assert sum(d["tasks"]["fit"].values()) == 57681
    freq = Counter()
    close = Counter()
    with gzip.open(p / text.TABLE, "rt", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "fit":
                freq[row["a"], row["b"]] += sum(int(row["questions_" + k]) for k in text.BINS[:4])
            if int(row["questions_0_5"]):
                close[row["split"], row["source"], row["task"]] += int(row["questions_0_5"])
    assert close == Counter((r["role"], r["source"], r["task"]) for r in d["closest"])
    assert freq["H", "C"] == 9952 and freq["C", "Si"] == 319 and freq["C", "C"] == 16837
    assert sum(v > 0 for v in freq.values()) == d["coverage"]["fit"]["represented_at_2"] == 785
