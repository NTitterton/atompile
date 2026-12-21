"""Read labeled extracts with ASE and compare each site and label to its Parquet record."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import ase
import numpy as np
import pyarrow.parquet as pq
from ase.io import iread

from atompile import ani
from atompile.fetch import atomic_json, digest
from atompile.tasks import composition, split_for


def identify(atoms, entry, split):
    numbers = atoms.numbers.astype("u1").tobytes()
    mask = sum(1 << i for i, enabled in enumerate(atoms.pbc) if enabled)
    key = hashlib.sha256(b"atompile/cartesian-f32-v1\0")
    key.update(struct.pack("<IB", len(atoms), mask))
    key.update(numbers)
    for array in (atoms.cell.array, atoms.positions):
        encoded = array.astype("<f4")
        encoded[encoded == 0] = 0
        key.update(encoded.tobytes())
    group = composition(numbers)
    if (
        key.hexdigest() != entry["geometry_sha256"]
        or mask != entry["pbc_mask"]
        or group != entry["group"]
        or split_for(group) != entry["composition_split"]
        or entry["in_audit"] != (split == "audit")
        or (split != "audit" and split_for(group) != split)
    ):
        raise ValueError("Wrong geometry or split for the recovered structure")
    return key.hexdigest(), group


def boundaries(by_split):
    pairs = {}
    for a, b in combinations(sorted(by_split), 2):
        shared = len(by_split[a][0] & by_split[b][0])
        groups = len(by_split[a][1] & by_split[b][1])
        if shared or (groups and "audit" not in (a, b)):
            raise ValueError(f"Unexpected overlap across {a} and {b}")
        pairs[f"{a}/{b}"] = dict(geometries=shared, compositions=groups)
    return pairs


def check(folder, by_split=None):
    receipt = folder / "selection.json"
    data = json.loads(receipt.read_bytes())
    if not data["query"]["extxyz"] or data["suspect_force_rows"]:
        raise ValueError("Use an aligned extended XYZ selection")
    for name in ("frames.extxyz", "frames.parquet", "CREDITS.txt"):
        if digest(folder / name) != data["files"][name]:
            raise ValueError(f"Changed extracted file {name}")
    split = data["query"]["split"]
    keys, groups = set(), set()
    unique = set()
    counts = Counter()
    sources = Counter()
    frames = iread(folder / "frames.extxyz", format="extxyz", index=":")
    batches = pq.ParquetFile(folder / "frames.parquet").iter_batches(
        batch_size=16, use_threads=False
    )
    rows = (r for b in batches for r in b.to_pylist())
    refs = {r["index"]: r for r in data["ani_reference_rows"]}
    for i, (atoms, row, entry) in enumerate(zip(frames, rows, data["entries"], strict=True)):
        for saved, actual in (
            (row["atomic_numbers"], atoms.numbers),
            (row["positions_angstrom"], atoms.positions),
            (row["pbc"], atoms.pbc),
            (row["cell_angstrom"], atoms.cell.array),
        ):
            np.testing.assert_array_equal(saved, actual)
        geometry, group = identify(atoms, entry, split)
        keys.add(geometry)
        groups.add(group)
        unique.add((entry["source"], geometry))
        info = atoms.info
        fields = ("source", "source_row", "lock_id", "geometry_sha256")
        if (
            any(info[k] != entry[k] for k in fields)
            or info["source"] != row["source"]
            or info["source_row"] != row["source_row"]
            or info.get("method") != (row["method"] or None)
            or info["selection_index"] != i
            or info["split"] != data["query"]["split"]
            or (i in refs) != (row["source"] == "ani2x")
        ):
            raise ValueError("Incorrect frame provenance")
        energy = row["energy_ev"] is not None
        forces = bool(row["forces_ev_a"])
        expected = ({"energy"} if energy else set()) | ({"forces"} if forces else set())
        got = set() if atoms.calc is None else set(atoms.calc.results)
        if expected != got or energy and atoms.get_potential_energy() != row["energy_ev"]:
            raise ValueError("Incorrect or invented single-point label")
        if forces:
            np.testing.assert_array_equal(row["forces_ev_a"], atoms.get_forces())
        if info.get("force_origin") != (
            ("ani_reference" if i in refs else "frame") if forces else None
        ):
            raise ValueError("Missing or incorrect force provenance")
        sources[row["source"]] += 1
        counts.update(
            frames=1,
            atoms=len(atoms),
            energies=int(energy),
            forces=int(forces),
            vectors=len(atoms) if forces else 0,
            periodic=int(atoms.pbc.any()),
            with_method=int("method" in info),
            off_diagonal_cells=int(not atoms.cell.orthorhombic),
            aligned=int(i in refs),
            changed=int(i in refs and refs[i]["different"]),
        )
    if counts["frames"] != data["rows"] or counts["aligned"] != len(refs):
        raise ValueError("Incorrect selection length")
    cap = data["query"].get("per_source")
    if cap is not None and max(sources.values()) > cap:
        raise ValueError("Per-source cap exceeded")
    distinct = len(unique) if cap is not None else len(keys)
    if not data["query"]["keep_repeats"] and data["rows"] != distinct:
        raise ValueError("Repeated geometry in a distinct selection")
    if by_split is not None:
        by_split[split][0].update(keys)
        by_split[split][1].update(groups)
    notice = (folder / "CREDITS.txt").read_text(encoding="utf8")
    required = dict(sources)
    if refs:
        required[ani.PAPER.id] = len(refs)
    if (
        len(required) != len(data["credits"])
        or {v["id"]: v["rows"] for v in data["credits"]} != required
        or any(
            v[k] not in notice
            for v in data["credits"]
            for k in ("credit", "license", "origin", "version")
        )
    ):
        raise ValueError("Missing source credits")
    return dict(
        snapshot=data["snapshot_sha256"],
        selection_sha256=digest(receipt),
        geometries=len(keys),
        compositions=len(groups),
        query=data["query"],
        totals=dict(counts),
        sources=dict(sources),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selections", type=Path, nargs="+")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    by_split = defaultdict(lambda: (set(), set()))
    results = [check(x, by_split) for x in args.selections]
    overlap = boundaries(by_split)
    sources = set().union(*(v["sources"] for v in results))
    totals = sum((Counter(v["totals"]) for v in results), Counter())
    if len({r["snapshot"] for r in results}) != 1 or len(
        {r["selection_sha256"] for r in results}
    ) != len(results):
        raise ValueError("Use distinct selections of one snapshot")
    print("ASE", ase.__version__, len(sources), "sources", dict(totals))
    if args.report:
        if any(args.report.resolve().is_relative_to(x.resolve()) for x in args.selections):
            p.error("Keep the report outside the extracts")
        atomic_json(
            args.report,
            dict(
                ase=ase.__version__,
                sources=len(sources),
                totals=dict(totals),
                selections=results,
                shared=overlap,
            ),
        )


if __name__ == "__main__":
    main()
