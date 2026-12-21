"""Portable, labeled extended XYZ and source credits for an extracted subset."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict

import numpy as np
import pyarrow.parquet as pq

from . import ani, force_policy
from .atlas import referenced
from .catalog import Source
from .fetch import digest
from .records import SYMBOLS

CATALOG = "provenance/catalog.json"


def credits(root, files, entries, corrections):
    if CATALOG not in files:
        raise ValueError("Labeled XYZ export needs the source catalog in this snapshot")
    items = json.loads(referenced(root, files, CATALOG).read_bytes())
    sources = {item["id"]: Source(**item) for item in items}
    counts = Counter(e["source"] for e in entries)
    if len(sources) != len(items) or counts.keys() - sources.keys():
        raise ValueError("Unknown or ambiguous source credit")
    expected = {i for i, e in enumerate(entries) if not force_policy.trusted(e["source"])}
    if set(corrections) != expected or any(
        entries[i]["source"] != "ani2x" or correction["doi"] != ani.PAPER.version
        for i, correction in corrections.items()
    ):
        raise ValueError("Missing or mismatched ANI force credits")
    result = [
        dict(rows=n, contribution="frame", **asdict(sources[k])) for k, n in sorted(counts.items())
    ]
    if corrections:
        result.append(
            dict(rows=len(corrections), contribution="aligned forces", **asdict(ani.PAPER))
        )
    return result


def _vector_rows(values, n):
    data = np.asarray(values, dtype=float)
    if data.shape != (n, 3) or not np.isfinite(data).all():
        raise ValueError("Expected one finite three-vector per row")
    return data


def write_frame(stream, i, entry, row, split, corrected):
    """Emit unit-preserving single points with positions, unit cells and available labels."""
    source = entry["source"]
    n = row["n_atoms"]
    key = entry["geometry_sha256"]
    if (
        not re.fullmatch(r"[a-z0-9-]+", source)
        or not re.fullmatch("[0-9a-f]{64}", key)
        or not re.fullmatch("[0-9a-f]{64}", entry["lock_id"])
        or n <= 0
        or len(row["atomic_numbers"]) != n
        or any(not 1 <= z < len(SYMBOLS) for z in row["atomic_numbers"])
        or len(row["pbc"]) != 3
        or any(type(b) is not bool for b in row["pbc"])
        or type(row["source_row"]) is not int
        or any(entry[k] != row[k] for k in ("source", "source_row", "n_atoms"))
        or split not in ("train", "validation", "test", "audit")
    ):
        raise ValueError("Inconsistent extended XYZ frame")
    pos = _vector_rows(row["positions_angstrom"], n)
    cell = _vector_rows(row["cell_angstrom"], 3)
    lattice = " ".join(repr(float(x)) for x in cell.flat)
    periodic = " ".join("T" if b else "F" for b in row["pbc"])
    properties = "species:S:1:pos:R:3"
    method = row.get("method")
    energy = row["energy_ev"]
    forces = row["forces_ev_a"]
    if (
        bool(forces) != entry["has_forces"]
        or (energy is not None) != entry["has_energy"]
        or (energy is not None and not math.isfinite(energy))
    ):
        raise ValueError("Inconsistent extended XYZ labels")
    if corrected != (source == "ani2x") or (
        not force_policy.trusted(source) and not (corrected and forces)
    ):
        raise ValueError("Unaligned force arrays are not eligible for extended XYZ")
    extra = ""
    if method:
        if not method.isprintable():
            raise ValueError("The electronic method must fit on one header line")
        extra += " method=" + json.dumps(method, ensure_ascii=False)
    vectors = pos
    if forces:
        vectors = np.column_stack((pos, _vector_rows(forces, n)))
        properties += ":forces:R:3"
        extra += " force_origin=" + ("ani_reference" if corrected else "frame")
    if energy is not None:
        extra += f" energy={energy!r}"
    print(n, file=stream)
    print(
        f'Lattice="{lattice}" Properties={properties} pbc="{periodic}" '
        f"source={source} source_row={row['source_row']} split={split} selection_index={i} "
        f"geometry_sha256={key} lock_id={entry['lock_id']}{extra}",
        file=stream,
    )
    for z, values in zip(row["atomic_numbers"], vectors, strict=True):
        print(SYMBOLS[z], *(repr(float(v)) for v in values), file=stream)


def export(root, files, out, selection):
    entries = selection["entries"]
    refs = selection["ani_reference_rows"]
    corrected = {r["index"]: r for r in refs}
    if selection["suspect_force_rows"] or len(corrected) != len(refs):
        raise ValueError("Labeled XYZ requires unambiguous aligned forces")
    catalog = credits(root, files, entries, corrected)
    split = selection["query"]["split"]
    with (out / "frames.extxyz").open("x", encoding="utf-8") as stream:
        batches = pq.ParquetFile(out / "frames.parquet").iter_batches(
            batch_size=16, use_threads=False
        )
        rows = (row for batch in batches for row in batch.to_pylist())
        for i, (entry, row) in enumerate(zip(entries, rows, strict=True)):
            write_frame(stream, i, entry, row, split, i in corrected)
    with (out / "CREDITS.txt").open("x", encoding="utf-8") as note:
        print("AtomPile extracted structures", file=note)
        print("Snapshot SHA-256", selection["snapshot_sha256"], file=note)
        noun = "frame" if len(entries) == 1 else "frames"
        print(f"The {split} split contributed {len(entries)} {noun}.", file=note)
        print(
            "The selection index links each structure to selection.json and frames.parquet.",
            file=note,
        )
        print(
            "Positions and unit cells are in Å. Energies are in eV and forces in eV/Å.", file=note
        )
        print(
            "Source calculations can differ in method and energy reference. Preserve these credits.",
            file=note,
        )
        if corrected:
            print(
                "For ANI-2x, the original authors' forces are mapped into the site order of the selected structures.",
                file=note,
            )
        for item in catalog:
            print(file=note)
            label = "record" if item["rows"] == 1 else "records"
            contribution = "structures" if item["contribution"] == "frame" else item["contribution"]
            print(f"{item['id']} supplied {contribution} for {item['rows']} {label}.", file=note)
            print(item["credit"], file=note)
            print("Origin", item["origin"], file=note)
            print("Version", item["version"], file=note)
            print("Recorded license", item["license"], file=note)
    selection["credits"] = catalog
    selection["catalog_sha256"] = files[CATALOG]["sha256"]
    for key in ("frames.extxyz", "CREDITS.txt"):
        selection["files"][key] = digest(out / key)
