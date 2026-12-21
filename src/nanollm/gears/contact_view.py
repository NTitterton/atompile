"""Render the audited local force measurements in a standalone offline inspector."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from atompile import contact
from atompile.fetch import digest

TEMPLATE = Path(__file__).with_name("contact_view.html")
METHODS = ("airebo", "xtb", contact.PBE)


def payload(frames, scans):
    records = {}
    curves = defaultdict(lambda: defaultdict(list))
    for r in scans:
        if r["method"] in METHODS:
            curves[r["fragment"]][r["method"]].append(
                [r["offset_angstrom"], r["relative_ev"], r["projected_ev_a"]]
            )
    for row in frames:
        method = row["method"]
        if method not in METHODS:
            continue
        key = row["fragment"]
        if key not in records:
            h, _, _ = row["center"]
            xyz = np.array(row["positions_angstrom"])
            records[key] = dict(
                contact=row["contact"],
                name=key,
                formula=row["formula"],
                shell=row["shell"],
                preparation=row["preparation"],
                input=row["input_sha256"],
                source=row["source_ids"],
                z=row["atom_numbers"],
                bonds=row["bond_index"],
                center=row["center"],
                at=(xyz - xyz[h]).tolist(),
                direction=row["direction"],
                full=float(np.dot(row["direction"], row["full_airebo_h_ev_a"])),
                central={},
                series=curves[key],
            )
        r = records[key]
        if r["input"] != row["input_sha256"] or method in r["central"]:
            raise ValueError("Mismatched contact geometry or repeated measurement")
        r["central"][method] = row["projected_ev_a"]
        if method not in r["series"]:
            r["series"][method] = [[0.0, 0.0, row["projected_ev_a"]]]
        data = r["series"][method]
        if sorted(data) != data or [0.0, 0.0, row["projected_ev_a"]] not in data:
            raise ValueError("Missing zero-displacement result")
    return records


def render(output, records, source):
    if output.exists():
        raise FileExistsError("Choose a new inspection file")
    data = json.dumps(
        dict(records=records, sha256=source), allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = TEMPLATE.read_text()
    if template.count("%%MEASUREMENTS%%") != 1:
        raise ValueError("Incorrect measurement slot")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("%%MEASUREMENTS%%", data))


def build(root, output):
    info = contact.validate(root)
    forces, scans = (
        pq.ParquetFile(root / (name + ".parquet")).read().to_pylist()
        for name in ("interface_forces", "interface_scans")
    )
    data = payload(forces, scans)
    required = contact.requirements(info["coverage"]["pbe_shells"])
    if set(data) != contact.keyset() or any(
        set(r["central"]) != {m for m in METHODS if key in required[m]} for key, r in data.items()
    ):
        raise ValueError("Measurements differ from the declared panel")
    render(output, data, digest(root / "manifest.json"))
    return len(data)
