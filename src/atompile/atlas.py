"""Portable offline reader with a small deterministic sample from each physical source."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import index, lookup
from .fetch import digest
from .records import SYMBOLS
from .tasks import EXCLUDE


def select(batches, limit, max_atoms):
    """Take the lowest distinct geometry hashes per source without sorting the full index."""
    selected = defaultdict(dict)
    eligible = Counter()
    for batch in batches:
        mask = pc.and_(batch["first_within_source"], pc.less_equal(batch["n_atoms"], max_atoms))
        batch = batch.filter(mask)
        if not len(batch):
            continue
        runs = pc.run_end_encode(batch["source"])
        first = 0
        for end, name in zip(runs.run_ends.to_pylist(), runs.values.to_pylist(), strict=True):
            rows = batch.slice(first, end - first)
            eligible[name] += len(rows)
            first = end
            candidates = selected[name]
            if len(candidates) == limit:
                earlier = pc.less(rows["geometry_sha256"], max(candidates))
                rows = rows.filter(earlier)
            if len(rows):
                order = pc.sort_indices(rows["geometry_sha256"])
                for row in rows.take(order.slice(0, limit)).to_pylist():
                    key = row["geometry_sha256"]
                    if key in candidates:
                        raise ValueError("Duplicate first geometry")
                    candidates[key] = row
                    if len(candidates) > limit:
                        del candidates[max(candidates)]
    return eligible, sorted(
        (row for samples in selected.values() for row in samples.values()),
        key=lambda r: (r["source"], r["lock_id"], r["frame_row"]),
    )


def referenced(root, files, name):
    info = files[name]
    path = root / name
    if (
        path.is_symlink()
        or root.resolve() not in path.resolve().parents
        or path.stat().st_size != info["bytes"]
        or digest(path) != info["sha256"]
    ):
        raise ValueError(f"Unverified snapshot file {name}")
    return path


def cad(root, files, limit, max_atoms):
    """Keep intact structures without placeholder sites, beginning with the smallest."""
    name = "data/cad/reference/reference.parquet"
    if name not in files:
        return [], 0
    table = pq.ParquetFile(referenced(root, files, name))
    names = table.read(columns=["id", "n_atoms", "n_placeholders"]).to_pylist()
    selected = sorted(
        (r["n_atoms"], r["id"], i)
        for i, r in enumerate(names)
        if not r["n_placeholders"] and 0 < r["n_atoms"] <= max_atoms
    )
    items = []
    for _, ident, i in selected[:limit]:
        row = i
        g = 0
        while row >= table.metadata.row_group(g).num_rows:
            row -= table.metadata.row_group(g).num_rows
            g += 1
        fields = [
            "id",
            "atomic_numbers",
            "positions_angstrom",
            "source_path",
            "source_sha256",
            "n_atoms",
            "bond_index",
            "bond_code",
        ]
        item = table.read_row_group(g, columns=fields).slice(row, 1).to_pylist()[0]
        if item["id"] != ident:
            raise ValueError("Different CAD source")
        item.update(
            source="moore",
            object=item["source_path"],
            source_row=i,
            formula=None,
            method="CAD",
            pbc=[False] * 3,
            cell_angstrom=[[0.0] * 3] * 3,
            forces_ev_a=[],
            energy_ev=None,
            charges_e=[],
        )
        items.append(dict(split="reference", frame=item, table=name, sha256=files[name]["sha256"]))
    return items, len(selected)


def check(row):
    data = row["frame"]
    n = data["n_atoms"]
    indices = np.asarray(data["atomic_numbers"])
    points = np.asarray(data["positions_angstrom"])
    forces = data["forces_ev_a"]
    if (
        not 0 < n <= 8192
        or indices.shape != (n,)
        or indices.min() < 1
        or indices.max() >= len(SYMBOLS)
        or points.shape != (n, 3)
        or not np.isfinite(points).all()
        or np.shape(data["cell_angstrom"]) != (3, 3)
        or len(data["pbc"]) != 3
        or forces
        and np.shape(forces) != (n, 3)
        or len(data["charges_e"] or []) not in (0, n)
    ):
        raise ValueError("Invalid preview frame")
    if data["source"] == "ani2x" and not row.get("reference"):
        raise ValueError("ANI-2x requires the independent force receipt")
    edges = data.get("bond_index")
    if edges and (np.shape(edges) != (len(edges), 2) or np.min(edges) < 0 or np.max(edges) >= n):
        raise ValueError("Invalid CAD edges")
    return row


def sample(root, *, split="train", include_audit=False, limit=3, max_atoms=2048, sha256=None):
    if (
        split not in ("train", "validation", "test", "all")
        or not 1 <= limit <= 12
        or not 1 <= max_atoms <= 8192
    ):
        raise ValueError("Expected a pool split, 1–12 examples per source and up to 8,192 atoms")
    key = digest(root / "manifest.json")
    if sha256 is not None and sha256 != key:
        raise ValueError("Wrong dataset manifest")
    files = index.load(root / "manifest.json")["files"]
    inventory = index.load(referenced(root, files, "provenance/coverage.json"))
    sources = index.load(referenced(root, files, "provenance/catalog.json"))
    entries = {}
    for src in sources:
        name = src["id"]
        url = urlsplit(src["origin"])
        if (
            not re.fullmatch("[A-Za-z0-9_-]+", name)
            or url.scheme != "https"
            or not url.netloc
            or name in entries
        ):
            raise ValueError("Invalid public source")
        if name not in inventory["sources"] or not inventory["sources"][name]["verified_bytes"]:
            continue
        entries[name] = dict(info=src, coverage=inventory["sources"][name], eligible=0, samples=[])
    for part in [split, *(["audit"] if include_audit else [])]:
        role = "audit" if part == "audit" else "pool"
        print("Scanning", part, "index", flush=True)
        splits = ("train", "validation", "test") if part == "all" else [part]
        streams = (
            batch for s in splits for batch in lookup.matches(root, files, s, None, None, None, ())
        )
        eligible, take = select(streams, limit, max_atoms)
        for name, n in eligible.items():
            expected = "audit" if name in EXCLUDE else entries[name]["info"]["role"]
            if expected != role:
                raise ValueError("Changed source role")
            entries[name]["eligible"] = n
        changes = []
        batches = lookup.resolve(root, files, role, take)
        aligned = lookup.with_reference(root, files, role, take, batches, changes)
        for i, (item, batch) in enumerate(zip(take, aligned, strict=True)):
            path = lookup.frame_key(item, role)
            entry = dict(
                split=item["composition_split"] if part == "all" else part,
                index=item,
                table=path,
                sha256=files[path]["sha256"],
                frame=batch.to_pylist()[0],
            )
            if changes and changes[-1]["index"] == i:
                entry["reference"] = changes[-1]
            entries[item["source"]]["samples"].append(check(entry))
    if "moore" in entries:
        samples, eligible = cad(root, files, limit, max_atoms)
        entries["moore"].update(samples=[check(x) for x in samples], eligible=eligible)
    for src in entries.values():
        if len(src["samples"]) != min(src["eligible"], limit):
            raise ValueError("Selection coverage mismatch")
    if not any(src["samples"] for src in entries.values()):
        raise ValueError("No frames eligible")
    return dict(
        version="atlas-v1",
        manifest=key,
        split=split,
        include_audit=include_audit,
        totals=inventory["totals"],
        limit=limit,
        max_atoms=max_atoms,
        symbols=SYMBOLS,
        sources=entries,
    )


def render(data, path):
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("atlas.html").read_text()
    if template.count("__ATOMPILE_DATA__") != 1:
        raise ValueError("Missing atlas template")
    content = template.replace("__ATOMPILE_DATA__", body.replace("<", r"\u003c"))
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as out:
        out.write(content)
    sources = data["sources"]
    rows = [x for s in sources.values() for x in s["samples"]]
    return dict(
        version=data["version"],
        manifest=data["manifest"],
        sha256=digest(path),
        sources=len(sources),
        represented=sum(bool(r["samples"]) for r in sources.values()),
        frames=len(rows),
        sites=sum(r["frame"]["n_atoms"] for r in rows),
        split=data["split"],
        include_audit=data["include_audit"],
        with_forces=sum(bool(r["frame"]["forces_ev_a"]) for r in rows),
    )
