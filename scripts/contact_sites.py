"""Locate every matching site, cross-check its geometry with ASE and audit training exposure."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import contact_coverage as coverage
import numpy as np

from atompile import usage
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot

CENSUS = Path("reports/contact-coverage.json")
COLUMNS = (*coverage.COLUMNS, "geometry_sha256")
FIELDS = [
    "split",
    "source",
    "geometry_sha256",
    "row",
    "hydrogen",
    "carbon_1",
    "i1",
    "j1",
    "k1",
    "carbon_2",
    "i2",
    "j2",
    "k2",
    "h_c1",
    "h_c2",
    "c1_c2",
    "h_c3",
]
REPORT = Path("reports/snapshots.json")


def reference(numbers, positions, pbc, cell, radius):
    """Return all H sites with sorted neighbors from an independent implementation."""
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    atoms = Atoms(numbers=numbers, positions=positions, pbc=pbc, cell=cell)
    i, j, shifts, delta = neighbor_list("ijSD", atoms, {(1, 6): radius + 1e-7})
    neighbors = defaultdict(list)
    for x in np.flatnonzero(numbers[i] == 1):
        d = float(np.linalg.norm(delta[x]))
        if d <= radius:
            neighbors[i[x]].append((int(np.floor(d * 1e6 + 0.5)), j[x], *shifts[x]))
    result = []
    for h in np.flatnonzero(numbers == 1):
        row = [int(h), -1, 0, 0, 0, -1, 0, 0, 0, -1, -1, -1, -1]
        ordered = sorted(neighbors[h])
        coords = []
        for k, (d, c, *shift) in enumerate(ordered[:2]):
            row[1 + 4 * k : 5 + 4 * k] = [int(c), *map(int, shift)]
            row[9 + k] = d
            coords.append(positions[c] + np.asarray(shift) @ cell)
        if len(coords) == 2:
            row[11] = int(np.floor(np.linalg.norm(coords[0] - coords[1]) * 1e6 + 0.5))
        if len(ordered) >= 3:
            row[12] = ordered[2][0]
        result.append(row)
    return np.asarray(result, dtype=np.int32).reshape(-1, 13)


def verify_sample(rows, batch, ids, radius, counts):
    ns, z, p, b, c = coverage.arrays(batch)
    starts = np.r_[0, ns.cumsum()]
    for i in sorted(ids):
        selection = slice(starts[i], starts[i + 1])
        fresh = reference(z[selection], p[selection], b[i], c[i], radius)
        lo, hi = np.searchsorted(rows[:, 0], (i, i + 1))
        if not np.array_equal(rows[lo:hi, 1:], fresh):
            raise ValueError(f"ASE neighbor disagreement in batch row {i}")
        counts.update(frames=1, sites=len(fresh), periodic=int(b[i].any()))


def collect(data, split, scan, cfg, refs, part, *, batch_size=1536):
    offset = 0
    full = hashlib.sha256()
    out = []
    checks = Counter()
    probes = {i for ids in part["examples"].values() for i in ids}
    anchors = []
    for name, g in part["groups"].items():
        for target, m in g["best"].items():
            row = m["record"]
            probes.add(row[0])
            anchors.append((name, target, m["error"], row))
    unseen = set(range(len(anchors)))
    tol = round(cfg["primary_angstrom"] * coverage.SCALE)
    radius = cfg["radius_angstrom"]
    for b in data.batches("carbon_forces", split, columns=COLUMNS, batch_size=batch_size):
        rows = coverage.search(scan, *coverage.arrays(b), radius)
        next_offset = offset + len(b)
        tested = {x - offset for x in probes if offset <= x < next_offset}
        for ix in list(unseen):
            name, target, error, row = anchors[ix]
            n = row[0] - offset
            if not 0 <= n < len(b):
                continue
            found = rows[(rows[:, 0] == n) & (rows[:, 1] == row[1])]
            gap = np.max(np.abs(np.asarray(row[10:13]) - refs[target]["edges"]))
            if (
                len(found) != 1
                or b["source"][n].as_py() != name
                or gap != error
                or found[0, 1:].tolist() != row[1:]
            ):
                raise ValueError("Wrong closest example")
            unseen.remove(ix)
        valid = rows[rows[:, 11] >= 0]
        dist = np.stack(
            [
                np.abs(valid[:, 10:13] - np.asarray(v["edges"], dtype=np.int32)).max(axis=1)
                for v in refs.values()
            ],
            axis=1,
        )
        for idx in np.flatnonzero(dist.min(axis=1) <= tol):
            record = valid[idx].tolist()
            local = record[0]
            tested.add(local)
            source = b["source"][local].as_py()
            key = b["geometry_sha256"][local].as_py()
            record[0] += offset
            out.append(
                dict(
                    zip(
                        FIELDS + list(refs),
                        [split, source, key, *record, *dist[idx].tolist()],
                        strict=True,
                    )
                )
            )
        verify_sample(rows, b, tested, radius, checks)
        rows[:, 0] += offset
        full.update(rows.astype("<i4", copy=False).tobytes())
        offset = next_offset
    if unseen or offset != part["counts"]["frames"] or full.hexdigest() != part["observations"]:
        raise ValueError("Census digest mismatch")
    return out, dict(checks, anchors=len(anchors))


def summarize(rows, d):
    cfg = d["settings"]
    limit = round(cfg["primary_angstrom"] * coverage.SCALE)
    targets = list(d["references"])
    if len(set((x["split"], x["row"], x["hydrogen"]) for x in rows)) != len(rows):
        raise ValueError("Duplicate hydrogen site")
    out = {}
    for split, part in d["splits"].items():
        which = [r for r in rows if r["split"] == split]
        for name, g in part["groups"].items():
            for key in targets:
                tag = key + "_" + coverage.label(limit)
                sub = [r for r in which if r["source"] == name and r[key] <= limit]
                if len(sub) != g["counts"].get(tag, 0) or len({r["row"] for r in sub}) != g[
                    "counts"
                ].get(tag + "_frames", 0):
                    raise ValueError("Site counts disagree")
        groups = {k: [r for r in which if r[k] <= limit] for k in targets}
        for suffix in ("damped", "opened"):
            groups[suffix] = [
                r for r in which if any(r[k] <= limit for k in targets if k.endswith(suffix))
            ]
        if len(which) != len(groups["damped"]) + len(groups["opened"]):
            raise ValueError("Overlapping or unknown preparation")
        groups["either"] = which
        result = {}
        for k, sub in groups.items():
            result[k] = dict(
                sites=len(sub),
                frames=len({r["row"] for r in sub}),
                distinct_geometries=len({r["geometry_sha256"] for r in sub}),
                distinct_sites=len({(r["geometry_sha256"], r["hydrogen"]) for r in sub}),
                sources=dict(Counter(r["source"] for r in sub)),
            )
        out[split] = result
    if sum(v["either"]["sites"] for v in out.values()) != len(rows):
        raise ValueError("Unknown partition")
    return out


def exposure(parent, rows, cfg, targets):
    """Match full ordered geometries and site numbers, including across different methods."""
    s = Snapshot(parent, sha256=json.loads(REPORT.read_bytes())["snapshots"]["atompile"]["sha256"])
    cohorts = defaultdict(list)
    for role, table in (
        ("train", "science_examples"),
        ("train", "force_local"),
        ("play", "force_local"),
    ):
        columns = [*usage.Q, "details"] + ([] if table == "force_local" else ["stage"])
        details = {}
        for b in s.batches(table, role, columns=columns, batch_size=1024):
            for q in b.to_pylist():
                details[q["id"]] = json.loads(q["details"])
        path = s.root / "data" / table / role / (role + ".parquet")
        if table == "force_local":
            # Verify the evidence table before opening it via the shared usage reader.
            frame = "data/force_frames/" + role + "/" + role + ".parquet"
            if digest(s.root / frame) != s.files[frame]["sha256"]:
                raise ValueError("Changed evidence")
            items = usage.force(path, s.root / frame, role)
        else:
            items = usage.science(path, role)
        count = 0
        for item in items:
            count += 1
            meta = details[item.question]
            for key, _, addr in item.structures:
                cohorts[key.hex()].append((item, addr, meta))
        if count != len(details):
            raise ValueError("Detached question")
    ids = {item.question for batch in cohorts.values() for item, addr, meta in batch}
    if len(ids) != 57681 or len(cohorts) != 59989:
        raise ValueError("Unexpected training exposure")
    hits = []
    limit = round(cfg["primary_angstrom"] * coverage.SCALE)
    for r in rows:
        for q, addr, meta in cohorts.get(r["geometry_sha256"], []):
            if r["split"] != "train":
                raise ValueError("Training overlap with another split")
            name = (
                "damped"
                if any(r[k] <= limit for k in targets if k.endswith("damped"))
                else "opened"
            )
            i = r["hydrogen"]
            hits.append(
                dict(
                    row=r["row"],
                    hydrogen=i,
                    preparation=name,
                    source=r["source"],
                    question=q.question,
                    stage=q.stage,
                    role=q.role,
                    task=q.task,
                    question_source=addr[0],
                    center=i == meta.get("center"),
                    neighbor=i in meta.get("neighbor_indices", []),
                )
            )
    return dict(questions=len(ids), geometries=len(cohorts), hits=hits)


def table(rows, refs):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS + list(refs), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def run(a):
    import ase

    d = json.loads(CENSUS.read_bytes())
    cfg = d["settings"]
    if (
        digest(coverage.SOURCE) != d["kernel"]
        or digest(Path(coverage.__file__)) != d["reader"]
        or cfg != json.loads(coverage.CFG.read_bytes())
        or coverage.targets(cfg) != d["references"]
    ):
        raise ValueError("Wrong scanner or references")
    data = Snapshot(a.carbon, sha256=cfg["carbon"])
    checks = {}
    matches = []
    with coverage.kernel() as scan:
        for split, part in d["splits"].items():
            rows, checks[split] = collect(data, split, scan, cfg, d["references"], part)
            print(split, len(rows), checks[split], flush=True)
            matches.extend(rows)
    result = dict(
        census=digest(CENSUS), ase=ase.__version__, checked=checks, summary=summarize(matches, d)
    )
    if a.parent:
        result.update(fitting=exposure(a.parent, matches, cfg, d["references"]))
    a.out.mkdir(exist_ok=True, parents=True)
    dest = a.out / "contact-sites.csv"
    dest.write_text(table(matches, d["references"]))
    result["sites"] = digest(dest)
    atomic_json(a.out / "contact-sites.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("carbon", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parent", type=Path)
    a = p.parse_args()
    if any(b and a.out.resolve().is_relative_to(b.resolve()) for b in [a.carbon, a.parent]):
        p.error("Keep the audit outside the snapshots")
    run(a)
