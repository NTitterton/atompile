"""Count joint physical labels by trainability, composition, periodicity and source method."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from atompile.fetch import atomic_json, digest
from atompile.records import lens
from atompile.stream import frame_batches

SPLITS = ("train", "validation", "test", "audit")
COMPOSITION = ("C", "CH", "other_C", "no_C")
PROPERTIES = dict(E="energy_ev", F="forces_ev_a", S="stress_native", Q="charges_e")
MASKS = tuple(
    "".join(k for i, k in enumerate(PROPERTIES) if m & (1 << i)) or "-" for m in range(16)
)
KEYS = (
    "source",
    "split",
    "chemistry",
    "periodic_axes",
    "labels",
    "method",
    "software",
    "stress_convention",
)
COUNTS = ("frames", "sites", "first", "first_within_source", "ani_reference", "changed")
EXTREMES = ("min_atoms", "max_atoms")
FIELDS = (*KEYS, *COUNTS, *EXTREMES)
TABLE = "label-coverage.csv"


def cells(batch, split):
    """Each aligned measurement contributes to exactly one joint label cell."""
    n = batch["n_atoms"].to_numpy()
    if (
        split not in SPLITS
        or not len(n)
        or (n <= 0).any()
        or not np.array_equal(n, lens(batch["atomic_numbers"]))
        or not np.all(lens(batch["pbc"]) == 3)
    ):
        raise ValueError("Expected complete structures and periodic flags")
    source = batch["source"][0].as_py()
    if not pc.all(pc.equal(batch["source"], source)).as_py():
        raise ValueError("Mixed source batch")
    if split != "audit" and not pc.all(pc.equal(batch["composition_split"], split)).as_py():
        raise ValueError("Wrong composition partition")
    z = pc.list_flatten(batch["atomic_numbers"]).to_numpy()
    starts = np.cumsum(n) - n
    carbon = np.logical_or.reduceat(z == 6, starts)
    h = np.logical_or.reduceat(z == 1, starts)
    other = np.logical_or.reduceat((z != 1) & (z != 6), starts)
    kinds = np.select([~carbon, other, h], [3, 2, 1], default=0)
    axes = pc.list_flatten(batch["pbc"]).to_numpy(zero_copy_only=False).reshape(-1, 3).sum(axis=1)
    mask = np.zeros(len(n), dtype=np.uint8)
    for bit, k in enumerate(PROPERTIES.values()):
        if k == "energy_ev":
            finite = pc.fill_null(pc.is_finite(batch[k]), False)
            if not finite.equals(pc.is_valid(batch[k])):
                raise ValueError("Nonfinite energy")
            yes = finite.to_numpy(zero_copy_only=False)
        else:
            lengths = lens(batch[k])
            yes = lengths > 0
            if not np.array_equal(lengths, yes * (3 if k == "stress_native" else n)):
                raise ValueError("Incomplete " + k)
        mask += yes.astype(np.uint8) << bit
    if not pc.is_valid(batch["force_origin"]).equals(pa.array((mask & 2) != 0)):
        raise ValueError("Missing aligned forces")
    changed = pc.fill_null(batch["force_discrepancy"], False)
    reference = pc.fill_null(pc.equal(batch["force_origin"], "ani_reference"), False)
    if not pc.is_valid(batch["force_discrepancy"]).equals(reference):
        raise ValueError("Missing label alignment check")
    t = pa.table(
        dict(
            chemistry=kinds,
            periodic_axes=axes,
            labels=mask,
            method=pc.fill_null(batch["method"], ""),
            software=pc.fill_null(batch["software"], ""),
            stress_convention=pc.if_else(
                pa.array((mask & 4) != 0),
                pc.fill_null(batch["stress_convention"], "unspecified"),
                "",
            ),
            n=n,
            first=batch["first"].cast(pa.int64()),
            first_within_source=batch["first_within_source"].cast(pa.int64()),
            ani_reference=reference.cast(pa.int64()),
            changed=changed.cast(pa.int64()),
        )
    )
    stats = [("n", op) for op in ("count", "sum", "min", "max")] + [(k, "sum") for k in COUNTS[2:]]
    for g in t.group_by(list(KEYS[2:]), use_threads=False).aggregate(stats).to_pylist():
        yield dict(
            source=source,
            split=split,
            chemistry=COMPOSITION[g["chemistry"]],
            periodic_axes=g["periodic_axes"],
            labels=MASKS[g["labels"]],
            **{k: g[k] for k in KEYS[5:]},
            frames=g["n_count"],
            sites=g["n_sum"],
            **{k: g[k + "_sum"] for k in COUNTS[2:]},
            min_atoms=g["n_min"],
            max_atoms=g["n_max"],
        )


def merge(rows, item):
    key = tuple(item[k] for k in KEYS)
    if key in rows:
        prev = rows[key]
        for name in COUNTS:
            prev[name] += item[name]
        prev["min_atoms"] = min(prev["min_atoms"], item["min_atoms"])
        prev["max_atoms"] = max(prev["max_atoms"], item["max_atoms"])
    else:
        rows[key] = item.copy()


def scan(root, pin, split):
    rows = {}
    count = 0
    for b in frame_batches(root, sha256=pin, split=split, batch_size=4096):
        for cell in cells(b, split):
            merge(rows, cell)
        if (count + len(b)) // 2000000 > count // 2000000:
            print(split, count + len(b), len(rows), "groups", flush=True)
        count += len(b)
    if sum(r["frames"] for r in rows.values()) != count:
        raise ValueError("Records lost while grouping")
    print(split, count, len(rows), "groups", flush=True)
    return [rows[k] for k in sorted(rows)]


def save(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open("r", newline="", encoding="utf8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Changed label columns")
        return [
            dict(r, **{k: int(r[k]) for k in (*COUNTS, *EXTREMES, "periodic_axes")}) for r in reader
        ]


def load(path):
    return json.loads(path.read_bytes())


def inventory(rows, pin, folder):
    raw = load(folder / "atompile.json")
    stream = load(folder / "frame-stream.json")
    elements = load(folder / "elements.json")
    if pin != stream["snapshot"] or pin != elements["snapshot"]:
        raise ValueError("Unexpected snapshot")
    groups = defaultdict(Counter)
    sources = defaultdict(Counter)
    parts = defaultdict(Counter)
    seen = set()
    for row in rows:
        key = tuple(row[k] for k in KEYS)
        src, split, kind, axes, labels, _, _, stress = key
        n, z = row["frames"], row["sites"]
        if (
            key in seen
            or src not in raw["sources"]
            or split not in SPLITS
            or kind not in COMPOSITION
            or axes not in range(4)
            or labels not in MASKS
            or bool(stress) != ("S" in labels)
            or n <= 0
            or row["min_atoms"] < 1
            or not row["min_atoms"] * n <= z <= row["max_atoms"] * n
            or not 0 <= row["first"] <= row["first_within_source"] <= n
            or not 0 <= row["changed"] <= row["ani_reference"] <= n
            or (row["ani_reference"] != 0 and (src != "ani2x" or "F" not in labels))
        ):
            raise ValueError("Invalid or repeated property group")
        seen.add(key)
        part = parts[split]
        for k in COUNTS:
            part[k] += row[k]
        part["axis", axes] += n
        part["source", src] += n
        if "F" in labels:
            part["force_frames"] += n
            part["force_sites"] += z
        if kind in ("C", "CH"):
            part[kind, "frames"] += n
            part[kind, "force_frames"] += n * ("F" in labels)
        values = sources[src]
        values.update(frames=n, atoms=z)
        for k, v in PROPERTIES.items():
            if k in labels:
                values["with_" + v] += n
        for s in (split, "all"):
            g = groups[s, labels]
            g.update(frames=n, sites=z)
            if kind in ("C", "CH"):
                g.update(carbon_frames=n, carbon_sites=z)
    for src, v in raw["sources"].items():
        if any(
            sources[src][k] != v.get(k, 0)
            for k in ("frames", "atoms", *("with_" + v for v in PROPERTIES.values()))
        ):
            raise ValueError("Different raw label counts for " + src)
    for split in SPLITS:
        p = parts[split]
        s = stream["splits"][split]
        e = elements["splits"][split]
        expected = dict(
            frames=p["frames"],
            atoms=p["sites"],
            distinct=p["first"],
            first_within_source=p["first_within_source"],
            forces=p["force_frames"],
            reference=p["ani_reference"],
            changed=p["changed"],
        )
        if (
            expected != s["totals"]
            or [p["axis", a] for a in range(4)] != e["periodic_axes"]
            or any(p[k] != v for k, v in e["totals"].items())
            or any(p["source", src] != s["sources"].get(src, 0) for src in raw["sources"])
            or any(
                p[h, k] != e["by_composition"][c][k]
                for (h, c), k in product(
                    (("C", "C"), ("CH", "C_and_H")), ("frames", "force_frames")
                )
            )
        ):
            raise ValueError("Inconsistent physical split " + split)
    return dict(
        snapshot=pin,
        cells=len(rows),
        properties=PROPERTIES,
        by_labels={
            s: {m: dict(groups[s, m]) for m in MASKS if (s, m) in groups} for s in ("all", *SPLITS)
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit", type=Path, default=Path("reports"))
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    if any(f.resolve().is_relative_to(a.snapshot.resolve()) for f in (a.work, a.out)):
        p.error("Keep working files separate from the source snapshot")
    pa.set_cpu_count(1)
    rows = []
    for split in SPLITS:
        path = a.work / (split + ".csv")
        stamp = path.with_suffix(".json")
        plan = dict(snapshot=a.sha256, split=split, scan=digest(Path(__file__)))
        if not stamp.exists():
            save(path, scan(a.snapshot, a.sha256, split))
            atomic_json(stamp, dict(**plan, sha256=digest(path)))
        if load(stamp) != dict(**plan, sha256=digest(path)):
            p.error("Use an empty work directory after changing inputs or code")
        rows.extend(read(path))
    summary = inventory(rows, a.sha256, a.audit)
    save(a.out / TABLE, rows)
    atomic_json(a.out / "label-coverage.json", dict(**summary, sha256=digest(a.out / TABLE)))
    print(len(rows), "joint label groups")
