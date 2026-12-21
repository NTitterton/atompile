"""Audit the refined free-idler trials and separate step sensitivity from endurance."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter
from pathlib import Path

import idler_refine as ref

from atompile.fetch import atomic_json, digest

ARCHIVE = "idler-refinement-runs.json.gz"
TABLE = "idler-refinement.csv"
REPORT = "idler-refinement.json"


def group(rows, k):
    records = {r["trial"]["case"]: r["result"] for r in rows if r["trial"]["setting"] == k}
    if len(records) != 32 or sorted(records) != list(range(32)):
        raise ValueError("Missing installation")
    return records


def passed(records):
    return {i for i, r in records.items() if r["admissible"]}


def change(before, after):
    if (
        not before
        or before.keys() != after.keys()
        or any(
            a["request"] != after[i]["request"] or a["initial"] != after[i]["initial"]
            for i, a in before.items()
        )
    ):
        raise ValueError("Changed start or command")
    first, last = passed(before), passed(after)
    common = first & last
    altered = first ^ last
    flips = Counter()
    for i in sorted(altered):
        flips.update(set(before[i]["failures"]) ^ set(after[i]["failures"]))
    differences = {}
    for key in (
        "peak_reaction_nn",
        "late_throughput",
        "delivery_fraction",
        "energy_error_fraction",
    ):
        d = [
            abs(a[key] - after[i][key])
            for i, a in before.items()
            if a[key] is not None and after[i][key] is not None
        ]
        differences[key] = dict(
            pairs=len(d),
            mean_abs=math.fsum(d) / len(d) if d else None,
            max_abs=max(d, default=None),
        )
    return dict(
        retained=sorted(common),
        lost=sorted(first - last),
        gained=sorted(last - first),
        changed=len(altered),
        limits=dict(sorted(flips.items())),
        delta=math.fsum(after[i]["credit"] - a["credit"] for i, a in before.items()) / len(before),
        common_delta=math.fsum(after[i]["credit"] - before[i]["credit"] for i in common)
        / len(common)
        if common
        else None,
        changes=differences,
    )


def sensitivity(sets):
    a, b, c = sets
    x, y, z = map(passed, sets)
    by_gate = {}
    for key in ("support", "clearance", "settled", "throughput", "phase", "energy"):
        by_gate[key] = [sum(key in row["failures"] for row in cells.values()) for cells in sets]
    return dict(
        steps=[r[0]["dt_ps"] for r in sets],
        passed=list(map(len, (x, y, z))),
        all=sorted(x & y & z),
        some=sorted((x | y | z) - (x & y & z)),
        never=sorted(set(a) - (x | y | z)),
        limits=by_gate,
        first=change(a, b),
        second=change(b, c),
        endpoints=change(a, c),
    )


def analyze(bundle, archive, stock):
    if tuple(archive) != ref.STAGES:
        raise ValueError("Both phases are required")
    spec, cfg, _, _, original = bundle
    flat = []
    records = {}
    for key, data in archive.items():
        ref.verified(bundle, key, data, stock)
        records[key] = data["rows"]
        for record in data["rows"]:
            flat.append(
                dict(
                    **ref.audit.flatten(record), one_turn=record["earlier"], prefix=record["prefix"]
                )
            )
    fine, long = records["fine"], records["duration"]
    paired = ref.audit.compare(fine, cfg)
    prior = [
        [r for r in original["rows"] if r["trial"]["dt"] == dt] for dt in spec["baseline"]["dt_ps"]
    ]
    series = {}
    for k, _ in spec["baseline"]["settings"]:
        series[str(k)] = sensitivity([group(records, k) for records in (*prior, fine)])
    k = spec["duration"]["settings"][0][0]
    continued = group(long, k)
    initial = group(prior[-1], k)
    if any(r["prefix"] is None for r in long):
        raise ValueError("Missing one-turn comparison")
    duration = dict(
        counts=ref.audit.stats(list(continued.values())),
        versus_one=change(initial, continued),
        by_command={
            name: ref.audit.stats([r["result"] for r in long if r["trial"]["condition"] == name])
            for name in sorted({r["trial"]["condition"] for r in long})
        },
        passed=sorted(passed(continued)),
        matched=len(long),
        pass_every_check=sorted(set(series[str(k)]["all"]) & passed(continued)),
    )
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(flat)
    summary = dict(
        plan=ref.PIN,
        parent=spec["parent"],
        runs=len(flat),
        steps=sum(x["steps"] for x in flat),
        fine=paired,
        sensitivity=series,
        duration=duration,
        max_contact_delta=max(x["contact_error"] for x in flat if x["contact_error"] is not None),
    )
    return summary, f.getvalue().encode()


def build(folder, parent, root, *, verify=False, stock=None):
    bundle = ref.inputs(parent)
    path = folder / ARCHIVE
    if verify:
        archive = json.loads(gzip.decompress(path.read_bytes()))
    else:
        archive = {k: ref.original.read(root / (k + ".json")) for k in ref.STAGES}
    summary, csv_bytes = analyze(bundle, archive, stock)
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as g:
            g.write(json.dumps(archive, separators=(",", ":"), allow_nan=False).encode())
        (folder / TABLE).write_bytes(csv_bytes)
    summary.update(archive=digest(path), table=digest(folder / TABLE))
    if not verify:
        atomic_json(folder / REPORT, summary)
    if ref.original.read(folder / REPORT) != summary or (folder / TABLE).read_bytes() != csv_bytes:
        raise ValueError("Inconsistent step sensitivity reports")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ref.ROOT)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--snapshot", type=Path, default=ref.original.fields.PARENT)
    p.add_argument("--contacts", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(args.out.resolve().is_relative_to(x.resolve()) for x in (args.snapshot, args.root)):
        p.error("Keep output separate from simulations and the snapshot")
    stock = ref.original.fields.Stock(args.snapshot) if args.contacts else None
    item = build(args.out, args.reports, args.root, verify=args.verify, stock=stock)
    print(item["runs"], item["steps"], item["fine"]["delta"], item["fine"]["interval"])
    print(item["duration"]["counts"])
