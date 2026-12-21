"""Rebuild contact observations from the six original CADs, without the static field table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import field_summary as source
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import parts, turn_live
from nanollm.gears.tournament import fingerprint

cf = source.cf
ROOT = Path("runs/field-cad")


def sample(k, all_rows):
    """Keep the center and two corners on every gear index for the small check."""
    return all_rows or k in ((0, 0), (12, 6), (24, 12))


def direct(mesh, x, y, j):
    """Rotate the atoms to the specified absolute poses and call the contact kernel."""
    grid = cf.Grid(mesh, cf.CLOCKS[j])
    raw = cf.scan(grid, grid.span[x], cf.AXIAL[y])
    return cf.reduce(raw, mesh.ratio)


def one(mesh, x, y, j, root, expected):
    """Persist one fixed-point vector so a full check can resume after interruption."""
    row = root / mesh.key / f"{x:02}-{y:02}-{j}.json"
    stamp = dict(context=root.name, mesh=mesh.key, span_id=x, axial_id=y, register_id=j)
    if row.exists():
        d = json.loads(row.read_bytes())
        rec = d["record"]
        values = rec["millionths"]
        if (
            rec != dict(**stamp, millionths=values)
            or fingerprint(rec) != d["sha256"]
            or not isinstance(values, list)
            or len(values) != cf.WIDTH
            or any(type(n) is not int or abs(n) > 2 * cf.SCALE for n in values)
        ):
            raise ValueError("Different field checkpoint")
        data = np.array(values, dtype=np.int32)
    else:
        data = direct(mesh, x, y, j)
        rec = dict(**stamp, millionths=data.tolist())
        atomic_json(row, dict(record=rec, sha256=fingerprint(rec)))
    return np.abs(data - expected), fingerprint(rec)


def run(root, exhaustive):
    fields = source.check(source.DEST, source.REPORT)
    original = json.loads(source.REPORT.read_bytes())
    pins = dict(
        table=digest(source.DEST),
        parent=digest(source.REPORT),
        script=digest(Path(__file__)),
        kernel=digest(parts.LIBRARY),
        source=digest(Path(parts.__file__)),
        cad=turn_live.CAD,
    )
    run_id = fingerprint(pins)
    dest = root / run_id
    if dest.resolve().is_relative_to(source.DEST.parent.resolve()):
        raise ValueError("Keep replay files separate")
    results = {}
    for i, key in enumerate(cf.PAIRS):
        with TemporaryDirectory() as work:
            turn_live.setup(Path(work), key)
            mesh = parts.Mesh.parse(key, Path(work) / parts.REFERENCE)
        for rotor in (mesh.driver, mesh.follower):
            if rotor.origin != original["cad"][rotor.key]:
                raise ValueError("Wrong CAD model")
        diffs = []
        hashes = []
        for x in range(cf.SHAPE[1]):
            for y in range(cf.SHAPE[2]):
                if not sample((x, y), exhaustive):
                    continue
                for j in range(len(cf.CLOCKS)):
                    d, h = one(mesh, x, y, j, dest, fields.data[i, x, y, j])
                    diffs.append(d)
                    hashes.append(h)
            if exhaustive and (x + 1) % 5 == 0:
                print(key, len(diffs), "mountings", int(np.max(diffs)), "millionths", flush=True)
        errors = np.array(diffs)
        n = len(diffs)
        results[key] = dict(
            rows=n,
            poses=n * len(cf.Grid(mesh, 0).turn) * len(cf.PHASES),
            scalars=errors.size,
            changed=int(np.count_nonzero(errors)),
            max_delta=int(errors.max()),
            sha256=fingerprint(hashes),
        )
        print(key, results[key], flush=True)
    sums = {k: sum(d[k] for d in results.values()) for k in ("rows", "poses", "scalars", "changed")}
    if exhaustive and sums["poses"] != original["poses"]:
        raise ValueError("Different angle count")
    return dict(
        **pins,
        context=run_id,
        exhaustive=exhaustive,
        meshes=results,
        **sums,
        max_delta=max(r["max_delta"] for r in results.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all", action="store_true", help="Rebuild every angle for all 9750 mountings")
    p.add_argument("--cache", type=Path, default=ROOT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = run(args.cache, args.all)
    if args.out:
        if args.out.exists():
            if data != json.loads(args.out.read_bytes()):
                raise ValueError("Changed CAD verification report")
        else:
            atomic_json(args.out, data)
    print(data["rows"], data["poses"], data["scalars"], data["changed"], data["max_delta"])
    if data["max_delta"] > 2:
        raise ValueError("Changed a contact measurement by more than two millionths")
