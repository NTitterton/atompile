"""Build or audit the standalone assembly prediction and diagnostic fragment tables."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import bevel_force_results as results
import bevel_patch_results as checks
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.bevel import crosscheck as cc
from nanollm.bevel import force_stats, geometry, patches, relaxed
from nanollm.bevel import forcecheck as fc
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint, save

DEST = Path("artifacts/experiments/bevel-forces")
CARD = Path("cards/bevel-forces.md")
REPORT = Path("reports/bevel-forces-dataset.json")
AUDIT = Path("reports/bevel-forces-audit.json")
BASE_SOURCES = (
    Path("sources/catalog.json"),
    Path("sources/objects.csv"),
    Path("third_party/Diamond_Machine_Parts.LICENSE"),
    results.PARENT,
    Path("reports/bevel-flex-dataset.json"),
    Path("reports/bevel-force-checks.json"),
    fc.CALIBRATION,
    results.REPORT,
    checks.REPORT,
    checks.ARCHIVE,
    fc.PROTOCOL,
    checks.base.CONFIG,
)


def target(path):
    name = path.stem + "-plan.json" if path.parent == Path("configs") else path.name
    return "provenance/" + name


def store(pkg, config, table, part=0, split="test"):
    if isinstance(table, list):
        raw = table
        table = pa.Table.from_pylist(raw)
        if table.to_pylist() != raw:
            raise ValueError("Irregular observations")
    path = pkg.path.parent / f"{config}-{part:04d}.parquet"
    pq.write_table(
        table,
        path,
        compression="zstd",
        row_group_size=4 if config in ("states", "predictions") else 256,
        use_dictionary=False,
    )
    if not pq.ParquetFile(path).read().equals(table):
        raise ValueError("Arrays did not survive Parquet encoding")
    pkg.table(config, split, path, rows=len(table))
    path.unlink()


def read_json(path):
    return json.loads(path.read_bytes())


def pieces(book, stats):
    """Reconstruct positions plus rigid displacement directions in a second small table."""
    specs = []
    measurements = []
    for key in checks.GEOMETRIES:
        spec = book["inputs/" + key]
        z, x, axis, ids = checks.base.records(spec)
        topo = spec["topology"]
        specs.append(
            dict(
                key=key,
                state_id=book["inputs/index"]["source"]["state_id"],
                name=spec["name"],
                depth=spec["depth"],
                numbers=z.tolist(),
                positions_angstrom=x.ravel().tolist(),
                axis=axis.tolist(),
                move=ids,
                source=topo["source"],
                caps=topo["caps"],
                edges=topo["edges"],
                gap_angstrom=spec["distance_angstrom"],
                closest_cap_angstrom=spec["closest_cap_angstrom"],
                origin=book["inputs/index"]["files"][key],
            )
        )
        for model in checks.names(key):
            mid, minus, plus = [book[f"{model}/{key}-{p}"] for p in ("mid", "minus", "plus")]
            rec = stats["measurements"][key][model]
            for j in range(rec["members"]):
                neural = model.startswith("aimnet")
                measurements.append(
                    dict(
                        key=key,
                        method=model,
                        member=j,
                        origin=mid["recipe"]["origin"],
                        energy_ev=mid["energy_ev"][j],
                        minus_ev=minus["energy_ev"][j],
                        plus_ev=plus["energy_ev"][j],
                        step_angstrom=plus["recipe"]["step"],
                        forces_ev_a=np.array(mid["force_ev_a"][j]).ravel().tolist(),
                        net_charge_e=mid["net_charge_e"][j] if neural else None,
                        max_charge_e=mid["max_charge_e"][j] if neural else None,
                        analytic_ev_a=rec["analytic_ev_a"][j],
                        from_energy_ev_a=rec["from_energy_ev_a"][j],
                        error_ev_a=rec["errors_ev_a"][j],
                        limit_ev_a=rec["limit_ev_a"],
                        passed=j not in rec["failed_members"],
                        group_passed=rec["interpret"],
                        min_gap_ev=rec.get("min_gap_ev"),
                        dispersion_ev=mid.get("dispersion_ev"),
                        dispersion_ev_a=rec.get("dispersion_ev_a"),
                    )
                )
    return specs, measurements


def summary(row):
    return dict(**row["state"], **{k: v for k, v in row.items() if k != "state"})


def chunk(pkg, part, batch):
    store(
        pkg, "states", pa.Table.from_pylist([q.parent() for q in batch], schema=relaxed.STATE), part
    )
    store(
        pkg,
        "predictions",
        pa.Table.from_pylist([q.row() for q in batch], schema=cc.PREDICTIONS),
        part,
    )


def build(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh destination")
    db = fc.inputs()
    book = json.loads(gzip.decompress(checks.ARCHIVE.read_bytes()))
    cold = next(
        frame
        for frame in relaxed.frames(db, offset=1144)
        if frame.info["state_id"] == fc.settings()["checks"]["cold_id"]
    )
    details = read_json(checks.REPORT)
    compare_lock(details, checks.analyze(book, db))
    measured = read_json(results.REPORT)
    receipt = read_json(fc.RUNS / "receipt.json")
    rows = []
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pkg = Package(Path(tmp) / "snapshot")
        sites, bonds = relaxed.reference()
        store(pkg, "sites", sites)
        store(pkg, "bonds", bonds)
        batch = []
        for i, (frame, arrays) in enumerate(results.predictions(db, fc.RUNS, fc.CALIBRATION)):
            rows.append(force_stats.state(frame, *arrays))
            batch.append(cc.Prediction(frame, *arrays))
            if len(batch) == 32:
                chunk(pkg, i // 32, batch)
                batch.clear()
                print(len(rows), "assembly states", flush=True)
        if batch:
            chunk(pkg, len(rows) // 32, batch)
        compare_lock(
            measured, results.report(rows, receipt, results.runner.identity(fc.CALIBRATION))
        )
        store(pkg, "diagnostics", [summary(v) for v in rows])
        source = dict(
            cold.info, positions_angstrom=cold.positions.ravel(), forces_ev_a=cold.forces.ravel()
        )
        store(
            pkg, "states", pa.Table.from_pylist([source], schema=relaxed.STATE), split="diagnostic"
        )
        specs, pred = pieces(book, details)
        store(pkg, "fragments", specs, split="diagnostic")
        store(pkg, "derivatives", pred, split="diagnostic")
        for path in BASE_SOURCES:
            pkg.add(path, target(path))
        pkg.finish(
            CARD,
            "AtomPile Bevel Forces",
            "diagnostics",
            dict(SOURCE=geometry.RAW, VECTORS=f"{measured['vectors']:,}"),
        )
        result = verify(pkg.path, sha256=digest(pkg.path / "manifest.json"))
        result.update(
            counts=dict(pkg.totals),
            predictions=receipt["outputs"],
            source=fc.settings()["source"]["manifest"],
            fragments=details["archive"],
            command=digest(Path(__file__)),
            reader=digest(Path(cc.__file__)),
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Destination occupied")
        pkg.path.rename(dest)
    return result


def audit(root, pin):
    info = verify(root, sha256=pin)
    db = Snapshot(root, sha256=pin)
    for path in BASE_SOURCES:
        if digest(path) != digest(root / target(path)):
            raise ValueError("Changed provenance")

    def records(name, split="test"):
        return pa.Table.from_batches(list(db.batches(name, split)))

    sites, bonds = relaxed.reference()
    if not records("sites").equals(sites) or not records("bonds").equals(bonds):
        raise ValueError("Changed topology")
    rows = []
    for q in cc.predictions(db):
        rows.append(force_stats.state(q.frame, q.energy, q.forces, q.charges))
    stats = read_json(root / target(results.REPORT))
    compare_lock(records("diagnostics").to_pylist(), [summary(row) for row in rows])
    compare_lock(
        stats, results.report(rows, stats["predictions"], results.runner.identity(fc.CALIBRATION))
    )

    book = json.loads(gzip.decompress((root / target(checks.ARCHIVE)).read_bytes()))
    controls = read_json(root / target(checks.REPORT))
    cold = cc.cold(db)
    cfg = checks.base.settings()
    if (
        book["inputs/index"]["source"] != cold.info
        or controls["archive"] != fingerprint(book)
        or cold.info["array_sha256"] != cfg["sha256"]
    ):
        raise ValueError("Unmatched diagnostic inputs")
    for key in checks.GEOMETRIES:
        name, depth = key.split("-")
        compare_lock(book["inputs/" + key], patches.patch(cfg, name, int(depth), cold.positions))
        for method in checks.names(key):
            _, values = checks.panel(book, key, method)
            compare_lock(controls["measurements"][key][method], values)
    specs, measurements = pieces(book, controls)
    if (
        specs != records("fragments", "diagnostic").to_pylist()
        or measurements != records("derivatives", "diagnostic").to_pylist()
    ):
        raise ValueError("Changed cold measurements")
    return dict(
        dataset=info["sha256"],
        reader=digest(Path(cc.__file__)),
        command=digest(Path(__file__)),
        states=len(rows),
        vectors=stats["vectors"],
        fragments=len(specs),
        derivatives=len(measurements),
        flagged=sum(not m["passed"] for m in measurements),
        models=stats["predictions"]["outputs"],
        contrasts=digest(results.REPORT),
        fragment_archive=controls["archive"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DEST)
    p.add_argument("--sha256")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.sha256:
        result = audit(args.dest, args.sha256)
        save(args.out or AUDIT, result)
    else:
        result = build(args.dest)
        atomic_json(args.out or REPORT, result)
    print(result)


if __name__ == "__main__":
    main()
