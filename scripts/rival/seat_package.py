"""Export static torque equilibria and scores, then replay them from the tables."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import repair_loads as extra
import seat
import seat_results as results

from atompile.fetch import digest
from atompile.integrity import verify
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.tournament import fingerprint, save
from nanollm.rival import loading as ex
from nanollm.rival import seat_tables as tables

CARD = Path("cards/static-load.md")
DEST = Path("artifacts/experiments/static-load")
REPORT = Path("reports/static-load-dataset.json")
AUDIT = Path("reports/static-load-audit.json")


def inputs():
    return {
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        "rivals.json": ex.g.CONFIG,
        "candidates.json": ex.CANDIDATES,
        "finalists.json": ex.FINALISTS,
        "settings.json": ex.CONFIG,
        "schedule.json": seat.OUT,
        "check.json": seat.AUDIT,
        "results.json": results.REPORT,
        "pilot.json": seat.PILOT,
    }


def pilot():
    return fingerprint(dict(diagnostic=ex.identity()))


def pack_rows(root, plan):
    data = plan["study"]
    opening = ex.opening()
    row, frame, fields = seat.collect(root / "pilot", pilot(), opening)
    if row != seat.read(seat.PILOT):
        raise ValueError("Different pilot data")
    yield "diagnostic", tables.encode(0, ["pilot"], opening, row, frame, fields)
    varied = []
    for i, key, args in seat.tasks(plan):
        row, frame, arrays = seat.collect(root / f"trial-{i:04}", key, args)
        names = tables.roles(data, data["jobs"][i]["candidate"])
        yield "test", tables.encode(i, names, args, row, frame, arrays)
        varied.append(row)
    if results.summary(plan, seat.read(seat.AUDIT), varied) != seat.read(results.REPORT):
        raise ValueError("Different observation panel")


def store(pkg, index, split, items):
    for pos, (config, schema) in enumerate((("trials", tables.TRIAL), ("atoms", tables.ATOMS))):
        table = pa.Table.from_pylist([pair[pos] for pair in items], schema=schema)
        path = pkg.path.parent / f"{config}-{index:04}.parquet"
        pq.write_table(table, path, compression="zstd", row_group_size=4, use_dictionary=False)
        if not pq.ParquetFile(path).read().equals(table):
            raise ValueError("Imprecise table round trip")
        pkg.table(config, split, path, rows=len(items))
        path.unlink()


def repair_files():
    from nanollm.workshop import assess, study

    return dict(
        repair_settings=extra.exp.CONFIG,
        repair_schedule=extra.PLAN,
        repair_check=extra.AUDIT,
        repair_results=extra.OUT,
        repair_selection=assess.SEAL,
        repair_plan=study.CONFIG,
        controls_plan=extra.exp.repair.CONFIG,
        controls_selection=extra.exp.CONTROLS,
    )


def additional(pkg, plan, root):
    for name, path in repair_files().items():
        pkg.add(path, f"provenance/{name}.json")
    staged_rows = []
    observed = []
    for i, key, args in seat.tasks(plan):
        row, frame, arrays = seat.collect(root / f"trial-{i:04}", key, args)
        labels = plan["study"]["jobs"][i]["labels"]
        observed.append(row)
        staged_rows.append(tables.encode(i, labels, args, row, frame, arrays))
        if len(staged_rows) == 16:
            store(pkg, i // 16, "repair", staged_rows)
            staged_rows = []
    if staged_rows:
        store(pkg, len(observed) // 16, "repair", staged_rows)
    measured = extra.summary(plan, seat.read(extra.AUDIT), observed)
    if measured != seat.read(extra.OUT):
        raise ValueError("Changed language policy measurement")
    return measured["vectors"]


def recover_repairs(db, plan):
    for name, source in repair_files().items():
        if digest(source) != digest(db.root / "provenance" / f"{name}.json"):
            raise ValueError("Changed repair provenance")
    observations = []
    for item, (i, key, args) in zip(
        tables.measurements(db, "repair"), seat.tasks(plan), strict=True
    ):
        roles = plan["study"]["jobs"][i]["labels"]
        observations.append(item.verify(roles, args, key))
    measured = extra.summary(plan, seat.read(extra.AUDIT), observations)
    if measured != seat.read(extra.OUT):
        raise ValueError("Different comparison of repairs")
    return dict(
        rows=len(observations),
        observations=fingerprint(observations),
        comparison=fingerprint(measured),
        vectors=measured["vectors"],
    )


def staged(dest, root, plan, repairs=None, repair_root=extra.exp.ROOT):
    pkg = Package(dest)
    for name, path in inputs().items():
        pkg.add(path, "provenance/" + name)
    chunk = []
    part = 0
    for split, row in pack_rows(root, plan):
        if split == "diagnostic":
            store(pkg, 0, split, [row])
        else:
            chunk.append(row)
            if len(chunk) == 16:
                store(pkg, part, split, chunk)
                part += 1
                print(part * 16, "installed loads", flush=True)
                chunk = []
    if chunk:
        store(pkg, part, "test", chunk)
    report = seat.read(results.REPORT)
    fields = {k: turn_live.CAD[k] for k in joint.KEYS}
    fields["VECTORS"] = f"{report['vectors']:,}"
    details = {}
    fields["REPAIRS"] = ""
    if repairs is not None:
        vectors = additional(pkg, repairs, repair_root)
        details.update(repair_schedule=fingerprint(repairs), repair_vectors=vectors)
        fields["REPAIRS"] = (
            Path("cards/static-repairs.md").read_text().strip().replace("{{TOTAL}}", f"{vectors:,}")
        )
    pkg.finish(CARD, "AtomPile Static Load", "trials", fields)
    pin = digest(dest / "manifest.json")
    return dict(
        **verify(dest, sha256=pin),
        counts=dict(pkg.totals),
        schedule=fingerprint(plan),
        code=digest(Path(__file__)),
        reader=digest(Path(tables.__file__)),
        vectors=report["vectors"],
        **details,
    )


def audit(path, pin, plan, repairs=None):
    info = verify(path, sha256=pin)
    db = Snapshot(path, sha256=pin)
    for name, source in inputs().items():
        if digest(source) != digest(path / "provenance" / name):
            raise ValueError("Different provenance")
    expected = {"test", "diagnostic"} | ({"repair"} if repairs is not None else set())
    if set(db.counts) != {"atoms", "trials"} or any(set(v) != expected for v in db.counts.values()):
        raise ValueError("Different static load splits")
    details = {} if repairs is None else dict(repairs=recover_repairs(db, repairs))
    (demo,) = tables.measurements(db, "diagnostic")
    if demo.verify(["pilot"], ex.opening(), pilot()) != seat.read(seat.PILOT):
        raise ValueError("Pilot recovery failed")
    rows = []
    study = plan["study"]
    for item, (i, key, args) in zip(tables.measurements(db), seat.tasks(plan), strict=True):
        names = tables.roles(study, study["jobs"][i]["candidate"])
        rows.append(item.verify(names, args, key))
        if len(rows) % 16 == 0:
            print(len(rows), "recovered", flush=True)
    measured = results.summary(plan, seat.read(seat.AUDIT), rows)
    if measured != seat.read(results.REPORT):
        raise ValueError("Comparison differs after reading tables")
    return dict(
        snapshot=info,
        rows=len(rows),
        observations=fingerprint(rows),
        comparison=fingerprint(measured),
        vectors=measured["vectors"],
        **details,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("build", "audit"))
    cli.add_argument("--selection-sha256", required=True)
    cli.add_argument("--repair-sha256")
    cli.add_argument("--control-sha256")
    cli.add_argument("--repair-root", type=Path, default=extra.exp.ROOT)
    cli.add_argument("--sha256", help="Dataset manifest SHA-256 for audit")
    cli.add_argument("--dest", type=Path, default=DEST)
    cli.add_argument("--root", type=Path, default=ex.DATA)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    plan = seat.prepared(args.selection_sha256)
    if bool(args.repair_sha256) != bool(args.control_sha256):
        cli.error("Include both repair selections or neither")
    repairs = (
        extra.prepared(args.repair_sha256, args.control_sha256) if args.repair_sha256 else None
    )
    if args.command == "audit":
        if not args.sha256:
            cli.error("Supply --sha256 before auditing")
        checked = audit(args.dest, args.sha256, plan, repairs)
        if args.verify:
            if seat.read(AUDIT) != checked:
                raise ValueError("Different audit")
        else:
            save(AUDIT, checked)
        print(AUDIT, digest(AUDIT))
    else:
        if args.verify or args.sha256 or args.dest.exists() or args.dest.is_symlink():
            cli.error("Choose a fresh destination for build")
        args.dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.dest.parent) as scratch:
            folder = Path(scratch) / "snapshot"
            report = staged(folder, args.root, plan, repairs, args.repair_root)
            if args.dest.exists() or args.dest.is_symlink():
                raise FileExistsError("Destination occupied")
            folder.rename(args.dest)
        save(REPORT, report)
        print(digest(args.dest / "manifest.json"))


if __name__ == "__main__":
    main()
