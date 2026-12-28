"""Publish the fixed loads and extra relaxations. Rebuild comparisons from three public editions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import fixed_balance
import pyarrow as pa
import pyarrow.parquet as pq
import relax
import relax_results
import seat
import seat_package

from atompile.fetch import digest
from atompile.integrity import verify
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.tournament import fingerprint, save
from nanollm.rival import loading, relaxation
from nanollm.rival import seat_tables as tables
from nanollm.workshop import fixed_load, permanent

NAME = "gear-balance"
DEST = Path("artifacts/experiments") / NAME
CARD = Path("cards") / f"{NAME}.md"
REPORT = Path("reports") / f"{NAME}-dataset.json"
AUDIT = Path("reports") / f"{NAME}-audit.json"
EXTRA = {"static": "static_relaxed", "fixed": "fixed_relaxed"}

LINKS = pa.schema(
    dict(
        id=pa.int32(),
        parent_edition=pa.string(),
        parent_split=pa.string(),
        parent_id=pa.int32(),
        parent_arrays=pa.string(),
        arrays=pa.string(),
        passed=pa.bool_(),
        failed=pa.list_(pa.string()),
        prior_evaluations=pa.int32(),
        additional_evaluations=pa.int32(),
        additional_iterations=pa.int32(),
        free_before_ev_a=pa.float64(),
        free_after_ev_a=pa.float64(),
        max_shift_a=pa.float64(),
        potential_drop_ev=pa.float64(),
        extra_angle_rad=pa.float64(),
        stop=pa.string(),
    )
)


def provenance():
    items = {
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        "static-load.json": loading.CONFIG,
        "static-relax.json": relaxation.CONFIG,
        "fixed-load.json": fixed_load.CONFIG,
        "permanent.json": permanent.CONFIG,
    }
    for p in (
        fixed_load.PLAN,
        fixed_load.AUDIT,
        permanent.SEAL,
        relax_results.PAIRED,
        fixed_balance.OUT,
        fixed_balance.SENSITIVITY,
        relax_results.OUT,
        *(p for g in EXTRA for p in relax.paths(g)[1:]),
    ):
        items["reports/" + p.name] = p
    return items


def commands():
    modules = (
        fixed_balance,
        relax,
        relax_results,
        seat_package,
        tables,
        fixed_load,
        relaxation,
        fixed_balance.motion,
    )
    return {Path(m.__file__).name: digest(Path(m.__file__)) for m in modules}


def parents():
    return {
        "static-load": relaxation.settings()["published"],
        "fixed-gears": seat.read(fixed_balance.OUT)["moving"],
    }


def link(row, job, solver, detail, edition):
    if (
        detail["restart"] != row["id"]
        or detail["split"] != job["split"]
        or detail["trial"] != job["trial"]
        or detail["failed"] != row["failed"]
        or job["arrays"] != solver["previous"]
    ):
        raise ValueError("Restart was attached to the wrong trial")
    return dict(
        id=row["id"],
        parent_edition=edition,
        parent_split=job["split"],
        parent_id=job["trial"],
        parent_arrays=job["arrays"],
        arrays=row["arrays"],
        passed=row["passed"],
        failed=row["failed"],
        prior_evaluations=solver["prefix"],
        additional_evaluations=solver["extra"],
        additional_iterations=solver["iterations"],
        free_before_ev_a=detail["original"],
        free_after_ev_a=detail["current"],
        max_shift_a=detail["max_shift_a"],
        potential_drop_ev=detail["drop_ev"],
        extra_angle_rad=detail["delta_rad"],
        stop=detail["stop"],
    )


def stage_split(pkg, split, root, book, report=None):
    chunk = []
    links = []
    jobs = book["study"]["jobs"]
    for i, key, args in seat.tasks(book):
        row, frame, arrays = seat.collect(root / f"trial-{i:04}", key, args)
        data = tables.encode(i, jobs[i]["labels"], args, row, frame, arrays)
        chunk.append(data)
        if report is not None:
            edition = "static-load" if book["group"] == "static" else NAME
            links.append(
                link(data[0], jobs[i], row["receipt"]["solver"], report["records"][i], edition)
            )
        if len(chunk) == 16 or i + 1 == len(jobs):
            seat_package.store(pkg, i // 16, split, chunk)
            chunk = []
    if links:
        path = pkg.path.parent / "continuations.parquet"
        table = pa.Table.from_pylist(links, schema=LINKS)
        pq.write_table(table, path, compression="zstd")
        if not pq.ParquetFile(path).read().equals(table):
            raise ValueError("Imprecise continuation table")
        pkg.table("continuations", split, path, rows=len(links))
        path.unlink()


def prepare(folder):
    pkg = Package(folder)
    for name, src in provenance().items():
        pkg.add(src, "provenance/" + name)
    plan, _ = fixed_balance.inputs()
    stage_split(pkg, "fixed", fixed_load.ROOT, plan)
    for group, split in EXTRA.items():
        root, path, _ = relax.paths(group)
        report = seat.read(relax_results.OUT if group == "static" else fixed_balance.SENSITIVITY)
        stage_split(pkg, split, root, seat.read(path), report)
    fields = {k: turn_live.CAD[k] for k in joint.KEYS}
    pkg.finish(CARD, "AtomPile Gear Balance", "trials", fields)
    return dict(
        **verify(folder, sha256=digest(folder / "manifest.json")),
        counts=dict(pkg.totals),
        parents=parents(),
        code=digest(Path(__file__)),
        scripts=commands(),
        card=digest(CARD),
    )


def read_trial(item, book, i, key, args):
    if item.trial["id"] != i:
        raise ValueError("Changed trial order")
    labels = book["study"]["jobs"][i]["labels"]
    return item.verify(labels, args, key)


def fixed_parent(data, plan, job, args):
    i = job["trial"]
    (item,) = tables.measurements(data, "fixed", offset=i, take=1)
    old = read_trial(item, plan, i, fingerprint(plan), args)
    return old, item.arrays


def reconstruct(group, archive, source, plan, book):
    current = EXTRA[group]
    count = len(book["study"]["jobs"])
    if count == 0:
        return []
    pairs = []
    linked = [r for b in archive.batches("continuations", current) for r in b.to_pylist()]
    expected = []
    for item, (i, key, args) in zip(
        tables.measurements(archive, current), seat.tasks(book), strict=True
    ):
        job = book["study"]["jobs"][i]
        record = read_trial(item, book, i, key, args)
        if group == "static":
            original = relax.original(source, job, args)
            edition = "static-load"
        else:
            original = fixed_parent(archive, plan, job, args)
            edition = NAME
        sealed = record, item.arrays
        detail = relax_results.difference(original, sealed, book, i)
        expected.append(link(item.trial, job, record["receipt"]["solver"], detail, edition))
        pairs.append((original, sealed))
    if expected != linked:
        raise ValueError("Continuation did not reconstruct from the parent data")
    return pairs


def audit(folder, pin, root):
    info = verify(folder, sha256=pin)
    archive = Snapshot(folder, sha256=pin)
    for name, src in provenance().items():
        if digest(folder / "provenance" / name) != digest(src):
            raise ValueError("Different provenance or comparison")
    required = parents()
    source, moving = (
        Snapshot(root / k, sha256=required[k]) for k in ("static-load", "fixed-gears")
    )
    plan, doc = fixed_balance.inputs()
    failed = fixed_balance.chances(plan, doc, moving)
    rows = {"fixed": []}
    for item, (i, key, args) in zip(
        tables.measurements(archive, "fixed"), seat.tasks(plan), strict=True
    ):
        read_trial(item, plan, i, key, args)
        # The signed plan uses integer radii. Verify each value and restore
        # its original JSON type after reading the float64 column.
        if item.trial["core_a"] != args[-1]:
            raise ValueError("Different core radius")
        rows["fixed"].append(dict(item.trial, core_a=args[-1]))
    first = fixed_balance.summary(plan, seat.read(fixed_load.AUDIT), rows, moving.sha256, failed)
    if first != seat.read(fixed_balance.OUT):
        raise ValueError("Different initial comparison")
    results = {"fixed": fingerprint(first)}
    counts = {"fixed": len(rows["fixed"])}
    for group, split in EXTRA.items():
        _, schedule, proof = relax.paths(group)
        book = seat.read(schedule)
        pairs = reconstruct(group, archive, source, plan, book)
        if group == "static":
            result = relax_results.static_report(
                book,
                seat.read(proof),
                relax.earlier(source),
                pairs,
                seat.read(relax_results.PAIRED),
            )
            expected = relax_results.OUT
        else:
            result = fixed_balance.sensitivity(
                plan, first, book, seat.read(proof), rows, pairs, failed
            )
            expected = fixed_balance.SENSITIVITY
        if result != seat.read(expected):
            raise ValueError("Different numerical sensitivity")
        if pairs:
            counts[split] = len(pairs)
        results[split] = fingerprint(result)
    if archive.counts != {
        "trials": counts,
        "atoms": counts,
        "continuations": {k: n for k, n in counts.items() if k != "fixed"},
    }:
        raise ValueError("Missing or additional records")
    return dict(snapshot=info, parents=required, results=results, counts=archive.counts)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "audit"))
    cli.add_argument("--folder", type=Path, default=DEST)
    cli.add_argument("--parents", type=Path, default=DEST.parent)
    cli.add_argument("--sha256")
    cli.add_argument("--verify", action="store_true")
    opt = cli.parse_args()
    if opt.action == "build":
        if (
            opt.sha256
            or opt.verify
            or opt.folder.exists()
            or opt.folder.is_symlink()
            or REPORT.exists()
        ):
            cli.error("Build in an unused release folder and report")
        opt.folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=opt.folder.parent) as tmp:
            folder = Path(tmp) / NAME
            receipt = prepare(folder)
            folder.rename(opt.folder)
        save(REPORT, receipt)
        print(receipt["sha256"])
        return
    if not opt.sha256 or opt.verify and not AUDIT.exists():
        cli.error("Use the manifest digest and verify only a completed audit")
    report = audit(opt.folder, opt.sha256, opt.parents)
    save(AUDIT, report)
    print(report["counts"])


if __name__ == "__main__":
    main()
