"""Repeat unresolved stationary force checks without changing any original record."""

import argparse
import fcntl
import json
import shutil
from contextlib import nullcontext
from pathlib import Path

import fixed_loads
import seat
import seat_results

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint, save
from nanollm.rival import loading, relaxation, seat_tables
from nanollm.workshop import fixed_load

STATIC = Path("artifacts/experiments/static-load")


def paths(group):
    if group not in ("static", "fixed"):
        raise ValueError("Unknown source of initial fields")
    name = group + "-relax"
    return (
        Path("runs") / name,
        Path(f"reports/{name}-plan.json"),
        Path(f"reports/{name}-replay.json"),
    )


def earlier(data):
    """Every public trial on both split tables, including ones that will not be retried."""
    if data.sha256 != relaxation.settings()["published"]:
        raise ValueError("Use the original Static Load release")
    return {
        s: [row for batch in data.batches("trials", s) for row in batch.to_pylist()]
        for s in ("test", "repair")
    }


def fixed_rows(root, plan):
    records = []
    rows = []
    for i, key, args in seat.tasks(plan):
        row, frame, arrays = seat.collect(root / f"trial-{i:04}", key, args)
        records.append(row)
        labels = plan["study"]["jobs"][i]["labels"]
        rows.append(seat_tables.encode(i, labels, args, row, frame, arrays)[0])
    seat_results.verify_records(plan, seat.read(fixed_load.AUDIT), records)
    return {"fixed": rows}


def plan(group, panels):
    expected = {"static": {"test": 280, "repair": 82}, "fixed": {"fixed": 128}}[group]
    if {s: len(rows) for s, rows in panels.items()} != expected:
        raise ValueError("Incomplete parent trial table")
    if relaxation.settings()["fixed"] != fixed_load.PIN:
        raise ValueError("Changed fixed mounting study")
    designs, challenges, jobs = [], [], []
    for split in expected:
        for i, row in enumerate(panels[split]):
            record = json.loads(row["receipt"])
            task = record["task"]
            result = record["receipt"]["result"]
            if (
                i != row["id"]
                or row["failed"] != result["failed"]
                or row["passed"] != result["accepted"]
                or row["status"] != result["status"]
                or row["direction"] != task["sign"]
                or row["core_a"] != task["core_a"]
                or fingerprint(record["receipt"]) != record["content"]
            ):
                raise ValueError("Changed parent trial")
            if not relaxation.eligible(result):
                continue
            jobs.append(
                dict(
                    installation=len(jobs),
                    candidate=len(jobs),
                    sign=task["sign"],
                    core=task["core_a"],
                    split=split,
                    trial=i,
                    record=fingerprint(record),
                    arrays=row["arrays"],
                    labels=row["designs"],
                )
            )
            designs.append(task["build"])
            challenges.append(task["installation"])
    return dict(
        protocol=relaxation.PIN,
        schema=loading.identity(),
        source=digest(Path(relaxation.__file__)),
        driver=digest(Path(__file__)),
        parents=fingerprint(panels),
        group=group,
        study=dict(jobs=jobs, designs=designs, challenges=challenges),
    )


def original(source, job, args):
    idx = job["trial"]
    if job["split"] == "fixed":
        root, book = source
        record, _, old = seat.collect(root / f"trial-{idx:04}", fingerprint(book), args)
    else:
        (item,) = seat_tables.measurements(source, job["split"], offset=idx, take=1)
        record = json.loads(item.trial["receipt"])
        item.verify(job["labels"], args, record["key"])
        old = item.arrays
    if fingerprint(record) != job["record"] or seat_tables.key(old) != job["arrays"]:
        raise ValueError("Different initial positions or measurements")
    return record, old


def run(root, book, source, reserve, *, verify):
    if not verify:
        root.mkdir(parents=True, exist_ok=True)
    for i, key, args in seat.tasks(book):
        folder = root / f"trial-{i:04}"
        job = book["study"]["jobs"][i]
        with (root / f".{i:04}.lock").open("a") if not verify else nullcontext(None) as lock:
            if lock is not None:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
            row, old = original(source, job, args)
            if not verify and not folder.exists():
                if shutil.disk_usage(root).free < reserve * 1e9 + 30e6:
                    raise ValueError("Insufficient reserve")
                body, values = relaxation.calculate(args, row, old)
                seat.write(folder, key, args, body, values)
            result, _, fields = seat.collect(folder, key, args, verify_host=not verify)
            solver = result["receipt"]["solver"]
            relaxation.verify_prefix(old, solver, fields)
            print(
                i,
                job["split"],
                job["trial"],
                solver["extra"],
                result["receipt"]["result"]["failed"],
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("static", "fixed"))
    p.add_argument("action", choices=("plan", "check", "run", "replay", "verify"))
    p.add_argument("--reserve-gb", type=float, default=48)
    p.add_argument("--static-source", type=Path, default=STATIC)
    p.add_argument("--fixed-source", type=Path, default=fixed_load.ROOT)
    a = p.parse_args()
    if not 1 <= a.reserve_gb <= 1e5:
        p.error("Use a positive disk reserve")
    root, schedule, audit = paths(a.group)
    if a.group == "static":
        source = Snapshot(a.static_source, sha256=relaxation.settings()["published"])
        rows = earlier(source)
    else:
        source = a.fixed_source, fixed_loads.prepared(fixed_load.settings()["permanent"])
        rows = fixed_rows(*source)
    book = plan(a.group, rows)
    if a.action == "plan":
        save(schedule, book)
    if seat.read(schedule) != book:
        raise ValueError("Changed continuation plan")
    print(schedule, digest(schedule), len(book["study"]["jobs"]), "restarts")
    if a.action in ("plan", "check"):
        return
    if a.action == "run":
        run(root, book, source, a.reserve_gb, verify=False)
        return
    run(root, book, source, a.reserve_gb, verify=True)
    seat.audit(root, book, a.action == "replay", audit)


if __name__ == "__main__":
    main()
