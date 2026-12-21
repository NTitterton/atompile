"""Integrate every distinct placement, sharing only identical physical settings."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cycle_panel as panel
import cycle_trials as tables
import pyarrow as pa
import revision_transfer as source
import robust_turns as rt
import shortlist

from atompile.atlas import referenced
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import transfer
from nanollm.gears.tournament import fingerprint

DEFAULT = Path("runs/revision-transfer")


def identify(data, jobs, compiled, origins):
    plan = panel.identify(data, jobs, {k: "revision" for k in jobs}, compiled)
    files = [Path(__file__), Path(source.__file__), Path(shortlist.__file__)]
    plan["code"].update({p.name: digest(p) for p in files})
    plan["reused"] = origins
    plan["context"] = fingerprint({k: v for k, v in plan.items() if k != "context"})
    return plan


def matches(folder, compiled):
    plan = panel.read(folder / "plan.json")
    ignored = {"context"} if "shortlist.py" in plan["code"] else {"context", "counts", "meshes"}
    if (
        folder.name != plan["context"]
        or fingerprint({k: v for k, v in plan.items() if k not in ignored}) != folder.name
        or plan["compiled"] != compiled
        or plan["solver"] != transfer.source_hashes()
        or plan["code"]["robust_turns.py"] != digest(Path(rt.__file__))
        or plan["code"]["cycle_panel.py"] != digest(Path(panel.__file__))
        or sum(plan["counts"].values())
        != sum(1 for path in folder.glob("*.json") if re.fullmatch("[0-9a-f]{64}", path.stem))
    ):
        raise ValueError("Reuse requires a complete run with the same solver")
    return plan["context"]


def sources(jobs, folders, compiled):
    available = {}
    for base in folders:
        pin = matches(base, compiled)
        files = {q.name for q in base.glob("*.json")}
        ids = sorted(k.token for k in jobs if k.token + ".json" in files)
        for token in ids:
            available.setdefault(token, []).append((pin, base))
    import_list = {}
    for base in folders:
        picked = sorted(k for k, lst in available.items() if lst[0][1] == base)
        import_list[base.name] = dict(count=len(picked), sha256=fingerprint(picked))
    return available, import_list


def verify_counts(plan, n):
    reuse = sum(r["count"] for r in plan["reused"].values())
    if (
        plan["counts"] != {"revision": n}
        or not 0 <= reuse <= n
        or sum(plan["meshes"].values()) != n
    ):
        raise ValueError("Wrong number of revision measurements")
    return n - reuse


def run(args):
    data, _ = source.recover(args.reports)
    if fingerprint(data) != args.pin:
        raise ValueError("Pass the digest of the frozen histories")
    cfg = data["settings"]
    machines = Snapshot(args.machines, sha256=panel.read(panel.source.ORIGINAL)["machines"])
    ref = referenced(machines.root, machines.files, rt.REFERENCE)
    if digest(ref) != panel.CAD:
        raise ValueError("Incorrect CAD")
    real = {m: rt.Grid(rt.Mesh.parse(m, ref), 0) for m in transfer.bank.GEARS["test"]}
    jobs, links = shortlist.schedule(data, real)
    if (
        len(links) != data["placements"]
        or shortlist.schedule(data, tables.virtual_grids()) != (jobs, links)
        or source.requests(cfg, args.atompile) != data["requests"]
    ):
        raise ValueError("Wrong histories or machine geometry")
    compiled = transfer.compiled()
    cache, origins = sources(jobs, args.reuse, compiled)
    plan = identify(data, jobs, compiled, origins)
    n = verify_counts(plan, len(jobs))
    ctx = plan["context"]
    dest = args.out / ctx
    print("Plan", ctx, plan["meshes"], n, "new", len(cache), "reused", flush=True)
    if not (args.measure or args.verify):
        return
    if args.verify:
        if panel.read(dest / "plan.json") != plan:
            raise ValueError("Changed solver or measurement plan")
    else:
        panel.source.write_once(dest / "plan.json", plan)

    def record(k):
        name = k.token + ".json"
        t = jobs[k]
        mesh = real[k.mesh].mesh
        previous = [rt.record(path, token, k, t, mesh) for token, path in cache.get(k.token, ())]
        if previous and args.measure:
            panel.source.write_once(
                dest / name,
                dict(
                    context=ctx,
                    settings=asdict(k),
                    measurement=previous[0],
                    sha256=fingerprint(previous[0]),
                ),
            )
        result = rt.record(dest, ctx, k, t, mesh, create=args.measure and not previous)
        if any(row != result for row in previous):
            raise ValueError("The same physical trial produced different measurements")
        return "reused" if previous else result["status"]

    ordered = sorted(jobs, key=lambda k: (k.token not in cache, k.token))
    counts = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, outcome in enumerate(pool.map(record, ordered), 1):
            counts[outcome] += 1
            if i % 100 == 0 or i == len(jobs):
                print("revision", i, "of", len(jobs), dict(counts), flush=True)
    if counts.total() != len(jobs) or counts["reused"] != len(cache):
        raise ValueError("Missing motions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--atompile", type=Path, default=source.LIB)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--reuse", action="append", type=Path, default=[])
    p.add_argument("--pin", required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--measure", action="store_true")
    mode.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if len({q.name for q in a.reuse}) != len(a.reuse) or any(
        a.out.resolve().is_relative_to(q.resolve())
        for q in (a.machines, a.atompile, a.reports, *a.reuse)
    ):
        p.error("Use a separate directory for the new study")
    pa.set_cpu_count(1)
    run(a)
