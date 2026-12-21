"""Collect full-cycle outcomes for five proposals on every moving-gear self-play prompt."""

from __future__ import annotations

import argparse
import fcntl
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import check_cycles as checks
import cycle_panel as panel
import cycle_trials as tables
import league_moves as source
import pyarrow as pa
import robust_turns as rt

from atompile.atlas import referenced
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import transfer
from nanollm.gears.tournament import fingerprint

DEFAULT = Path("runs/league-motions")
LABELS = Path("runs/robust-turns")
BATCH = 12


def virtual():
    out = {}
    for mesh in rt.GEARS["train"]:
        x, y = (int(a[1:]) for a in mesh.split("-"))
        out[mesh] = rt.Grid(
            SimpleNamespace(
                key=mesh, driver=SimpleNamespace(teeth=x), follower=SimpleNamespace(teeth=y)
            ),
            0,
        )
    return out


def schedule(requests, cfg, grids=None):
    jobs, links = {}, {}
    for key, record in requests.items():
        brief = record["brief"]
        for code in record["moves"]:
            cases = {
                case: checks.requested(cfg, brief, code, "primary", case) for case in tables.CASES
            }
            if grids is not None:
                actual = {
                    c: k
                    for p, c, k in rt.conditions(grids[brief.mesh], brief, code, cfg)
                    if p == "primary"
                }
                if actual != cases:
                    raise ValueError("Geometry or operating conditions disagree")
            if (key, code) in links:
                raise ValueError("Repeated proposal")
            links[key, code] = cases
            for setup in cases.values():
                jobs.setdefault(setup, brief)
    return jobs, links


def identify(data, jobs, compiled):
    if len(jobs) != data["plan"]["trials"]:
        raise ValueError("Changed training schedule")
    plan = panel.identify(data, jobs, dict.fromkeys(jobs, "primary"), compiled)
    plan["code"].update(
        {p.name: digest(p) for p in (Path(__file__), Path(checks.__file__), Path(source.__file__))}
    )
    plan["context"] = fingerprint({k: v for k, v in plan.items() if k != "context"})
    return plan


def plan_inputs(folder, pin, machines):
    data, cfg, requests = source.recover(folder)
    if fingerprint(data) != pin:
        raise ValueError("Expected locked proposal manifest")
    archive = Snapshot(machines, sha256=cfg["machines"])
    ref = referenced(archive.root, archive.files, rt.REFERENCE)
    if digest(ref) != panel.CAD:
        raise ValueError("Changed rotor geometry")
    grids = {m: rt.Grid(rt.Mesh.parse(m, ref), 0) for m in rt.GEARS["train"]}
    jobs, links = schedule(requests, cfg, grids)
    if len(links) != data["proposals"]:
        raise ValueError("Missing or extra proposal")
    return jobs, grids, identify(data, jobs, transfer.compiled()), fingerprint(rt.context(cfg))


def simulate(args):
    jobs, grids, plan, teacher = plan_inputs(args.reports, args.pin, args.machines)
    tag = plan["context"]
    root = args.out / tag
    prior = args.prior / teacher
    keys = sorted(jobs, key=lambda k: k.token)
    paths = {k: root / (k.token + ".json") for k in keys}
    reuse = {k for k in keys if (prior / paths[k].name).is_file()}
    print("Plan", tag, plan["meshes"], len(jobs), "unique", len(reuse), "reusable", flush=True)
    if args.verify:
        if panel.read(root / "plan.json") != plan:
            raise ValueError("Mismatched physics")
        counts = Counter()
        for k in keys:
            row = rt.record(root, tag, k, jobs[k], grids[k.mesh].mesh)
            counts[row["status"]] += 1
            if k in reuse and row != rt.record(prior, teacher, k, jobs[k], grids[k.mesh].mesh):
                raise ValueError("Inconsistent repeated motion")
        print("Checked", dict(counts))
        return
    if not args.measure:
        return
    panel.source.write_once(root / "plan.json", plan)
    claims = root / ".locks"
    claims.mkdir(exist_ok=True)

    # Blocks retain the same indices on every restart, even if a prior table becomes available.
    # Each process skips blocks currently in use by another process. Verify after all finish.
    def block(first):
        tally = Counter()
        with (claims / str(first)).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return tally
            for key in keys[first : first + BATCH]:
                if paths[key].exists():
                    continue
                brief, mesh = jobs[key], grids[key.mesh].mesh
                if key in reuse:
                    row = rt.record(prior, teacher, key, brief, mesh)
                    panel.source.write_once(
                        paths[key],
                        dict(
                            context=tag,
                            settings=rt.asdict(key),
                            measurement=row,
                            sha256=fingerprint(row),
                        ),
                    )
                    if row != rt.record(root, tag, key, brief, mesh):
                        raise ValueError("Cannot recover prior motion")
                    tally["reused"] += 1
                else:
                    row = rt.record(root, tag, key, brief, mesh, create=True)
                    tally[row["status"]] += 1
        return tally

    last = 0
    seen = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(block, range(0, len(keys), BATCH)):
            seen.update(batch)
            if seen.total() - last >= 100:
                last = seen.total()
                print("league", last, "written here", dict(seen), flush=True)
    print("league", dict(seen), "written here", sum(p.is_file() for p in paths.values()), "on disk")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--prior", type=Path, default=LABELS)
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--pin", required=True)
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--measure", action="store_true")
    mode.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(d.resolve()) for d in (a.machines, a.reports, a.prior)):
        p.error("Choose separate motion storage")
    pa.set_cpu_count(1)
    simulate(a)
