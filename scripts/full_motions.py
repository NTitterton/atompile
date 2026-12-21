"""Run disjoint batches of the full placement menu, reusing verified physical simulations."""

from __future__ import annotations

import argparse
import fcntl
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import full_menu as menu
import pyarrow as pa

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import transfer
from nanollm.gears.tournament import fingerprint

rt = menu.rt
panel = menu.panel
BASE = Path("runs/full-turns")
RECEIPT = menu.REPORTS / "full-menu.json"
PIN = "9b7336e4e30d86dbc37a03bb57ac8ac2e358d466822312cef7a74abc57b36d9e"
BATCH = 12


def previous(folder, compiled):
    """Check the seal even when only some of a previous run's settings are needed."""
    plan = panel.read(folder / "plan.json")
    code = plan.get("code", {})
    if "robust_turns.py" in code:
        omit = (
            {"context"}
            if "shortlist.py" in code or "league_motions.py" in code
            else {"context", "meshes", "counts"}
        )
        identity = fingerprint({k: v for k, v in plan.items() if k not in omit})
        ok = (
            plan["solver"] == transfer.source_hashes()
            and code["robust_turns.py"] == digest(Path(rt.__file__))
            and code["cycle_panel.py"] == digest(Path(panel.__file__))
        )
    else:
        ctx = rt.context(menu.settings()[1])
        ok = all(plan[k] == v for k, v in ctx.items())
        identity = fingerprint(ctx)
    if (
        not ok
        or plan["compiled"] != compiled
        or identity != folder.name
        or identity != plan["context"]
    ):
        raise ValueError("Incompatible solver or run identity")
    tokens = {p.stem for p in folder.glob("*.json") if re.fullmatch("[0-9a-f]{64}", p.stem)}
    if len(tokens) != sum(plan["counts"].values()):
        raise ValueError("Finish the earlier run before importing it")
    return tokens


def origins(data, paths, compiled):
    assignments = {}
    seen = {}
    for path in paths:
        if path.name in seen:
            raise ValueError("Duplicate import")
        available = previous(path, compiled)
        match = [i for i, token in enumerate(data.tokens) if token in available]
        chosen = [j for j in match if j not in assignments]
        if not match:
            raise ValueError("Earlier run has no settings in the target split")
        seen[path.name] = dict(
            matches=len(match),
            selected=len(chosen),
            settings=fingerprint([data.tokens[j] for j in chosen]),
        )
        for i in match:
            assignments.setdefault(i, []).append(path)
    return assignments, seen


def plan(data, compiled, parents):
    if digest(RECEIPT) != PIN:
        raise ValueError("Full placement schedule changed")
    summary = data.summary()
    saved = panel.read(RECEIPT)
    if (
        saved["protocol"] != digest(menu.CONFIG)
        or saved["splits"][data.split] != summary
        or saved["action_order"] != list(menu.MENU)
    ):
        raise ValueError("Moved, lost or changed physical setting")
    record = dict(
        schedule=PIN,
        split=data.split,
        summary=summary,
        compiled=compiled,
        solver=transfer.source_hashes(),
        files={
            p.name: digest(p)
            for p in (Path(__file__), Path(menu.__file__), Path(rt.__file__), Path(panel.__file__))
        },
        reuse=parents,
    )
    return dict(**record, context=fingerprint(record))


def work(folder, order, run_one, workers):
    """Never issue a second integration for a claimed motion. Verify after all workers stop."""
    claims = folder / ".claims"
    claims.mkdir(exist_ok=True)

    def block(start):
        counts = Counter()
        with (claims / str(start)).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return counts
            for i in order[start : start + BATCH]:
                result = run_one(i)
                if result is not None:
                    counts[result] += 1
        return counts

    last = 0
    seen = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(block, range(0, len(order), BATCH)):
            seen.update(batch)
            if seen.total() - last >= 200:
                last = seen.total()
                print(last, "written here", dict(seen), flush=True)
    return dict(seen)


def simulate(args):
    spec = menu.settings()[0]
    data = menu.load(args.machines, args.split)
    source = Snapshot(args.machines, sha256=spec["machines"])
    meshes = menu.check(source, data)
    compiled = transfer.compiled()
    assigned, parents = origins(data, args.reuse, compiled)
    meta = plan(data, compiled, parents)
    tag = meta["context"]
    root = args.out / args.split / tag
    order = sorted(range(len(data.tokens)), key=lambda i: data.tokens[i])
    print(args.split, tag, len(order), "motions", len(assigned), "reused", flush=True)
    for name, item in parents.items():
        print(name, item["matches"], item["selected"], flush=True)
    if not args.verify and not args.measure:
        return
    root.mkdir(parents=True, exist_ok=True)
    if args.verify:
        if panel.read(root / "plan.json") != meta:
            raise ValueError("Different run")
    else:
        with (root / ".init").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            panel.source.write_once(root / "plan.json", meta)

    def record(i):
        key = data.moves[i]
        path = root / (data.tokens[i] + ".json")
        if not args.verify and path.exists():
            return None
        b, mesh = data.brief(i), meshes[key.mesh]
        prior = None
        for folder in assigned.get(i, ()):
            row = rt.record(folder, folder.name, key, b, mesh)
            if prior is not None and row != prior:
                raise ValueError("Two previous runs disagree")
            prior = row
        if prior is not None and not args.verify:
            panel.source.write_once(
                path,
                dict(
                    context=tag,
                    settings=rt.asdict(key),
                    measurement=prior,
                    sha256=fingerprint(prior),
                ),
            )
        r = rt.record(root, tag, key, b, mesh, create=args.measure and prior is None)
        if prior is not None and r != prior:
            raise ValueError("Reused trajectory changed")
        if args.verify:
            return r["status"], r["steps"]
        return "reused" if prior is not None else r["status"]

    if args.verify:
        if {p.stem for p in root.glob("*.json")} != set(data.tokens) | {"plan"}:
            raise ValueError("Unexpected or missing run files")
        rows = [record(i) for i in order]
        print(
            "checked",
            len(rows),
            dict(Counter(s for s, _ in rows)),
            sum(n for _, n in rows),
            "steps",
        )
    else:
        tally = work(root, order, record, args.workers)
        print(tally, "written here", len(list(root.glob("*.json"))) - 1, "on disk")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=menu.SPLITS)
    p.add_argument("--machines", type=Path, default=menu.MACHINES)
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--reuse", type=Path, action="append", default=[])
    p.add_argument("--workers", type=int, choices=range(1, 13), default=2)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--measure", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(
        args.out.resolve().is_relative_to(d.resolve())
        for d in [args.machines, menu.REPORTS, *args.reuse]
    ):
        p.error("Choose separate motion storage")
    pa.set_cpu_count(1)
    simulate(args)
