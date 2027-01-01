"""Rebuild five wheels and measure the two neighboring levels of the Split Paths trial."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

from atompile import split_window as w
from atompile.fetch import digest

if __package__:
    from . import all_cuts as cuts
    from . import evolved_loads as evolved
    from . import split_drive as drive
else:
    import all_cuts as cuts
    import evolved_loads as evolved
    import split_drive as drive

split = drive.signed
t = split.trial
op, rig, encode, static = t.op, t.rig, t.encode, t.static
s = w.split


def apply(row, name, spec, pin, level):
    n = w.PHASES[level]
    if row["plan"] != pin or row["name"] != name or row["level"] != level or row["magnitude"] != n:
        raise ValueError("Different signed measurement")
    profile = spec["profiles"][name]
    answer = t.a.evaluate(row, n, profile, spec["fields"], spec["limits"])
    return dict(**answer, mass_mDa=profile["mass_mDa"], fallback=profile["fallback"])


def center(name, report, rows, info, key):
    row = rows[name]
    if (
        encode(apply(row, name, info, report[key], "middle")) != encode(report["results"][name])
        or report["library"] != t.p.original.LIBRARY
    ):
        raise ValueError("Nominal load does not reproduce")
    return row


def history(module, report):
    if module.RAW.is_symlink() or digest(module.RAW) != report["raw"]:
        raise ValueError("Wrong nominal load archive")
    return op.archive(module.RAW, None, False)


def prepare():
    cfg = w.settings()
    search = cfg["sources"][str(s.SEARCH)]
    picks = s.locked(search)
    roster = w.roster(cfg, picks)
    group = roster.keys() - w.MASS.keys()
    jobs = {k: picks["jobs"][k] for k in sorted(group)}
    spec, gears = split.geometry({**picks, "jobs": jobs})
    known = {}
    original = w.light.read(cuts.OUT, cfg["sources"][str(cuts.OUT)])
    parent = w.light.read(evolved.OUT, cfg["sources"][str(evolved.OUT)])
    panels, _, orders = cuts.orderings()
    if (
        original["decision"]["solved"] != [w.CONTROL]
        or digest(cuts.RANKS) != original["ranks"]
        or encode(orders) != cuts.RANKS.read_bytes()
    ):
        raise ValueError("Changed single-cut control")
    _, vote = evolved.players.locked(parent["questions"], parent["choices"])
    stock = t.geometry(panels, dict(jobs={w.CONTROL: cuts.fresh_jobs(orders)[w.CONTROL]}))
    for k, (saved, wheels), module, report, key in (
        (w.CONTROL, stock, cuts, original, "ranks"),
        (w.PARENT, evolved.geometry(vote), evolved, parent, "choices"),
    ):
        if encode(saved["fields"]) != encode(spec["fields"]) or saved["limits"] != spec["limits"]:
            raise ValueError("Changed force fixture or limits")
        known[k] = center(k, report, history(module, report), saved, key)
        for f in ("profiles", "drawings"):
            spec[f][k] = saved[f][k]
        gears[k] = wheels[k]
    for k, d in spec["drawings"].items():
        if (
            d["carbon_sha256"] != cfg["sha256"][k]
            or d["mass_mDa"] != roster[k]
            or d["follower_atoms"] != len(gears[k].atoms)
            or spec["profiles"][k]["fallback"]
        ):
            raise ValueError("Wrong drawing")
    if (
        set(gears) != set(roster)
        or len({d["follower"] for d in spec["drawings"].values()}) != len(roster)
        or encode(op.fixtures(gears)) != encode(spec["fields"])
    ):
        raise ValueError("Changed test membership or fixture")
    info = dict(
        version=cfg["version"],
        protocol=w.PIN,
        source=cfg["sources"],
        runner=digest(Path(__file__)),
        scorer=digest(Path(w.__file__)),
        solver=split.identity(search, picks),
        drawings=cfg["sha256"],
        mass_mDa=roster,
    )
    return SimpleNamespace(info=info, plan=s.stamp(info), spec=spec, parts=gears, known=known)


def nominal(env, pin):
    doc, picks = drive.verify_forces(pin)
    if doc["search"] != env.info["source"][str(s.SEARCH)] or picks["jobs"] != doc["jobs"]:
        raise ValueError("Changed Split Paths source")
    raw = history(split, doc)
    rows = dict(env.known)
    for name in env.parts.keys() - rows.keys():
        if doc["drawings"][name] != env.spec["drawings"][name]:
            raise ValueError("Another split wheel")
        rows[name] = center(name, doc, raw, env.spec, "search")
    return rows


def tasks(env, reverse):
    pairs = [(level, name) for level in w.NEW for name in sorted(env.parts)]
    return pairs[::-1] if reverse else pairs


def scan(root, env, repeated):
    if root.is_symlink() or {p.name for p in root.iterdir()} != set(w.NEW):
        raise ValueError("Expected both neighboring loads")
    expected = ("first", "second") if repeated else ("first",)
    result = {level: {} for level in w.NEW}
    for level in w.NEW:
        path = root / level
        if path.is_symlink() or {p.name for p in path.iterdir()} != {"plan.sha256", *expected}:
            raise ValueError("Unexpected run folder")
        op.write_once(path / "plan.sha256", env.plan.encode(), True)
        for step in expected:
            folder = path / step
            if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(env.parts):
                raise ValueError("Incomplete load sweep")
            for name, gear in env.parts.items():
                row = static.read(
                    folder / name, env.plan, name, level, w.PHASES[level], len(gear.atoms)
                )
                if encode(result[level].setdefault(name, row)) != encode(row):
                    raise ValueError("Reversed measurement changed")
    return result


def measure(args, env):
    rev = args.mode == "repeat"
    root = args.root
    library = split.run.engine(args.library, s.e.r.config())
    rig.accessible(root, False, args.reserve_gb)
    if any((root / level / "second").exists() for level in w.NEW) and not rev:
        raise ValueError("First pass closed")
    if any(x.name not in w.NEW for x in root.iterdir()):
        raise ValueError("Unexpected output")
    jobs = []
    for level in w.NEW:
        path = root / level
        rig.accessible(path, False, args.reserve_gb)
        stamp = path / "plan.sha256"
        if rev or stamp.exists() or stamp.is_symlink():
            op.write_once(stamp, env.plan.encode(), True)
        else:
            if list(path.iterdir()):
                raise ValueError("Unidentified outputs")
            rig.save(stamp, env.plan.encode())
        first = path / "first"
        if rev:
            if first.is_symlink() or {p.name for p in first.iterdir()} != set(env.parts):
                raise ValueError("First pass incomplete")
            for name, g in env.parts.items():
                static.read(first / name, env.plan, name, level, w.PHASES[level], len(g.atoms))
        rig.accessible(path / ("second" if rev else "first"), False, args.reserve_gb)
    for level, name in tasks(env, rev):
        one = SimpleNamespace(
            root=root, plan=env.plan, mode=args.mode, level=level, library=library
        )
        jobs.append(
            (
                one,
                name,
                env.parts[name],
                w.PHASES[level],
                env.spec["profiles"][name],
                env.spec["fields"],
                env.spec["limits"],
            )
        )
    rig.f.budget(root, args.reserve_gb, 16_000_000 * len(jobs))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if list(pool.map(static.trial, jobs)) != [v[1] for v in jobs]:
            raise ValueError("Incomplete run list")
    scan(root, env, rev)


def compare(data, base, env):
    names = set(env.parts)
    if set(data) != set(w.NEW) or set(base) != names or any(set(v) != names for v in data.values()):
        raise ValueError("Missing load record")
    table = {
        "middle": {k: apply(row, k, env.spec, row["plan"], "middle") for k, row in base.items()}
    }
    count = 0
    for level, rows in data.items():
        table[level] = {}
        for k, row in rows.items():
            if encode(row["zero"]) != encode(base[k]["zero"]):
                raise ValueError("Unloaded state changed")
            table[level][k] = apply(row, k, env.spec, env.plan, level)
            count += sum(q["record"] is not None for q in static.states(row).values())
    return dict(
        states=count,
        repeated=count,
        reused=len(base) * 8,
        results=table,
        decision=w.grade(env.info["mass_mDa"], table),
    )


def record(args, env):
    create = args.mode == "record"
    if any(p.is_symlink() or create and p.exists() for p in (w.OUT, w.RAW)):
        raise ValueError("Need fresh report paths")
    if create:
        rig.f.budget(w.OUT.parent, args.output_reserve_gb, op.LIMIT * 2)
    saved = nominal(env, args.nominal)
    fresh = None if args.mode == "check" else scan(args.root, env, True)
    result = compare(fresh if fresh is not None else op.archive(w.RAW, None, False), saved, env)
    if fresh is not None:
        op.archive(w.RAW, fresh, create)
    receipt = dict(**env.info, plan=env.plan, nominal=args.nominal, raw=digest(w.RAW), **result)
    op.write_once(w.OUT, encode(receipt), not create)
    print(digest(w.OUT), result["states"], result["decision"]["lightest"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("inputs", "measure", "repeat", "record", "verify", "check")
    )
    parser.add_argument("--nominal")
    parser.add_argument("--root", type=Path, default=Path("runs/split-window"))
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    if (args.mode in ("record", "verify", "check")) != bool(args.nominal):
        parser.error("Supply --nominal only for record, verify or check")
    env = prepare()
    if args.mode == "inputs":
        print(env.plan, env.info["mass_mDa"], len(tasks(env, False)))
    elif args.mode in t.PHASES:
        measure(args, env)
    else:
        record(args, env)


if __name__ == "__main__":
    main()
