"""Approach the same signed torque in two and five steps. Preserve failed increments."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile import load_steps as test
from atompile.fetch import digest

if __package__:
    from . import cut_load_test as original
else:
    import cut_load_test as original

op = original.op
rig, service, p, encode = original.rig, original.static, original.p, original.encode
study = original.study
CFG = Path("configs/load-steps.json")
OUT = Path("reports/load-steps.json")
RAW = Path("reports/load-steps.json.gz")
PHASES = ("measure", "repeat")
CONTROL = {
    "both-34-042": "37+",
    "one-15": "37+",
    "four-09-10-15-19": "26+",
    "four-04-07-14-15": "26+",
}


def inputs():
    if CFG.is_symlink() or digest(CFG) != test.PIN:
        raise ValueError("Different load path protocol")
    cfg = study.read(CFG)
    test.validate(cfg)
    pins = cfg["sources"]
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in pins.items()):
        raise ValueError("Different research inputs")
    panel, picks = original.vote.locked(pins[str(study.VOTES)])
    selected = {k: picks["jobs"][k] for k in test.GEARS[1:]}
    info, gears = original.geometry(panel, dict(jobs=selected))
    old = study.read(original.OUT)
    raw = op.archive(original.RAW, None, False)
    parent, features = study.start()
    _, body = study.p.c.stock()
    first = test.GEARS[0]
    gears[first] = body.build(parent["removed"]).part
    info["profiles"][first] = dict(estimates=original.score.estimates(features, features))
    if encode(op.fixtures(gears)) != encode(info["fields"]):
        raise ValueError("Changed bearing or force directions")
    previous = study.read(study.OLD)
    bodies = op.archive(original.old.RAW, None, False)
    refs = {k: bodies[k] if k == first else raw[k] for k in test.GEARS}
    baseline = {k: previous["results"][k] if k == first else old["results"][k] for k in test.GEARS}
    for name in test.GEARS:
        if name != first and info["drawings"][name] != old["drawings"][name]:
            raise ValueError("Wrong selection")
        obs = baseline[name]
        measurements = original.a.evaluate(
            refs[name], test.FINAL, info["profiles"][name], info["fields"], info["limits"]
        )
        if any(obs[k] != measurements[k] for k in ("passed", "valid", "successes", "returned")):
            raise ValueError("Wrong direct baseline")
        for k, r in measurements["directions"].items():
            if any(
                r[q] != obs["directions"][k][q]
                for q in ("passed", "status", "along_mdeg", "returns", "valid")
            ):
                raise ValueError("Changed force measurement")
    return gears, info, refs, baseline


def read_start(sim, args, gear, folder, ref):
    first = p.model.Fixture.build(gear, 0)
    metric = p.scale.metric(first)
    zero, state = op.early.solve(sim, args.library, gear, first, metric, None, 0, folder, "zero", 0)
    if state is None or encode(zero) != encode(ref["zero"]):
        raise ValueError("Unloaded equilibrium changed")
    return zero, state, metric


def step(sim, library, gear, frame, metric, start, zero, shares, level, folder):
    path = folder / f"{level}.bin"
    try:
        _, row = p.original.reading(
            sim, library, frame, metric, start[frame.order, :3], level, path
        )
    except ValueError as e:
        if str(e) not in op.early.sim.lab.FAILURES or path.is_symlink() or path.exists():
            raise
        return dict(load=level, change=None, entry=op.early.stopped(str(e))), None
    state = p.positions(folder, path.name, row, len(frame.z))
    # The optimizer used the last loaded endpoint. All compliance measurements
    # must refer to the common unloaded state, not the last increment.
    change = row["shift"]
    fixed = p.model.diagnostics(
        frame,
        zero[frame.order, :3],
        state[frame.order, :3],
        row["energy_eV"],
        state[frame.order, 3:],
        level,
    )
    for k, v in fixed.items():
        if k not in ("max_departure_A", "shift") and row[k] != v:
            raise ValueError("Rebasing changed the applied force")
        row[k] = v
    proof = original.a.check(gear.atoms.numbers, gear.atoms.xyz, shares, zero, state, row)
    proof.update(p.inspect(sim, library, gear, row, state))
    trial = dict(record=row, audit=proof, failure=None)
    return dict(load=level, change=change, entry=trial), state


def attempt(sim, args, gear, metric, ref, pair, sign, folder, levels, limits):
    shares = original.a.op.layout(pair)
    start = ref[1]
    points = []
    for n in levels:
        frame = service.ServiceFixture(**vars(op.cycles.frame(gear, shares)), magnitude=n)
        level = sign * n
        item, start = step(
            sim, args.library, gear, frame, metric, start, ref[1], shares, level, folder
        )
        points.append(item)
        if test.state(item["entry"], level, limits)[0] != "resolved":
            return dict(points=points, release=None)
    end, _ = op.cycles.solve(
        sim,
        args.library,
        gear,
        frame,
        metric,
        shares,
        folder,
        str(level) + ".off",
        0,
        ref,
        (points[-1]["entry"]["record"], start),
    )
    return dict(points=points, release=end)


def inspect(folder, data, sites):
    expected = {"zero.bin": data["zero"]["record"]}
    for tag, row in data["directions"].items():
        for q in row["points"]:
            entry = q["entry"]["record"]
            if entry:
                expected[f"{tag}/{q['load']}.bin"] = entry
        if row["release"] and row["release"]["record"]:
            expected[f"{tag}/{row['points'][-1]['load']}.off.bin"] = row["release"]["record"]
    paths = list(folder.rglob("*"))
    if any(p.is_symlink() for p in paths) or set(expected) != {
        p.relative_to(folder).as_posix() for p in paths if not p.is_dir()
    }:
        raise ValueError("Different force inventory")
    for key, state in expected.items():
        f = folder / key
        if not f.is_file() or f.stat().st_size != 48 * sites or digest(f) != state["state_sha256"]:
            raise ValueError("Invalid state file")
    return len(expected)


def control(args, gears, refs, limits):
    sim = rig.Simulator.local()
    for name, tag in CONTROL.items():
        gear = gears[name]
        pair, sign = next((k, s) for k, s in original.a.AXES if original.a.key(k, s) == tag)
        with TemporaryDirectory(dir=args.root) as d:
            folder = Path(d)
            zero, start, metric = read_start(sim, args, gear, folder, refs[name])
            (folder / tag).mkdir()
            path = attempt(
                sim,
                args,
                gear,
                metric,
                (zero["record"], start),
                pair,
                sign,
                folder / tag,
                (test.FINAL,),
                limits,
            )
            # The earlier direct protocol attempted release even after an unresolved
            # load. Compare its loading point, and release whenever both attempted it.
            entry = path["points"][0]["entry"]
            old = refs[name]["loads"][tag]
            if encode(entry) != encode({k: v for k, v in old.items() if k != "release"}):
                raise ValueError("Changed direct loading point")
            status = test.state(entry, sign * test.FINAL, limits)[0]
            if status == "resolved" and encode(path["release"]) != encode(old["release"]):
                raise ValueError("Different direct release")
            if status != "resolved" and path["release"] is not None:
                raise ValueError("Expected the new stopping rule")
            count = inspect(folder, dict(zero=zero, directions={tag: path}), len(gear.atoms))
            print(name, tag, status, count, flush=True)


def key(name, pace):
    if name not in test.GEARS or pace not in test.STEPS:
        raise ValueError("Unexpected trial")
    return name + "-" + pace


def evaluate(data, args, name, pace, ref, profile, fields, limits):
    if data["source"] != args.source or set(data) != {
        "source",
        "zero",
        "directions",
        "protocol",
        "wheel",
        "pace",
    }:
        raise ValueError("Different computation or schedule")
    return test.evaluate(data, name, pace, ref["zero"], profile, fields, limits)


def single(job):
    args, name, pace, gear, ref, profile, fields, limits = job
    path = args.root / args.mode / (key(name, pace) + ".json")
    if not path.exists():
        rig.f.budget(args.root, args.reserve_gb, 30_000_000)
        sim = rig.Simulator.local()
        with TemporaryDirectory(dir=args.root) as d:
            folder = Path(d)
            zero, start, metric = read_start(sim, args, gear, folder, ref)
            directions = {}
            for pair, sign in op.ranges(original.a.AXES, args.mode == "repeat"):
                tag = original.a.key(pair, sign)
                group = folder / tag
                group.mkdir()
                result = attempt(
                    sim,
                    args,
                    gear,
                    metric,
                    (zero["record"], start),
                    pair,
                    sign,
                    group,
                    test.STEPS[pace],
                    limits,
                )
                directions[tag] = result
                print(args.mode, name, pace, tag, len(result["points"]), flush=True)
            data = dict(
                source=args.source,
                wheel=name,
                pace=pace,
                protocol=test.PIN,
                zero=zero,
                directions=directions,
            )
            inspect(folder, data, len(gear.atoms))
            evaluate(data, args, name, pace, ref, profile, fields, limits)
            rig.save(path, encode(data))
    saved = read(path)
    evaluate(saved, args, name, pace, ref, profile, fields, limits)
    if args.mode == "repeat" and encode(saved) != encode(read(args.root / "measure" / path.name)):
        raise ValueError("Force histories did not match across traversal orders")
    return path.name


def read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > op.LIMIT:
        raise ValueError("Unexpected path or size")
    result = study.read(path)
    if encode(result) != path.read_bytes():
        raise ValueError("Noncanonical record")
    return result


def sweep(args, trials, gears, info, refs):
    folder = args.root / args.mode
    if args.mode == "repeat":
        original.check_folder(args.root / "measure", trials)
    rig.accessible(folder, False, args.reserve_gb)
    rig.f.budget(folder, args.reserve_gb, 30_000_000 * args.workers + op.LIMIT)
    jobs = [
        (
            args,
            name,
            pace,
            gears[name],
            refs[name],
            info["profiles"][name],
            info["fields"],
            info["limits"],
        )
        for name, pace in op.ranges(list(trials.values()), args.mode == "repeat")
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if set(pool.map(single, jobs)) != {t + ".json" for t in trials}:
            raise ValueError("Missing task")
    original.check_folder(folder, trials)


def collect(args, trials):
    if args.root.is_symlink() or {p.name for p in args.root.iterdir()} != set(PHASES):
        raise ValueError("Unexpected trial directory")
    rows = {}
    for phase in PHASES:
        folder = args.root / phase
        original.check_folder(folder, trials)
        for k in trials:
            row = read(folder / (k + ".json"))
            if encode(rows.setdefault(k, row)) != encode(row):
                raise ValueError("Mismatched loading records")
    return rows


def archive(args, trials, info, refs, baseline):
    create = args.mode == "record"
    if any(p.is_symlink() or create and p.exists() for p in (OUT, RAW)):
        raise ValueError("Need fresh report paths")
    if create:
        rig.f.budget(OUT.parent, args.output_reserve_gb, op.LIMIT * 2)
    raw = op.archive(RAW, None if args.mode == "check" else collect(args, trials), create)
    if set(raw) != set(trials):
        raise ValueError("Unexpected measurements")
    results = {k: {} for k in test.GEARS}
    count = 0
    for k, (name, pace) in trials.items():
        result = evaluate(
            raw[k],
            args,
            name,
            pace,
            refs[name],
            info["profiles"][name],
            info["fields"],
            info["limits"],
        )
        results[name][pace] = result
        count += 1 + sum(len(x["hashes"]) for x in result.values())
    decision = test.grade(results, baseline)
    out = dict(
        **args.source,
        states=count,
        repeated=count,
        raw=digest(RAW),
        results=results,
        decision=decision,
    )
    op.write_once(OUT, encode(out), not create)
    print(digest(OUT), count, decision["primary"], decision["both"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("inputs", "control", *PHASES, "record", "verify", "check"))
    ap.add_argument("--root", type=Path, default=Path("runs/load-steps"))
    ap.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    ap.add_argument("--reserve-gb", type=float, default=12)
    ap.add_argument("--output-reserve-gb", type=float, default=10)
    args = ap.parse_args()
    gears, info, refs, baseline = inputs()
    args.source = dict(
        version="load-steps-1",
        protocol=test.PIN,
        original=digest(original.OUT),
        parent=digest(study.OLD),
        engine=p.original.LIBRARY,
        runner=digest(Path(__file__)),
        analysis={
            m.__name__: digest(Path(m.__file__))
            for m in (
                test,
                test.service,
                test.service.rt,
                service,
                op,
                op.cycles,
                p,
                p.original,
                p.model,
                rig,
            )
        },
    )
    if args.mode in (*PHASES, "control"):
        if digest(args.library) != p.original.LIBRARY:
            raise ValueError("Changed LAMMPS library")
        rig.accessible(args.root, False, args.reserve_gb)
    trials = {key(n, s): (n, s) for n in test.GEARS for s in test.STEPS}
    if args.mode == "inputs":
        print({k: v["successes"] for k, v in baseline.items()})
    elif args.mode == "control":
        control(args, gears, refs, info["limits"])
    elif args.mode in PHASES:
        sweep(args, trials, gears, info, refs)
    else:
        archive(args, trials, info, refs, baseline)


if __name__ == "__main__":
    main()
