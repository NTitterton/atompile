"""Test each nominated four-cuts wheel under the signed service loads."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import cut_load_test as score
from atompile.fetch import digest
from nanollm.workshop import cut_deletions as vote

if __package__:
    from . import trim_transfer as old
else:
    import trim_transfer as old

static, op, rig, p, encode = old.static, old.op, old.rig, old.p, old.encode
a = static.a
study, c = vote.study, score.trial
OUT = Path("reports/four-cuts.json")
RAW = Path("reports/four-cuts.json.gz")
PHASES = ("measure", "repeat")


def settings():
    locked = op.cycles.s.validate(old.plan.PLAN, old.PLAN)
    if locked["nominal_pN_nm"] != c.TORQUE or locked["simulator"] != p.original.LIBRARY:
        raise ValueError("Changed test load or engine")
    return locked


def geometry(panel, choices):
    saved = settings()
    parent, features = study.start()
    driver, body = study.p.c.stock()
    original = body.build(parent["removed"]).part
    drawings, gears, profiles = {}, {}, {}
    for name, task in choices["jobs"].items():
        group = task["group"]
        indices = task["paths"]
        selected = next(x for x in panel["drawings"][group] if x["paths"] == indices)
        cut, ids = study.reconstruct(group, indices)
        part = cut.part
        mesh = study.f.parts.Mesh(driver, part)
        desc = study.f.describe(study.f.Rig(name, mesh))
        if (
            selected["status"] != "eligible"
            or c.edge.stamp(ids) != selected["carbon_sha256"]
            or len(cut.caps) != selected["caps"]
            or cut.checks["center_change_angstrom"] != selected["center_change_A"]
            or any(
                desc[k] != parent[k]
                for k in ("driver", "driver_atoms", "envelope_A", "diameters_A")
            )
            or desc["mass_mDa"] != c.GROUPS[group][-1]
            or not np.array_equal(
                old.plan.service.exterior(original), old.plan.service.exterior(part)
            )
            or study.stiffness(part) != selected["k_A2"]
        ):
            raise ValueError("Different selected gear, tooth surface or spring estimate")
        drawings[name] = dict(
            **desc,
            removed=ids,
            carbon_sha256=selected["carbon_sha256"],
            caps=selected["caps"],
            center_change_A=selected["center_change_A"],
            group=group,
            paths=indices,
        )
        profiles[name] = dict(
            mass_mDa=desc["mass_mDa"],
            follower_atoms=desc["follower_atoms"],
            fallback=selected["k_A2"] is None,
            estimates=score.estimates(features, selected),
        )
        gears[name] = part
    if gears and (
        encode(op.fixtures(gears)) != encode(saved["fields"])
        or len({v["follower"] for v in drawings.values()}) != len(gears)
    ):
        raise ValueError("Different torque fixture or repeated design")
    info = dict(
        jobs=choices["jobs"],
        drawings=drawings,
        profiles=profiles,
        fields=saved["fields"],
        limits=saved["limits"],
    )
    return info, gears


def integrate(args, name, gear, settings, fields, limits):
    """Same solver as service_loads.trial. Keep validated state digests after each job."""
    reverse = args.mode == "repeat"
    n = c.TORQUE
    engine = rig.Simulator.local()
    rig.f.budget(args.root, args.reserve_gb, 20_000_000)
    with TemporaryDirectory(dir=args.root, prefix="states-") as tmp:
        folder = Path(tmp)
        first = p.model.Fixture.build(gear, 0)
        metric = p.scale.metric(first)
        zero, base = op.early.solve(
            engine, args.library, gear, first, metric, None, 0, folder, "zero", 0
        )
        loads = {}
        for pair in op.ranges(a.PAIRS, reverse):
            shares = a.op.layout(pair)
            frame = static.ServiceFixture(**vars(op.cycles.frame(gear, shares)), magnitude=n)
            if any(
                not np.array_equal(getattr(frame, k), getattr(first, k))
                for k in ("hub", "x", "z", "bonds", "order")
            ):
                raise ValueError("Changed fixture")
            (folder / pair).mkdir()
            for sign in op.ranges(a.SIGNS, reverse):
                key = a.key(pair, sign)
                if base is None:
                    entry = dict(**op.early.stopped("No common zero"), release=None)
                else:
                    entry = static.push(
                        engine,
                        args.library,
                        gear,
                        frame,
                        metric,
                        shares,
                        folder / pair,
                        n * sign,
                        (zero["record"], base),
                    )
                loads[key] = entry
                print(args.mode, args.level, name[:12], key, flush=True)
        row = dict(plan=args.plan, name=name, level=args.level, magnitude=n, zero=zero, loads=loads)
        a.evaluate(row, n, settings, fields, limits)
        rig.save(folder / "record.json", encode(row))
        static.inspect(folder, row, len(gear.atoms))
        saved = static.read(folder, args.plan, name, args.level, n, len(gear.atoms))
        if encode(saved) != encode(row):
            raise ValueError("Changed force record")
        return saved


def control(args):
    """Reproduce all eight earlier force records before testing a new geometry."""
    study.metadata()
    saved = settings()
    parent, features = study.start()
    known = study.read(study.OLD)
    if digest(old.RAW) != known["raw"]:
        raise ValueError("Different transfer reference")
    ref = op.archive(old.RAW, None, False)[c.START]
    args.plan = known["picks"]
    _, body = study.p.c.stock()
    gear = body.build(parent["removed"]).part
    profile = dict(estimates=score.estimates(features, features))
    if encode(op.fixtures({c.START: gear})) != encode(saved["fields"]):
        raise ValueError("Changed fixtures")
    row = integrate(args, c.START, gear, profile, saved["fields"], saved["limits"])
    if encode(row) != encode(ref):
        raise ValueError("Different reference states")
    print("Matched", c.START, len(static.states(row)), "reference states", flush=True)


def load(path, args, name):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > op.LIMIT:
        raise ValueError("Invalid wheel record")
    data = study.read(path)
    row = data["record"]
    if (
        set(data) != {"source", "record"}
        or data["source"] != args.source
        or row["name"] != name
        or row["plan"] != args.plan
        or row["level"] != args.level
        or row["magnitude"] != c.TORQUE
        or path.read_bytes() != encode(data)
    ):
        raise ValueError("Changed test identity or fields")
    return row


def run_wheel(job):
    args, name, *inputs = job
    path = args.root / args.mode / (name + ".json")
    ref = None
    if args.mode == "repeat":
        ref = load(args.root / "measure" / path.name, args, name)
    if not path.exists():
        row = integrate(args, name, *inputs)
        rig.save(path, encode(dict(source=args.source, record=row)))
    saved = load(path, args, name)
    if ref is not None and encode(ref) != encode(saved):
        raise ValueError("Different coordinates, forces or results")
    return name


def check_folder(folder, names):
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != {n + ".json" for n in names}:
        raise ValueError("Missing or extra records")


def sweep(args, info, gears):
    reverse = args.mode == "repeat"
    if reverse:
        check_folder(args.root / "measure", gears)
    folder = args.root / args.mode
    rig.accessible(folder, False, args.reserve_gb)
    rig.f.budget(args.root, args.reserve_gb, 20_000_000 * args.workers + op.LIMIT)
    jobs = [
        (args, name, gears[name], info["profiles"][name], info["fields"], info["limits"])
        for name in op.ranges(sorted(gears), reverse)
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if set(pool.map(run_wheel, jobs)) != set(gears):
            raise ValueError("Missing trials")
    check_folder(folder, gears)


def collect(args, names):
    if args.root.is_symlink() or {k.name for k in args.root.iterdir()} != set(PHASES):
        raise ValueError("Expected the two traversals")
    found = {}
    for phase in PHASES:
        folder = args.root / phase
        check_folder(folder, names)
        for k in names:
            row = load(folder / (k + ".json"), args, k)
            if encode(row) != encode(found.setdefault(k, row)):
                raise ValueError("Measurements failed to repeat")
    return found


def archive(args, info):
    record = args.mode == "record"
    if any(k.is_symlink() or record and k.exists() for k in (OUT, RAW)):
        raise ValueError("Use fresh report paths")
    if record:
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
    rows = op.archive(RAW, collect(args, info["jobs"]) if args.mode != "check" else None, record)
    results = {}
    states = 0
    for name, row in rows.items():
        if row["name"] != name or row["plan"] != args.plan or row["level"] != args.level:
            raise ValueError("Trial was reassigned")
        prof = info["profiles"][name]
        grade = a.evaluate(row, c.TORQUE, prof, info["fields"], info["limits"])
        results[name] = dict(**grade, mass_mDa=prof["mass_mDa"], fallback=prof["fallback"])
        states += sum(v["record"] is not None for v in static.states(row).values())
    decision = score.grade(info["jobs"], info["drawings"], results)
    out = dict(
        **args.source,
        raw=digest(RAW),
        nominal_pN_nm=c.TORQUE,
        jobs=info["jobs"],
        drawings=info["drawings"],
        states=states,
        repeated=states,
        results=results,
        decision=decision,
    )
    op.write_once(OUT, encode(out), not record)
    print(digest(OUT), states, decision["distinct"], decision["primary"], decision["lightest"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("control", "inputs", *PHASES, "record", "verify", "check"))
    parser.add_argument("--choices")
    parser.add_argument("--root", type=Path, default=Path("runs/four-cuts"))
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args()
    args.level = old.LEVEL
    if args.mode in (*PHASES, "control"):
        if digest(args.library) != p.original.LIBRARY:
            raise ValueError("Changed LAMMPS")
        rig.accessible(args.root, False, args.reserve_gb)
    if args.mode == "control":
        control(args)
        return
    if not args.choices:
        parser.error("Specify --choices")
    args.plan = args.choices
    panel, picks = vote.locked(args.plan)
    info, gears = geometry(panel, picks)
    args.source = dict(
        version="cut-load-test-1",
        rules=c.PIN,
        plan=picks["plan"],
        picks=args.plan,
        reference=old.PLAN,
        library=p.original.LIBRARY,
        runner=digest(Path(__file__)),
        analysis={m.__name__: digest(Path(m.__file__)) for m in (c, score, a, static, op, p, rig)},
    )
    if args.mode == "inputs":
        print(len(gears), {k: len(v.atoms) for k, v in gears.items()})
    elif args.mode in PHASES:
        sweep(args, info, gears)
    else:
        archive(args, info)


if __name__ == "__main__":
    main()
