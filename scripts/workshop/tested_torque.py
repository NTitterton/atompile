"""Measure all eight signed loads at each torque. Always check the 24 reference trials."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from atompile import tested_torque as study
from atompile.fetch import digest

if __package__:
    from . import second_rest as rest
else:
    import second_rest as rest

ls = rest.ls
op, rig, encode = ls.op, ls.rig, ls.encode
OUT = Path("reports/tested-torque.json")
RAW = Path("reports/tested-torque.json.gz")
STAGES = (*ls.PHASES, "record", "verify", "check")


def inputs():
    cfg = study.plan()
    study.sources(cfg)
    if cfg["engine"] != ls.p.original.LIBRARY:
        raise ValueError("Different simulation library")
    panel, votes = ls.original.vote.locked(cfg["sources"][str(ls.study.VOTES)])
    jobs = {k: v for k, v in votes["jobs"].items() if k.startswith("four-")}
    if set(jobs) != set(cfg["arms"].values()):
        raise ValueError("Expected precisely the four original nominations")
    info, gears = ls.original.geometry(panel, dict(jobs=jobs))
    direct = op.archive(ls.original.RAW, None, False)
    choices = json.loads(ls.original.OUT.read_bytes())
    for name in jobs:
        z = direct[name]["zero"]
        if (
            info["profiles"][name]["mass_mDa"] != study.MASS
            or info["drawings"][name] != choices["drawings"][name]
            or study.service.arc.point(z, 0, info["limits"]) != "resolved"
        ):
            raise ValueError("Different equilibrium, drawing or budget")
    recipe = rest.test.plan()
    _, (_, frames, records, old, prior) = rest.inputs(recipe)
    match = cfg["arms"]["original"]
    if (
        recipe["wheel"] != match
        or cfg["arms"]["shifted"] != match
        or info["fields"] != prior["fields"]
        or info["limits"] != prior["limits"]
    ):
        raise ValueError("Different shifted case or supports")
    zeros = {arm: direct[name]["zero"] for arm, name in cfg["arms"].items()}
    zeros["shifted"] = old["26+"]["release"]
    if zeros["shifted"]["record"] != records["B"] or zeros["original"]["record"] != records["A"]:
        raise ValueError("Wrong pair of initial shapes")
    refs = {arm: v["record"] for arm, v in zeros.items()}
    raw = op.archive(ls.RAW, None, False)
    paths = rest.unpack(rest.RAW)
    known = {
        "shared": raw[ls.key(cfg["arms"]["shared"], "half")]["directions"],
        "original": old,
        "shifted": {tag: paths["B-" + tag]["trial"] for tag in study.steps.TAGS},
    }
    ready = SimpleNamespace(
        cfg=cfg, info=info, gears=gears, zeros=zeros, refs=refs, shifted=frames["B"], known=known
    )
    ready.control = replay(ready)
    return ready


def row(key, setup, dirs):
    arm, peak = study.jobs()[key]
    return dict(
        arm=arm,
        peak=peak,
        protocol=study.PIN,
        wheel=setup.cfg["arms"][arm],
        start=setup.refs[arm]["state_sha256"],
        directions=dirs,
    )


def replay(setup):
    """Regrade earlier trajectories with the new reader, using no new force runs."""
    steps = json.loads(ls.OUT.read_bytes())
    second = json.loads(rest.OUT.read_bytes())
    out = {}
    for arm in study.KNOWN:
        key = f"{arm}-1070"
        item = row(key, setup, setup.known[arm])
        grades = study.trial(item, key, setup.cfg, setup.refs[arm], setup.info, setup.known)
        for tag, value in grades.items():
            if arm == "shifted":
                expected = second["results"]["B"][tag]["load"]
            else:
                expected = steps["results"][item["wheel"]]["half"][tag]
            if any(expected[k] != v for k, v in value.items() if k != "first_mdeg"):
                raise ValueError("Missed original records")
        out[arm] = study.at_level(grades)
    return out


def simulate(args, folder, task, zero, gear, info, start):
    sim = rig.Simulator.local()
    if task["arm"] == "shifted":
        blob = np.asarray(start, dtype="<f8").tobytes()
        if hashlib.sha256(blob).hexdigest() != task["start"] or start.shape != (len(gear.atoms), 6):
            raise ValueError("Changed shifted start")
        with (folder / "zero.bin").open("xb") as f:
            f.write(blob)
        metric = ls.p.scale.metric(ls.p.model.Fixture.build(gear, 0))
    else:
        if start is not None:
            raise ValueError("Extra initial state")
        _, start, metric = ls.read_start(sim, args, gear, folder, dict(zero=zero))
    for pair, sign in op.ranges(ls.original.a.AXES, args.mode == "repeat"):
        tag = ls.original.a.key(pair, sign)
        sub = folder / tag
        sub.mkdir()
        path = ls.attempt(
            sim,
            args,
            gear,
            metric,
            (zero["record"], start),
            pair,
            sign,
            sub,
            (study.START, task["peak"]),
            info["limits"],
        )
        task["directions"][tag] = path
    return ls.inspect(folder, dict(zero=zero, directions=task["directions"]), len(gear.atoms))


def one(job):
    args, key, cfg, task, gear, info, zero, start, known = job
    dest = args.root / args.mode / (key + ".json")

    def checked(value):
        return study.trial(value, key, cfg, zero["record"], info, known)

    if dest.is_symlink():
        raise ValueError("Unexpected path")
    if not dest.exists():
        rig.f.budget(args.root, args.reserve_gb, 30_000_000)
        with TemporaryDirectory(dir=args.root) as d:
            n = simulate(args, Path(d), task, zero, gear, info, start)
            grades = checked(task)
            if n != 1 + sum(len(v["hashes"]) for v in grades.values()):
                raise ValueError("Unexpected state count")
            rig.save(dest, encode(dict(source=args.pin, path=task)))
    save = ls.read(dest)
    checked(unpack(save, args.pin))
    if args.mode == "repeat" and encode(save) != encode(ls.read(args.root / "measure" / dest.name)):
        raise ValueError("Changed path on reverse traversal")
    return key


def unpack(cache, pin):
    if set(cache) != {"source", "path"} or cache["source"] != pin:
        raise ValueError("Different simulation source")
    return cache["path"]


def engine(path, cfg):
    # Shared libraries can be symbolic links to versioned, pinned files.
    target = path.resolve(strict=True)
    if not target.is_file() or digest(target) != cfg["engine"]:
        raise ValueError("Different LAMMPS library")
    return target


def sweep(args, setup):
    args.library = engine(args.library, setup.cfg)
    tasks = study.jobs()
    repeat = args.mode == "repeat"
    if repeat:
        ls.original.check_folder(args.root / "measure", tasks)
    elif (args.root / "repeat").exists():
        raise ValueError("Already started the return traversal")
    for directory in (args.root, args.root / args.mode):
        rig.accessible(directory, False, args.reserve_gb)
    rig.f.budget(args.root, args.reserve_gb, 30_000_000 * args.workers + op.LIMIT)
    work = []
    for key in op.ranges(list(tasks), repeat):
        task = row(key, setup, {})
        arm = task["arm"]
        init = setup.shifted if arm == "shifted" else None
        work.append(
            (
                args,
                key,
                setup.cfg,
                task,
                setup.gears[task["wheel"]],
                setup.info,
                setup.zeros[arm],
                init,
                setup.known,
            )
        )
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for idx, value in enumerate(pool.map(one, work), 1):
            if value != work[idx - 1][1]:
                raise ValueError("Wrong result")
            print(args.mode, idx, "of", len(tasks), value, flush=True)
    ls.original.check_folder(args.root / args.mode, tasks)


def source(setup):
    return dict(
        version="tested-torque-1",
        protocol=study.PIN,
        engine=setup.cfg["engine"],
        runner=digest(Path(__file__)),
        code={
            Path(m.__file__)
            .resolve()
            .relative_to(Path(__file__).resolve().parents[2])
            .as_posix(): digest(Path(m.__file__))
            for m in (
                study,
                study.service,
                study.service.rt,
                study.steps,
                rest.test,
                rest.test.shape,
                ls.service,
                op,
                op.cycles,
                ls.p,
                ls.p.original,
                ls.p.model,
                rig,
            )
        },
        origins={k: v["state_sha256"] for k, v in setup.refs.items()},
        history=setup.control,
        drawings=setup.info["drawings"],
    )


def report(args, setup):
    create = args.mode == "record"
    if any(path.is_symlink() or create and path.exists() for path in (OUT, RAW)):
        raise ValueError("Need fresh report paths")
    if create:
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
    values = None if args.mode == "check" else ls.collect(args, study.jobs())
    if values is not None:
        values = {k: unpack(v, args.pin) for k, v in values.items()}
        study.grade(values, setup.cfg, setup.refs, setup.info, setup.known)
    raw = op.archive(RAW, values, create)
    result = study.grade(raw, setup.cfg, setup.refs, setup.info, setup.known)
    doc = dict(**source(setup), raw=digest(RAW), **result)
    op.write_once(OUT, encode(doc), not create)
    print(digest(OUT), result["attempts"], result["states"])
    print(result["primary_and_secondary"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("inputs", *STAGES))
    p.add_argument("--root", type=Path, default=Path("runs/tested-torque"))
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    args = p.parse_args()
    setup = inputs()
    args.pin = hashlib.sha256(encode(source(setup))).hexdigest()
    if args.mode == "inputs":
        print(study.PIN, len(study.jobs()), args.pin)
        print({k: v["passes"] for k, v in setup.control.items()})
    elif args.mode in ls.PHASES:
        sweep(args, setup)
    else:
        report(args, setup)


if __name__ == "__main__":
    main()
