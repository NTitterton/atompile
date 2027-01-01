"""Test all signed feedback starts again at 0.625 fs, retaining completed misses."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import finer_mount as game
from atompile.fetch import digest
from nanollm.workshop import finer_mount as sim

if __package__:
    from . import light_drive as io
else:
    import light_drive as io

prev = game.previous
PHASES = ("measure", "repeat")
ONE = 124_000
TOTAL = len(game.TRIES) * ONE
DEFAULT = Path("artifacts/experiments/split-tolerance")
OUTPUT = Path("artifacts/runs/finer-mount")
encode, stamp = io.encode, io.fingerprint
FILES = {k: f"motion-{i:03d}.json.gz" for i, k in enumerate(game.TRIES)}


def header(native):
    if set(native) != {"_contact.so", "_governor.so"} or not all(
        map(prev.joined.valid, native.values())
    ):
        raise ValueError("Unexpected native build")
    modules = (
        game,
        sim,
        sim.solver,
        sim.history,
        sim.history.slow,
        sim.history.fast,
        sim.history.fast.earlier,
        sim.gov,
        sim.parts,
        sim.archive,
        sim.archive.beam,
        sim.history.drive,
        sim.history.fast.torque,
        sim.gov.coupled,
        prev,
        prev.shaft,
        game.design,
        game.drive,
        game.base,
        game.feedback,
        game.feedback.sparse,
        game.fb,
    )
    src = Path(sim.__file__).resolve().parent.parent
    return dict(
        version=game.settings()["version"],
        manifest=game.MANIFEST,
        protocol=game.PIN,
        runner=digest(Path(__file__)),
        modules={m.__name__: digest(Path(m.__file__)) for m in modules},
        kernels={
            p: digest(src / p)
            for p in (
                "transmission/governor.c",
                "transmission/chain.c",
                "gears/trajectory.c",
                "gears/contact.c",
                "gears/contact_checked.c",
            )
        },
        build=native,
        controls=stamp([list((*k, s)) for k in game.CONTROLS for s in game.STEPS[:-1]]),
    )


def binary():
    return {p.name: digest(p) for p in (sim.gov.LIBRARY, sim.parts.LIBRARY)}


def load_archive(path, pin):
    if pin != game.MANIFEST:
        raise ValueError("Need the verified Split Tolerance archive")
    db = prev.evidence(path, sha256=pin)
    seen, old, seats, replay = game.inputs(db)
    return prev.library(db), seen, old, seats, replay


def check_controls(env, args):
    shapes, starts, _, seats, controls = env
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    if root.is_symlink():
        raise ValueError("Unsafe control path")
    path = root / "controls.json.gz"
    mark = header(binary())
    keys = [(*case, step) for case in game.CONTROLS for step in game.STEPS[:-1]]
    expected = dict(identity=mark, records=[stamp((seats[k[:-1]], controls[k])) for k in keys])
    if args.phase == "control":
        io.f.budget(root, args.reserve_gb, ONE)

        def visit(k):
            release, raw = sim.simulate(shapes, starts[k], reference=True)
            if encode([release, raw]) != encode([seats[k[:-1]], controls[k]]):
                raise ValueError("Changed reference trajectory")
            game.grade(starts[k], k[-1], release, raw)
            return stamp((release, raw))

        with ThreadPoolExecutor(max_workers=min(4, args.workers)) as pool:
            if list(pool.map(visit, keys)) != expected["records"]:
                raise ValueError("Changed control sequence")
        if not path.exists() and not path.is_symlink():
            io.store.save(path, expected, ONE)
    if path.is_symlink() or encode(io.store.read(path, ONE)) != encode(expected):
        raise ValueError("Missing or changed reference")
    return mark


def directory(root, phase, *, complete=False):
    if root.is_symlink() or phase not in PHASES or (root / phase).is_symlink():
        raise ValueError("Unexpected directory")
    home = root / phase
    if not complete:
        home.mkdir(exist_ok=True)
    entries = list(home.iterdir())
    if (
        any(v.is_symlink() or not v.is_file() for v in entries)
        or not {x.name for x in entries} <= set(FILES.values())
        or complete
        and len(entries) != len(FILES)
    ):
        raise ValueError("Unexpected measurement inventory")
    return home


def load(root, phase, k, tag):
    path = root / phase / FILES[k]
    if path.is_symlink():
        raise ValueError("Untrusted record path")
    row = io.store.read(path, ONE)
    if encode(row) != encode(dict(phase=phase, identity=tag, case=list(k), launch=row["launch"])):
        raise ValueError("Changed measurement identity")
    return row["launch"]


def audit(env, k, record):
    _, starts, _, seats, _ = env
    s = starts[*k, "1.25fs"]
    if (
        set(record) != {"source_id", "release", "raw"}
        or record["source_id"] != s["id"]
        or encode(record["release"]) != encode(seats[k])
    ):
        raise ValueError("Changed assembly or release")
    return game.grade(s, game.FINE, record["release"], record["raw"])


def run(env, args, info):
    phase, root = args.phase, args.root
    tag = stamp(info)
    again = phase == "repeat"
    if again:
        directory(root, "measure", complete=True)
    elif (root / "repeat").exists() or (root / "repeat").is_symlink():
        raise ValueError("Second pass has started")
    folder = directory(root, phase)

    def visit(k):
        path = folder / FILES[k]
        if again:
            other = load(root, "measure", k, tag)
        if path.is_symlink():
            raise ValueError("Unsafe work path")
        if not path.exists():
            io.f.budget(root, args.reserve_gb, ONE * (args.workers + 1))
            start = env[1][*k, "1.25fs"]
            release, raw = sim.simulate(env[0], start)
            record = dict(source_id=start["id"], release=release, raw=raw)
            audit(env, k, record)
            io.store.save(path, dict(identity=tag, phase=phase, case=list(k), launch=record), ONE)
        current = load(root, phase, k, tag)
        if again and encode(other) != encode(current):
            raise ValueError("Different measurement on the second pass")
        return audit(env, k, current)["steps"]

    n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j, count in enumerate(
            pool.map(visit, reversed(game.TRIES) if again else game.TRIES), 1
        ):
            n += count
            if j % 8 == 0 or j == 1:
                print(phase, j, "of", len(game.TRIES), "starts", n, "steps", flush=True)
    directory(root, phase, complete=True)


def collect(root, info):
    for phase in PHASES:
        directory(root, phase, complete=True)
    rows = []
    tag = stamp(info)
    for k in game.TRIES:
        a, b = [load(root, p, k, tag) for p in PHASES]
        if encode(a) != encode(b):
            raise ValueError("Different records")
        rows.append(dict(case=list(k), launch=a))
    return rows


def grade(env, info, rows):
    trial = {}
    for k, r in zip(game.TRIES, rows, strict=True):
        if set(r) != {"case", "launch"} or encode(r["case"]) != encode(list(k)):
            raise ValueError("Different order")
        trial[k] = audit(env, k, r["launch"])
    n = sum(r["steps"] for r in trial.values())
    extra = sum(r["drive_steps"] for r in trial.values())
    cfg = game.settings()
    if n > cfg["limit_steps"] or extra > cfg["controller_steps"]:
        raise ValueError("Duration exceeded")
    return dict(
        **info,
        measured=len(trial),
        repeated=len(trial),
        reused=len(env[2]),
        steps=n,
        controller_steps=extra,
        payload=stamp(rows),
        **game.compare(env[2], trial),
    )


def finish(env, args, info):
    create = args.phase == "record"
    if any(path.is_symlink() or path.exists() == create for path in (game.RAW, game.OUT)):
        raise ValueError("Use a fresh output for a new record")
    rows = io.store.read(game.RAW, TOTAL) if args.phase == "check" else collect(args.root, info)
    result = grade(env, info, rows)
    if create:
        io.f.budget(game.RAW.parent, args.output_reserve_gb, TOTAL)
        io.store.save(game.RAW, rows, TOTAL)
    if encode(rows) != encode(io.store.read(game.RAW, TOTAL)):
        raise ValueError("Different archived launches")
    mark = io.write(
        game.OUT, dict(**result, archive=digest(game.RAW)), create, args.output_reserve_gb
    )
    print(
        mark,
        result["all_three"]["lead"],
        result["primary"],
        result["strict"],
        result["steps"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("inputs", "control", *PHASES, "record", "verify", "check"))
    p.add_argument("--archive", type=Path, default=DEFAULT)
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    p.add_argument("--sha256")
    args = p.parse_args()
    if not 1 <= args.workers <= 8 or (args.phase == "check") != (args.sha256 is not None):
        p.error("Choose 1–8 workers and provide --sha256 only when checking a public result")
    if args.phase == "check" and (
        not prev.joined.valid(args.sha256) or digest(game.OUT) != args.sha256
    ):
        p.error("Wrong report")
    env = load_archive(args.archive, args.manifest)
    if args.phase == "inputs":
        initial = game.panel(env[2], game.STEPS[:-1])
        print(len(env[2]), len(env[3]), initial["lead"], stamp(list(env[4])))
        return
    if args.phase == "check":
        info = header(game.design.light.read(game.OUT, args.sha256)["build"])
    else:
        info = check_controls(env, args)
    if args.phase == "control":
        print(stamp(info), len(env[4]), flush=True)
    elif args.phase in PHASES:
        run(env, args, info)
    else:
        finish(env, args, info)


if __name__ == "__main__":
    main()
