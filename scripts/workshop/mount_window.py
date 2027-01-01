"""Test the preselected mounting change at every offset and integration step."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import mount_window as game
from atompile.fetch import digest
from nanollm.workshop import mount_window as sim

if __package__:
    from . import finer_mount as reference
else:
    import finer_mount as reference

io = reference.io
encode, stamp = io.encode, io.fingerprint
PHASES = reference.PHASES
ONE = reference.ONE
TOTAL = len(game.TRIES) * ONE
OUTPUT = Path("artifacts/runs/mount-window")
FILES = {k: f"motion-{i:03d}.json.gz" for i, k in enumerate(game.TRIES)}


def header(native):
    return dict(
        version=game.settings()["version"],
        protocol=game.PIN,
        manifest=game.MANIFEST,
        earlier=reference.header(native),
        runner=digest(Path(__file__)),
        scoring=digest(Path(game.__file__)),
        measurement=digest(Path(sim.__file__)),
    )


def load_previous(env, pin, meta):
    """Regrade the full 0.625 fs comparison and recover all earlier feedback cases."""
    prev = game.prior
    record = prev.design.light.read(prev.OUT, pin)
    if prev.RAW.is_symlink() or digest(prev.RAW) != record["archive"]:
        raise ValueError("Different earlier trajectory file")
    data = io.store.read(prev.RAW, reference.TOTAL)
    source = dict(**reference.grade(env, meta, data), archive=record["archive"])
    if encode(record) != encode(source):
        raise ValueError("The original three-grid comparison changed")
    earlier = dict(env[2])
    for item in data:
        case = tuple(item["case"])
        earlier[*case, prev.FINE] = reference.audit(env, case, item["launch"])
    rows = {(w, game.KNOWN[a], j, s, t): v for (w, a, j, s, t), v in earlier.items()}
    if set(rows) != set(game.REFERENCE):
        raise ValueError("Incomplete prior comparison")
    return rows


def check_controls(env, args):
    shapes, starts, _, seats, controls = env
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    if root.is_symlink():
        raise ValueError("Unsafe control path")
    path = root / "controls.json.gz"
    mark = header(reference.binary())
    keys = [(*case, step) for case in game.prior.CONTROLS for step in game.STEPS[:-1]]
    expected = dict(identity=mark, records=[stamp((seats[k[:-1]], controls[k])) for k in keys])
    if args.phase == "control":
        io.f.budget(root, args.reserve_gb, ONE)

        def visit(k):
            release, raw = sim.control(shapes, starts[k])
            if encode([release, raw]) != encode([seats[k[:-1]], controls[k]]):
                raise ValueError("Changed reference trajectory")
            game.prior.grade(starts[k], k[-1], release, raw)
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
    return game.decode(env[1][game.template(k)], k, record)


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
            start = env[1][game.template(k)]
            record = sim.measure(env[0], start, k)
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


def grade(env, info, rows, pin):
    previous = load_previous(env, pin, info["earlier"])
    trial = {}
    seats = {}
    for k, row in zip(game.TRIES, rows, strict=True):
        if set(row) != {"case", "launch"} or encode(row["case"]) != encode(list(k)):
            raise ValueError("Unexpected launch order")
        record = row["launch"]
        trial[k] = audit(env, k, record)
        key = k[:3]
        if encode(seats.setdefault(key, record["release"])) != encode(record["release"]):
            raise ValueError("Changed release pose at the same spacing and opening")
    n = sum(v["steps"] for v in trial.values())
    prefix = sum(v["drive_steps"] for v in trial.values())
    cfg = game.settings()
    if n > cfg["steps"] or prefix > cfg["controller_steps"] or len(seats) * 6 != len(trial):
        raise ValueError("Invalid step or release count")
    return dict(
        **info,
        previous=pin,
        measured=len(trial),
        repeated=len(trial),
        poses=len(seats),
        unseated=sum(v["angle"] is None for v in seats.values()),
        reused=len(previous),
        payload=stamp(rows),
        steps=n,
        controller_steps=prefix,
        **game.evaluate(previous, trial),
    )


def finish(env, args, info):
    create = args.phase == "record"
    if any(path.is_symlink() or path.exists() == create for path in (game.RAW, game.OUT)):
        raise ValueError("Use a fresh output for a new record")
    rows = io.store.read(game.RAW, TOTAL) if args.phase == "check" else collect(args.root, info)
    result = grade(env, info, rows, args.previous)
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
        result["panels"]["all_three"]["wheels"][game.CHILD]["proposed"]["count"],
        result["primary"],
        result["unseated"],
        result["steps"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("inputs", "control", *PHASES, "record", "verify", "check"))
    p.add_argument("--archive", type=Path, default=reference.DEFAULT)
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    p.add_argument("--sha256")
    p.add_argument("--previous")
    args = p.parse_args()
    if (args.phase in ("record", "verify", "check")) != (args.previous is not None):
        p.error("Supply --previous only for grading or verification")
    if not 1 <= args.workers <= 8 or (args.phase == "check") != (args.sha256 is not None):
        p.error("Choose 1–8 workers and provide --sha256 only when checking a public result")
    if args.phase == "check" and (
        not reference.prev.joined.valid(args.sha256) or digest(game.OUT) != args.sha256
    ):
        p.error("Wrong report")
    game.settings()
    env = reference.load_archive(args.archive, args.manifest)
    if args.phase == "inputs":
        initial = game.prior.panel(env[2], game.STEPS[:-1])
        for k in game.TRIES:
            game.setup(env[1][game.template(k)], k)
        print(len(env[2]), len(env[3]), initial["lead"], stamp(list(env[4])))
        return
    if args.phase == "check":
        info = header(game.prior.design.light.read(game.OUT, args.sha256)["earlier"]["build"])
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
