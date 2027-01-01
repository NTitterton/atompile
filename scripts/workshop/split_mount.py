"""Fresh trials for shaft-spacing tolerance and full-torque starts on two selected wheels."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from atompile import split_mount as p
from atompile.fetch import digest

if __package__:
    from . import split_drive as sx
else:
    import split_drive as sx

d, encode, fingerprint = sx.drive, sx.encode, sx.stamp
LIMIT = d.LIMIT * len(p.schedule())


def setup(phase):
    cfg = p.settings()
    versions = cfg["sources"]
    prior = p.light.read(p.nominal.OUT, versions[str(p.nominal.OUT)])
    p.nominal_check(prior)
    source = sx.setup(
        SimpleNamespace(phase=phase, source=prior["source"], reference=prior["reference"])
    )
    env = source[0]
    payload = d.store.read(p.nominal.RAW, sx.ARCHIVE)
    fresh = dict(**sx.assess(source, payload), archive=digest(p.nominal.RAW))
    if (
        encode(fresh) != encode(prior)
        or prior["reference"] != versions["reports/light-drive-evolved.json"]
    ):
        raise ValueError("Changed nominal measurements")
    for name, token in zip(p.WHEELS, cfg["followers"], strict=True):
        if env.stamp["drawings"][name]["follower"] != token:
            raise ValueError("Different rotor")
    _, child = d.build.measurements(env, p.CHILD, payload[p.CHILD], d.audit, encode)
    parent = d.store.read(Path("reports/light-drive-evolved.json.gz"), d.ARCHIVE)
    origins = {
        (name, x["key"][2]): encode(x["release"])
        for name, rows in [(p.CHILD, payload[p.CHILD]), (p.PARENT, parent)]
        for x in rows
    }
    env.stamp = dict(
        version=cfg["version"],
        protocol=p.PIN,
        nominal=versions[str(p.nominal.OUT)],
        previous=fingerprint(env.stamp),
        runner=digest(Path(__file__)),
        scorer=digest(Path(p.__file__)),
    )
    return env, {p.CHILD: child, p.PARENT: source[-1]}, origins


def launch(args, env):
    d.control(args, env)
    root = args.root / "signed"
    order = p.schedule()
    phase = args.phase
    folder = root / phase
    repeat = phase == d.PHASES[1]
    if root.is_symlink() or folder.is_symlink():
        raise ValueError("Use regular directories")
    if repeat:
        d.closed(root / d.PHASES[0], order)
    elif (root / d.PHASES[1]).exists():
        raise ValueError("Repeat already started")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    d.f.budget(root, args.reserve_gb, LIMIT)
    stamp = fingerprint(env.stamp)

    def visit(key):
        dest = d.path(folder, key)
        if not dest.exists():
            if repeat:
                d.read(root, d.PHASES[0], key, stamp)
            d.f.budget(root, args.reserve_gb, d.LIMIT * (args.workers + 1))
            row = d.sample(env, key, p.INDEX, repeat)
            d.audit(env, row, key, p.INDEX)
            d.store.save(dest, dict(run=stamp, phase=phase, key=key, rows=row), d.LIMIT)
        row = d.both(root, key, stamp) if repeat else d.read(root, phase, key, stamp)
        grades = d.audit(env, row, key, p.INDEX)
        return sum(x["steps"] for x in grades.values())

    with ThreadPoolExecutor(args.workers) as pool:
        steps = 0
        for i, n in enumerate(pool.map(visit, reversed(order) if repeat else order), 1):
            steps += n
            if i % 8 == 0:
                print(phase, i, "of", len(order), "pairs", steps, "steps", flush=True)
    d.closed(folder, order)


def assess(source, rows):
    env, old, origins = source
    seats = {}
    all_pairs = {name: dict(old[name]) for name in p.WHEELS}
    grades = []
    for key, row in zip(p.schedule(), rows, strict=True):
        name, arm, j, step = key
        a = encode(row["release"])
        if seats.setdefault(key[:3], a) != a or arm == "step" and a != origins[name, j]:
            raise ValueError("Different seat at fixed spacing")
        for (_, _, _, _, direction), mark in d.audit(env, row, key, p.INDEX).items():
            cell = all_pairs[name].setdefault((arm, j, direction), {})
            if step in cell:
                raise ValueError("Duplicate start")
            cell[step] = mark
            grades.append(mark)
    steps = sum(g["steps"] for g in grades)
    control = sum(g["controller_steps"] for g in grades)
    if (
        len(grades) != 384
        or len(seats) != 96
        or not 0 <= steps <= 387072000
        or not 0 <= control <= 10752000
    ):
        raise ValueError("Different motion budget")
    return dict(
        **env.stamp,
        measured=len(grades),
        repeated=len(grades),
        reused=128,
        steps=steps,
        controller_steps=control,
        payload=fingerprint(rows),
        **p.compare(all_pairs),
    )


def finish(args, source):
    create = args.phase == "record"
    if any(f.is_symlink() or f.exists() == create for f in (p.RAW, p.OUT)):
        raise ValueError("Use a fresh report or verify the existing files")
    if args.phase == "check":
        rows = d.store.read(p.RAW, LIMIT)
    else:
        root = args.root / "signed"
        if root.is_symlink():
            raise ValueError("Unexpected link")
        for phase in d.PHASES:
            d.closed(root / phase, p.schedule())
        token = fingerprint(source[0].stamp)
        rows = [d.both(root, key, token) for key in p.schedule()]
    summary = assess(source, rows)
    if create:
        d.f.budget(p.RAW.parent, args.output_reserve_gb, LIMIT)
        d.store.save(p.RAW, rows, LIMIT)
    if encode(rows) != encode(d.store.read(p.RAW, LIMIT)):
        raise ValueError("Changed trajectories")
    receipt = dict(**summary, archive=digest(p.RAW))
    pin = d.write(p.OUT, receipt, create, args.output_reserve_gb)
    if args.phase == "check" and pin != args.sha256:
        raise ValueError("Different published report")
    print(pin, summary["decision"]["primary"], summary["decision"]["strict"], summary["steps"])


def main(argv=None):
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("phase", choices=("control", "inputs", *d.PHASES, "record", "verify", "check"))
    q.add_argument("--root", type=Path, default=Path("runs/split-mount"))
    q.add_argument("--reserve-gb", type=float, default=12)
    q.add_argument("--output-reserve-gb", type=float, default=10)
    q.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    q.add_argument("--sha256")
    args = q.parse_args(argv)
    if (args.phase == "check") != (args.sha256 is not None) or args.root.is_symlink():
        q.error("Use a regular drive directory and supply a result digest only for check")
    if args.phase == "control":
        d.control(args, d.environment(True))
        return
    source = setup(args.phase)
    if args.phase == "inputs":
        print(fingerprint(source[0].stamp), len(p.schedule()), [len(x) for x in source[1].values()])
    elif args.phase in d.PHASES:
        launch(args, source[0])
    else:
        finish(args, source)


if __name__ == "__main__":
    main()
