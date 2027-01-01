"""Select one wheel per static panel, replay the mount and compare the long drives."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from atompile import light_drive as rule
from atompile.fetch import digest
from nanollm.workshop import light_drive as build

if __package__:
    from . import cut_load_test as static
    from . import drive_verified as reference
else:
    import cut_load_test as static
    import drive_verified as reference

common = reference.start
drive = rule.drive
f, op, store = common.f, common.op, common.store
encode, fingerprint = common.encode, common.fingerprint
read, both, closed, path = common.read, common.both, common.closed, common.path
sample, audit = common.sample, reference.base.audit
PHASES, LIMIT = common.PHASES, common.LIMIT
ARCHIVE = LIMIT * 32
ROOT = rule.ROOT
FINAL = ROOT / "light-drive.json"
INDEX = ROOT / "light-drive-panels.json"


def output(panel, choice=False):
    if panel not in rule.PANELS:
        raise ValueError("Unknown panel")
    return ROOT / ("light-drive-" + panel + ("-choice" if choice else "") + ".json")


def write(dest, obj, create, reserve):
    if dest.is_symlink() or create and dest.exists():
        raise ValueError("Use a fresh report path")
    if create:
        f.budget(dest.parent, reserve, len(encode(obj)))
    op.write_once(dest, encode(obj), not create)
    return digest(dest)


def choose(args):
    """Lock the exact static ordering before computing any launch in that panel."""
    record = rule.shortlist(args.panel, args.source)
    target = output(args.panel, True)
    pin = write(target, record, args.phase == "select", args.output_reserve_gb)
    if args.phase != "select" and args.choice != pin:
        raise ValueError("Require the published choice digest")
    if args.phase in ("select", "review"):
        print(args.panel, pin, len(record["order"]), record["selected"], record["order"][0])
    return record


def environment(simulate):
    cfg = rule.settings()
    env = common.prepare(simulate)
    lock = cfg["sources"]["reports/common-drive-mounts.json"]
    mounts, previous = common.locked(env, lock)
    if mounts[drive.TARGET] != rule.MOUNT or lock != reference.short.CALIBRATION:
        raise ValueError("Incorrect drive calibration")
    env.known = reference.header(env, "confirm", lock)
    env.mounts = mounts
    env.calibration = previous
    return env


def install(env, record, choice):
    pair, drawing = build.body(record, static.old.plan.service.exterior)
    name = record["selected"]
    if name in env.pairs or name in drive.NAMES:
        raise ValueError("Repeated gear identity")
    env.pairs[name] = pair
    config = {name: rule.MOUNT}
    span, shift, method, length = drive.location(name, rule.ARM, config)
    env.stamp = dict(
        version=record["version"],
        protocol=rule.PIN,
        panel=record["panel"],
        source=record["source"],
        choice=choice,
        solver=digest(Path(build.__file__)),
        rules=digest(Path(rule.__file__)),
        runner=digest(Path(__file__)),
        reference=fingerprint(env.known),
        drawing=drawing,
        span_A=span,
        axial_A=shift,
        control=method,
        windows=length,
    )
    return config


def control(args, env):
    """Reintegrate the original Common Drive controls in a fresh folder."""
    if args.root.is_symlink():
        raise ValueError("Need a regular drive directory")
    ctrl = SimpleNamespace(
        root=args.root, phase=args.phase, workers=args.workers, reserve_gb=args.reserve_gb
    )
    common.controls(ctrl, env)


def run(args, env, selection, name):
    order = rule.layout(name)
    root = args.root / args.panel
    folder = root / args.phase
    again = args.phase == PHASES[1]
    if root.is_symlink() or folder.is_symlink():
        raise ValueError("Use regular run directories")
    if not again and (root / PHASES[1]).exists():
        raise ValueError("Already started the repeat")
    if again:
        closed(root / PHASES[0], order)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(root, args.reserve_gb, LIMIT * len(order))
    stamp = fingerprint(env.stamp)

    def visit(key):
        dest = path(folder, key)
        if not dest.exists():
            if again:
                read(root, PHASES[0], key, stamp)
            f.budget(root, args.reserve_gb, LIMIT * (args.workers + 1))
            item = sample(env, key, selection, again)
            audit(env, item, key, selection)
            store.save(dest, dict(run=stamp, phase=args.phase, key=key, rows=item), LIMIT)
        data = both(root, key, stamp) if again else read(root, args.phase, key, stamp)
        marks = audit(env, data, key, selection)
        return sum(g["steps"] for g in marks.values())

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        count = 0
        for i, steps in enumerate(pool.map(visit, reversed(order) if again else order), 1):
            count += steps
            if i % 8 == 0:
                print(args.panel, args.phase, i, "of", len(order), count, "steps", flush=True)
    closed(folder, order)


def collect(args, env, name):
    root = args.root / args.panel
    if root.is_symlink():
        raise ValueError("Unexpected link in trajectory folder")
    keys = rule.layout(name)
    for phase in PHASES:
        closed(root / phase, keys)
    stamp = fingerprint(env.stamp)
    return [both(root, k, stamp) for k in keys]


def score(env, record, data):
    marks, pairs = build.measurements(env, record["selected"], data, audit, encode)
    result = rule.result(record, marks)
    if len(marks) != 64 or len(pairs) != 32:
        raise ValueError("Missing drive attempts")
    return dict(
        **env.stamp,
        attempts=len(marks),
        repeated=len(marks),
        payload=fingerprint(data),
        result=result,
    ), pairs


def report(args, env, record):
    dest = output(record["panel"])
    archive = dest.with_suffix(".json.gz")
    create = args.phase == "record"
    if any(q.is_symlink() or create and q.exists() for q in (dest, archive)):
        raise ValueError("Use fresh report and trajectory paths")
    data = (
        store.read(archive, ARCHIVE)
        if args.phase == "check"
        else collect(args, env, record["selected"])
    )
    doc, pairs = score(env, record, data)
    if create:
        f.budget(dest.parent, args.output_reserve_gb, ARCHIVE)
        store.save(archive, data, ARCHIVE)
    if encode(data) != encode(store.read(archive, ARCHIVE)):
        raise ValueError("Different drive histories")
    result = dict(**doc, archive=digest(archive))
    pin = write(dest, result, create, args.output_reserve_gb)
    if args.phase == "check" and args.sha256 != pin:
        raise ValueError("Require published drive result")
    print(
        record["panel"],
        pin,
        result["result"]["static"],
        result["result"]["motion"]["passing"],
        result["result"]["joint_pass"],
    )
    return result, pairs


def controls(env, pin):
    """Replay the full parent report and extract both nominal comparison panels."""
    dest = common.OUTPUTS["confirm"]
    archive = dest.with_suffix(".json.gz")
    if dest.is_symlink() or digest(dest) != pin or archive.is_symlink():
        raise ValueError("Need the complete drive confirmation")
    data = store.read(archive, common.ARCHIVE)
    grades = reference.evaluate(env, "confirm", env.mounts, data, env.calibration)
    result = dict(**env.known, **grades, archive=digest(archive), payload=fingerprint(data))
    op.write_once(dest, encode(result), True)
    rows = {}
    for name in (drive.TARGET, drive.BASE):
        group = [v for v in data if v["key"][:2] == [name, rule.ARM]]
        config = {name: env.mounts[name]}
        marks = {}
        for key, item in zip(rule.layout(name), group, strict=True):
            marks.update(audit(env, item, key, config))
        pairs = rule.paired(name, marks)
        mass = env.identity["drawings"][name]["mass_mDa"]
        if drive.aggregate(pairs, mass) != grades["scores"]["nominal"][name]:
            raise ValueError("Nominal scores disagree")
        rows[name] = (pairs, mass)
    return rows


def compile_results(args, env):
    create = args.phase == "combine"
    refs = controls(env, args.baseline)
    results, panels, comparisons = {}, {}, {}
    followers = set()
    for panel, token in zip(rule.PANELS, args.reports, strict=True):
        doc = rule.read(output(panel), token)
        data = SimpleNamespace(
            phase="check",
            panel=panel,
            source=doc["source"],
            choice=doc["choice"],
            sha256=token,
            output_reserve_gb=args.output_reserve_gb,
        )
        record = choose(data)
        install(env, record, data.choice)
        measured, pairs = report(data, env, record)
        panels[panel] = dict(
            source=data.source,
            choice=data.choice,
            report=token,
            archive=measured["archive"],
            entries=len(record["order"]),
        )
        results[panel] = measured["result"]
        followers.add(measured["drawing"]["follower"])
        comparisons[panel] = {
            name: build.contrast(pairs, rule.MASS, control, mass)
            for name, (control, mass) in refs.items()
        }
    if len(followers) != len(rule.PANELS):
        raise ValueError("Repeated physical nominee")
    decision = rule.compare(results)
    inputs = dict(protocol=rule.PIN, panels=panels, baseline=args.baseline)
    index = write(INDEX, inputs, create, args.output_reserve_gb)
    scores = {
        k: dict(mass_mDa=m, mount=env.mounts[k], score=drive.aggregate(p, m))
        for k, (p, m) in refs.items()
    }
    final = dict(
        version=rule.settings()["version"],
        protocol=rule.PIN,
        inputs=index,
        decision=decision,
        comparisons=comparisons,
        controls=scores,
    )
    digest_out = write(FINAL, final, create, args.output_reserve_gb)
    if not create and args.sha256 != digest_out:
        raise ValueError("Need the complete result digest")
    print(index, digest_out, decision["qualified"], decision["winners"])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "phase",
        choices=(
            "select",
            "review",
            "control",
            "inputs",
            *PHASES,
            "record",
            "verify",
            "check",
            "combine",
            "replay",
        ),
    )
    cli.add_argument("--panel", choices=tuple(rule.PANELS))
    cli.add_argument("--source")
    cli.add_argument("--choice")
    cli.add_argument("--sha256")
    cli.add_argument("--baseline")
    cli.add_argument("--reports", nargs=len(rule.PANELS))
    cli.add_argument("--root", type=Path, default=Path("runs/light-drive"))
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=8)
    args = cli.parse_args(argv)
    if args.phase in ("combine", "replay"):
        if not args.baseline or not args.reports:
            cli.error("Supply five panel results in config order and the baseline SHA-256")
        compile_results(args, environment(False))
        return
    if args.phase == "control":
        control(args, environment(True))
        return
    if not args.panel or not args.source:
        cli.error("Supply a panel and the SHA-256 of its static measurements")
    record = choose(args)
    if args.phase in ("select", "review"):
        return
    env = environment(args.phase in PHASES)
    selection = install(env, record, args.choice)
    if args.phase in PHASES:
        control(args, env)
        run(args, env, selection, record["selected"])
    elif args.phase == "inputs":
        print(
            args.panel, record["selected"], fingerprint(env.stamp), env.stamp["drawing"]["mass_mDa"]
        )
    else:
        report(args, env, record)


if __name__ == "__main__":
    main()
