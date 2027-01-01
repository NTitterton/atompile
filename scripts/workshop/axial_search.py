"""Move one prepared rotor along its shaft. Publish the choice before confirmation."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile import axial_search as api
from atompile.fetch import digest

if __package__:
    from . import shaft_spacing as old
else:
    import shaft_spacing as old

solver, store, encode = old.solver, old.store, old.encode
PHASES = old.PHASES
OUTPUT = {
    "calibrate": Path("reports/axial-search.json"),
    "confirm": Path("reports/axial-launch.json"),
}
LIMIT = 36_000_000
CHUNK = 408
BOUNDS = {"calibrate": 96_000, "confirm": 365_000}


def files(stage):
    path = OUTPUT[stage]
    if stage == "calibrate":
        return [path.with_name(f"{path.stem}-{i}.json.gz") for i in (1, 2, 3)]
    return [path.with_suffix(".json.gz")]


def setup(args):
    rule = old.op.cycles.s.validate(api.RULE, api.PIN)
    api.validate(rule)
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in rule["inputs"].items()):
        raise ValueError("Changed input or baseline")
    env = old.environment(args)
    baseline = json.loads(old.OUTPUTS["confirm"].read_bytes())
    src = old.OUTPUTS["calibrate"]
    payload = store.read(src.with_suffix(".json.gz"), old.ARC_LIMIT)
    if old.fingerprint(payload) != json.loads(src.read_bytes())["payload"]:
        raise ValueError("Different reference launch history")
    reference = {}
    for group in payload["records"]:
        name, j, kind, d, s, direction = group["key"]
        if kind == "prepared" and d in api.SPANS:
            k = name, j, d, s, direction
            if k in reference:
                raise ValueError("Repeated baseline")
            reference[k] = group["rows"]["nominal"]
    if len(reference) != 144 or baseline["choice"] != {"span_A": 79.5, "setting": "nominal"}:
        raise ValueError("Incomplete controls")
    return SimpleNamespace(env=env, control=reference, book=payload["arcs"], baseline=baseline)


def header(study, stage, choice_sha):
    return dict(
        version="axial-search-1",
        protocol=api.PIN,
        stage=stage,
        choice_sha=choice_sha,
        spacing=study.env.identity,
        runner=digest(Path(__file__)),
        analysis=digest(Path(api.__file__)),
    )


def command(study, key, step, direction):
    name, j, span, axial = key
    if (span, axial) not in api.MOUNTS:
        raise ValueError("Unregistered mounting")
    pair, request, moment = old.rig(study.env, (name, j, "prepared", span, step, direction))
    return pair, dict(request, axial_angstrom=axial), moment


def seating(mesh, cfg, methods):
    d, z, clock = cfg["span_angstrom"], cfg["axial_angstrom"], cfg["clock"]
    levels, missing = old.base.seats.angles(mesh, d, z, clock, 1.0)
    eq = [levels[k] for k in solver.seat.LEVELS]
    targets = api.gap.prior.angles(eq, 0.0)
    paths = {}
    for name in methods:
        end = targets[name]
        if end is None or end.hex() in paths:
            continue
        sweep = np.linspace(levels[0], end, solver.seat.SAMPLES)
        paths[end.hex()] = mesh.contacts(mesh.poses(0, clock + sweep, d, z)).tolist()
    return dict(equilibria=eq, missing=missing, paths=paths)


def measure(study, stage, key, reverse):
    steps, methods = api.conditions(stage)
    order = list(product(steps, api.DIRECTIONS))
    if reverse:
        methods = methods[::-1]
    mesh, control, _ = command(study, key, *order[0])
    seat = seating(mesh, control, methods)
    positions = solver.inspect(seat, methods)
    cases = {}
    for s, d in reversed(order) if reverse else order:
        mesh, cfg, _ = command(study, key, s, d)
        if cfg["clock"] != control["clock"]:
            raise ValueError("Different starting teeth")
        cases[s, d] = solver.measure(mesh, cfg, positions, False)
    return dict(key=list(key), seat=seat, rows=[[s, d, cases[s, d]] for s, d in order])


def subset(arc):
    eq = arc["equilibria"]
    angle = api.gap.prior.angles(eq, 0.0)["nominal"]
    return dict(
        equilibria=eq,
        missing=arc["missing"],
        paths={} if angle is None else {angle.hex(): arc["paths"][angle.hex()]},
    )


def check(study, stage, key, entry, history):
    if set(entry) != {"key", "seat", "rows"} or encode(entry["key"]) != encode(key):
        raise ValueError("Incorrect launch group")
    name, j, d, z = key
    steps, methods = api.conditions(stage)
    settings = solver.inspect(entry["seat"], methods)
    known = stage == "calibrate" and z == api.REFERENCE[1]
    if known:
        baseline = study.book[old.ukey((name, j, "prepared", d))]
        if encode(subset(baseline)) != encode(entry["seat"]):
            raise ValueError("Different calibration seat")
    selected = stage == "confirm" and name == api.FIRST and j in api.EVEN
    if selected and encode(subset(entry["seat"])) != encode(history[key]["seat"]):
        raise ValueError("Different selected seat")
    results = []
    for (step, direction), item in zip(product(steps, api.DIRECTIONS), entry["rows"], strict=True):
        s, way, rows = item
        if (s, way) != (step, direction):
            raise ValueError("Wrong launch order")
        if known and encode(study.control[name, j, d, step, direction]) != encode(rows["nominal"]):
            raise ValueError("Earlier spacing trace changed")
        if selected and step == "5fs":
            i = api.DIRECTIONS.index(direction)
            if encode(history[key]["rows"][i][2]["nominal"]) != encode(rows["nominal"]):
                raise ValueError("Selected calibration trace changed")
        _, source, moment = command(study, key, step, direction)
        view = {method: api.boundary_view(row) for method, row in rows.items()}
        grades = solver.audit(view, source, settings, moment)
        results.extend((step, direction, m, grades[m]) for m in methods)
    return results


def inspect_trial(study, stage, choice, payload, history):
    order = api.schedule(stage, choice)
    data = {}
    attempts = steps = compared = 0
    calibrating = stage == "calibrate"
    for key, entry in zip(order, payload, strict=True):
        name, j, d, z = key
        for s, way, method, report in check(study, stage, key, entry, history):
            group = (d, z) if calibrating else (name, "prepared", d, s, method)
            panel = data.setdefault(group, {})
            if (j, way) in panel:
                raise ValueError("Repeated observation")
            panel[j, way] = report
            attempts += 1
            steps += report["steps"]
            compared += int(
                z == api.REFERENCE[1]
                if calibrating
                else name == api.FIRST and j in api.EVEN and s == "5fs" and method == "nominal"
            )
    i = api.STAGES.index(stage)
    if (
        attempts != api.ATTEMPTS[i]
        or not 0 <= steps <= api.MAX_STEPS[i]
        or compared != (144, 16)[i]
    ):
        raise ValueError("Incomplete evaluation or controls")
    grades = (
        api.choose(data)
        if calibrating
        else api.confirm(data, choice, study.baseline, study.env.grades)
    )
    return dict(**grades, launches=attempts, steps=steps, matched_controls=compared, traversals=2)


def collect(root, key, stage, phase, stamp):
    source = old.path(root / phase, key)
    data = store.read(source, BOUNDS[stage])
    if encode(data) != encode(dict(phase=phase, identity=stamp, data=data["data"])):
        raise ValueError("Mismatched measurement header")
    if phase == PHASES[1]:
        first = collect(root, key, stage, PHASES[0], stamp)
        if encode(first) != encode(data["data"]):
            raise ValueError("Unequal repetitions")
    return data["data"]


def traverse(args, study, choice, stamp, history):
    stage, phase = args.stage, args.phase
    reverse = phase == PHASES[1]
    order = api.schedule(stage, choice)
    root = args.root / stage
    folder = root / phase
    if args.root.is_symlink() or root.is_symlink() or folder.is_symlink():
        raise ValueError("Use regular trial folders")
    if reverse:
        old.closed(root / PHASES[0], order)
    elif (root / PHASES[1]).exists():
        raise ValueError("First traversal is closed")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    old.f.budget(root, args.reserve_gb, BOUNDS[stage] * len(order))

    def visit(k):
        dest = old.path(folder, k)
        if not dest.exists():
            if reverse:
                collect(root, k, stage, PHASES[0], stamp)
            old.f.budget(root, args.reserve_gb, BOUNDS[stage] * (args.workers + 1))
            entry = measure(study, stage, k, reverse)
            check(study, stage, k, entry, history)
            store.save(dest, dict(phase=phase, identity=stamp, data=entry), BOUNDS[stage])
        pair = collect(root, k, stage, phase, stamp)
        return sum(row[-1]["steps"] for row in check(study, stage, k, pair, history))

    count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, v in enumerate(pool.map(visit, reversed(order) if reverse else order), 1):
            count += v
            if n % 8 == 0 or n == len(order):
                print(stage, phase, n, "of", len(order), count, "steps", flush=True)
    old.closed(folder, order)


def parts(stage, data=None):
    out = []
    for i, path in enumerate(files(stage)):
        if data is not None:
            chunk = data[i * CHUNK : (i + 1) * CHUNK]
            if path.exists() or not chunk:
                raise ValueError("Need a fresh part and a nonempty payload")
            store.save(path, chunk, LIMIT)
        block = store.read(path, LIMIT)
        if type(block) is not list or len(block) != (CHUNK if stage == "calibrate" else 32):
            raise ValueError("Missing observations")
        out.extend(block)
    return out


def manifest(study, stage, choice_sha, stats, records):
    return dict(
        **header(study, stage, choice_sha),
        **stats,
        files={str(path): digest(path) for path in files(stage)},
        payload=old.fingerprint(records),
    )


def selected(study, sha):
    path = OUTPUT["calibrate"]
    if path.is_symlink() or not sha or digest(path) != sha:
        raise ValueError("Supply the published SHA-256 of the selection")
    records = parts("calibrate")
    info = inspect_trial(study, "calibrate", None, records, {})
    old.op.write_once(path, encode(manifest(study, "calibrate", None, info, records)), True)
    choice = info["winner"]
    keep = {tuple(v["key"]): v for v in records if tuple(v["key"][2:]) == api.mount(choice)}
    if len(keep) != 8:
        raise ValueError("Missing earlier calibration cases")
    return choice, keep


def report(args, study, choice, stamp, history):
    stage = args.stage
    create = args.phase == "record"
    if args.phase == "check":
        records = parts(stage)
    else:
        root = args.root / stage
        order = api.schedule(stage, choice)
        for phase in PHASES:
            old.closed(root / phase, order)
        records = [collect(root, key, stage, PHASES[1], stamp) for key in order]
    stats = inspect_trial(study, stage, choice, records, history)
    if create:
        old.f.budget(OUTPUT[stage].parent, args.output_reserve_gb, LIMIT * len(files(stage)))
    if encode(parts(stage, records if create else None)) != encode(records):
        raise ValueError("Changed archive")
    full = manifest(study, stage, args.choice, stats, records)
    out = OUTPUT[stage]
    old.op.write_once(out, encode(full), not create)
    print(
        digest(out),
        stats["launches"],
        stats["steps"],
        stats["matched_controls"],
        stats.get("winner", stats.get("primary")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=api.STAGES)
    parser.add_argument("phase", choices=("control", *PHASES, "record", "verify", "check"))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--choice")
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=8)
    args = parser.parse_args()
    stage = args.stage
    if args.phase not in ("check", "control") and args.root is None:
        parser.error("Pass a work folder")
    if (stage == "confirm") != bool(args.choice) or stage == "confirm" and args.phase == "control":
        parser.error("Use --choice for confirmation only and control for calibration only")
    for p in [OUTPUT[stage], *files(stage)]:
        if p.is_symlink() or args.phase == "record" and p.exists():
            parser.error("Use fresh regular outputs")
    study = setup(args)
    if args.phase == "control":
        key = api.FIRST, 0, *api.REFERENCE
        entry = measure(study, "calibrate", key, False)
        grades = check(study, "calibrate", key, entry, {})
        print("Repeated original starts", len(grades), old.fingerprint(entry))
        return
    choice, history = selected(study, args.choice) if stage == "confirm" else (None, {})
    stamp = old.fingerprint(header(study, stage, args.choice))
    if args.phase in PHASES:
        traverse(args, study, choice, stamp, history)
    else:
        report(args, study, choice, stamp, history)


if __name__ == "__main__":
    main()
