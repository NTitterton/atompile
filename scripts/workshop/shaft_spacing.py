"""Check the nominal history, choose one spacing, and test the reserved starts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from atompile import shaft_spacing as api
from atompile.fetch import digest
from nanollm.workshop import shaft_spacing as solver

if __package__:
    from . import prepared_launch as previous
else:
    import prepared_launch as previous

base = solver.baseline
encode, store, op, f = previous.encode, previous.store, previous.op, previous.f
fingerprint, PHASES = previous.hash_of, previous.PHASES
RULE = Path("configs/shaft-spacing.json")
OUTPUTS = {
    stage: Path("reports/" + label + ".json")
    for stage, label in zip(api.PHASES, ("shaft-spacing-choice", "shaft-spacing"), strict=True)
}
LIMIT = 100_000
ARC_LIMIT = 64_000_000


def indexed(groups):
    result = {}
    for key, row in zip(previous.jobs(PHASES[0]), groups, strict=True):
        if row["key"] != list(key) or key in result:
            raise ValueError("Different original launch positions")
        result[key] = row["rows"]
    return result


def environment(args):
    cfg = op.cycles.s.validate(RULE, api.PIN)
    api.validate(cfg)
    pins = cfg["inputs"]
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in pins.items()):
        raise ValueError("Changed inputs")
    simulate = args.phase in ("control", *PHASES)
    opts = SimpleNamespace(folder=args.folder, phase="measure" if simulate else "check")
    previous_env = previous.prepare(opts)
    previous.seats(previous_env, opts)
    source = op.cycles.s.validate(previous.REPORT, pins[str(previous.REPORT)])
    raw = store.read(previous.RESULTS, store.LIMIT)
    prior = store.read(previous.earlier.RAW, store.LIMIT)
    if (
        source["positions"] != previous_env.plan
        or source["payload"] != fingerprint(raw)
        or source["archive"] != pins[str(previous.RESULTS)]
        or any(source[k] != v for k, v in previous_env.identity.items())
    ):
        raise ValueError("Different reference poses or measurements")
    original = previous.earlier.seats.prepare(simulate)
    if any(
        base.moments(original.meshes[n]) != source["shapes"][n]["drawing"] for n in api.prior.NAMES
    ):
        raise ValueError("Changed original gear")
    identity = dict(
        version=cfg["version"],
        protocol=api.PIN,
        original=source["earlier"],
        settled=pins[str(previous.REPORT)],
        controls=source["controls"]["max_field_error"],
        shapes=source["shapes"],
        runner=digest(Path(__file__)),
        solver=digest(Path(solver.__file__)),
        scoring=digest(Path(api.__file__)),
    )
    return SimpleNamespace(
        source=previous_env,
        raw=original,
        identity=identity,
        references={"drawing": indexed(prior["groups"]), "prepared": indexed(raw)},
        grades=source["grades"],
    )


def rig(env, key):
    name, j, variant, span, step, direction = key
    k = (name, j, step, direction)
    raw, final = env.raw.meshes[name], env.source.inputs.meshes[name]
    pair, mass = solver.assemble(raw, final, variant)
    fixture, case = previous.earlier.seats.request(env.source.inputs, k)
    mesh, _, _, clock = base.setup(replace(fixture, machine=pair), case, step)
    # The historical integrator evaluated inertia after rotating the driver
    # to its start. Even the last bit of that reduction affects a trace hash.
    if mass is pair:
        mounted_mass = mesh
    else:
        mounted_mass, _, _, other_clock = base.setup(replace(fixture, machine=mass), case, step)
        if other_clock != clock:
            raise ValueError("Inconsistent indexing of the moment control")
    prior = env.source.old[k]["unloaded"]["result"]
    source = solver.request(mounted_mass, prior, clock, span)
    return mesh, source, mounted_mass.follower.inertia


def ukey(key):
    n, j, variant, gap = key[:4]
    return f"{n}/{j}/{variant}/{gap:.2f}"


def calibrate(env, stage, choice, reverse=False, book=None):
    setups = api.settings(stage, choice)
    new = book is None
    if new:
        book = {}
    elif set(book) != {ukey(k) for k in setups}:
        raise ValueError("Different setup set")
    specs = {}
    for k in reversed(setups) if reverse else setups:
        part, span = k[2:]
        name = ukey(k)
        labels = api.labels(stage, part, choice)
        if new:
            pair, command, _ = rig(env, (*k, api.base.PANELS[0], api.base.COLD[0]))
            book[name] = solver.scan(
                pair, command["clock"], span, labels[::-1] if reverse else labels
            )
        specs[k] = solver.inspect(book[name], labels)
        if part in ("drawing", "prepared") and span == api.REF:
            env_choices = env.source.choices if part == "drawing" else env.source.angles
            for method, setting in specs[k].items():
                if encode(setting) != encode(env_choices[k[:2]][method]):
                    raise ValueError("Changed reference seat or preparation cost")
    return book, specs


def reference(env, key, rows):
    n, j, part, span, step, direction = key
    if span == api.REF and part in env.references:
        known = env.references[part][n, j, step, direction]
        for m, row in rows.items():
            if encode(known[m]) != encode(row):
                raise ValueError(f"Changed original trajectory for {key} at {m}")


def control(env, workers):
    starts = [
        (api.FIRST, j, part, api.REF, "5fs", direction)
        for part, j, direction in product(("drawing", "prepared"), api.EVEN, api.base.COLD)
    ]

    def run(key):
        mesh, source, moment = rig(env, key)
        scan = solver.scan(mesh, source["clock"], api.REF, ("nominal",))
        options = solver.inspect(scan, ("nominal",))
        rows = solver.measure(mesh, source, options, False)
        reference(env, key, rows)
        grade = solver.audit(rows, source, options, moment)["nominal"]
        return dict(key=key, scan=fingerprint(scan), record=fingerprint(rows), success=grade["ok"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        details = list(pool.map(run, starts))
    counts = [sum(v["success"] for v in details if v["key"][2] == part) for part in env.references]
    if counts != [16, 0]:
        raise ValueError("Unexpected control grades")
    print("reference", len(details), counts, fingerprint(details), flush=True)
    return details


def path(folder, key):
    if folder.is_symlink():
        raise ValueError("Unexpected link in launch path")
    return folder / (".".join(map(str, key)) + ".json.gz")


def read(root, phase, key, run_id):
    raw = store.read(path(root / phase, key), LIMIT)
    if encode(raw) != encode(dict(phase=phase, run=run_id, key=key, rows=raw["rows"])):
        raise ValueError("Changed run or launch key")
    return raw["rows"]


def both(root, key, run_id):
    a, b = [read(root, p, key, run_id) for p in PHASES]
    if encode(a) != encode(b):
        raise ValueError("Different outcomes on repeat")
    return a


def closed(folder, order):
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != {
        path(folder, k).name for k in order
    }:
        raise ValueError("Expected the full launch set")


def header(env, stage, choice_pin):
    return dict(**env.identity, stage=stage, selection=choice_pin)


def run(args, env, choice):
    stage, phase = args.stage, args.phase
    order = api.tasks(stage, choice)
    root = args.root / stage
    repeated = phase == PHASES[1]
    if not repeated and (root / PHASES[1]).exists():
        raise ValueError("Cannot add cases after the repeat")
    if root.is_symlink() or (root / phase).is_symlink():
        raise ValueError("Use regular run directories")
    if repeated:
        closed(root / PHASES[0], order)
    folder = root / phase
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(root, args.reserve_gb, LIMIT * len(order) + ARC_LIMIT)
    book, setup = calibrate(env, stage, choice, reverse=repeated)
    sign = header(env, stage, args.choice)
    run_id = fingerprint(dict(**sign, arcs=fingerprint(book)))
    arcs = root / (phase + ".json.gz")
    if not arcs.exists():
        store.save(arcs, book, ARC_LIMIT)
    if encode(book) != encode(store.read(arcs, ARC_LIMIT)) or (
        repeated and encode(book) != encode(store.read(root / (PHASES[0] + ".json.gz"), ARC_LIMIT))
    ):
        raise ValueError("Changed assembly or preparation")

    def visit(key):
        settings = setup[key[:4]]
        mesh, source, moment = rig(env, key)
        dest = path(folder, key)
        if not dest.exists():
            if repeated:
                read(root, PHASES[0], key, run_id)
            f.budget(root, args.reserve_gb, 6_000_000)
            rows = solver.measure(mesh, source, settings, repeated)
            reference(env, key, rows)
            solver.audit(rows, source, settings, moment)
            store.save(dest, dict(phase=phase, run=run_id, key=key, rows=rows), LIMIT)
        saved = both(root, key, run_id) if repeated else read(root, phase, key, run_id)
        reference(env, key, saved)
        scores = solver.audit(saved, source, settings, moment)
        return sum(r["steps"] for r in scores.values())

    count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, steps in enumerate(pool.map(visit, reversed(order) if repeated else order), 1):
            count += steps
            if i % 8 == 0:
                print(stage, phase, i, "of", len(order), "groups", count, "steps", flush=True)
    closed(folder, order)


def verify_control(env, items):
    starts = product(("drawing", "prepared"), api.EVEN, api.base.COLD)
    for row, (part, j, d) in zip(items, starts, strict=True):
        key = (api.FIRST, j, part, api.REF, "5fs", d)
        records = env.references[part][api.FIRST, j, "5fs", d]
        if (
            list(row["key"]) != list(key)
            or row["record"] != fingerprint({"nominal": records["nominal"]})
            or row["success"] is not (part == "drawing")
        ):
            raise ValueError("Reproduce the historical nominal launches first")


def reference_file(args, env):
    if args.root.is_symlink():
        raise ValueError("Use a regular directory")
    path = args.root / "control.json.gz"
    if args.phase == "control":
        args.root.mkdir(exist_ok=True, parents=True, mode=0o700)
        f.budget(args.root, args.reserve_gb, LIMIT)
        observations = control(env, args.workers)
        verify_control(env, observations)
        fresh = dict(**env.identity, history=observations)
        if not path.exists():
            store.save(path, fresh, LIMIT)
        if encode(store.read(path, LIMIT)) != encode(fresh):
            raise ValueError("Prior reference check differs")
    prev = store.read(path, LIMIT)
    if encode(prev) != encode(dict(**env.identity, history=prev["history"])):
        raise ValueError("Changed control conditions")
    verify_control(env, prev["history"])
    return prev["history"]


def collect(args, env, choice):
    stage = args.stage
    root = args.root / stage
    keys = api.tasks(stage, choice)
    expected = set(PHASES) | {p + ".json.gz" for p in PHASES}
    if root.is_symlink() or {p.name for p in root.iterdir()} != expected:
        raise ValueError("Expected two paths and two assembly records")
    for p in PHASES:
        closed(root / p, keys)
    a, b = [store.read(root / (p + ".json.gz"), ARC_LIMIT) for p in PHASES]
    if encode(a) != encode(b):
        raise ValueError("Failed to reproduce all assemblies")
    run_id = fingerprint(dict(**header(env, stage, args.choice), arcs=fingerprint(a)))
    return dict(
        arcs=a,
        history=reference_file(args, env),
        records=[dict(key=k, rows=both(root, k, run_id)) for k in keys],
    )


def evaluate(env, stage, choice, payload, prior=None):
    if set(payload) != {"history", "arcs", "records"}:
        raise ValueError("Unexpected report fields")
    verify_control(env, payload["history"])
    _, setup = calibrate(env, stage, choice, book=payload["arcs"])
    expected = api.tasks(stage, choice)
    data = {}
    checks = attempts = steps = 0
    observed = {tuple(g["key"]): g["rows"] for g in prior["records"]} if prior else {}
    scans = {row["key"][1]: row["scan"] for row in payload["history"] if row["key"][2] == "drawing"}
    for key, value in zip(expected, payload["records"], strict=True):
        n, j, variant, gap, step, d = key
        if set(value) != {"key", "rows"} or encode(value["key"]) != encode(key):
            raise ValueError("Changed order or case")
        if variant == "drawing" and scans[j] != fingerprint(payload["arcs"][ukey(key)]):
            raise ValueError("Different historical setup")
        rows = value["rows"]
        reference(env, key, rows)
        if key in observed:
            m = choice["setting"]
            if encode(rows[m]) != encode(observed[key][m]):
                raise ValueError("Changed selected trajectory")
            checks += 1
        _, source, moment = rig(env, key)
        for method, grade in solver.audit(rows, source, setup[key[:4]], moment).items():
            group = (n, variant, gap, step, method)
            if (j, d) in data.setdefault(group, {}):
                raise ValueError("Duplicate experiment")
            data[group][j, d] = grade
            attempts += 1
            steps += grade["steps"]
    stage_id = api.PHASES.index(stage)
    if (
        checks != 16 * stage_id
        or attempts != api.ATTEMPTS[stage_id]
        or not 0 <= steps <= api.MAX_STEPS[stage_id]
    ):
        raise ValueError("Different attempt or step count")
    stats = api.decision(data) if stage == "calibrate" else api.comparison(data, choice, env.grades)
    return dict(**stats, attempts=attempts, steps=steps, rechecked=checks, traversals=2)


def locked(env, pin):
    path = OUTPUTS["calibrate"]
    archive = path.with_suffix(".json.gz")
    if not pin or path.is_symlink() or digest(path) != pin or archive.is_symlink():
        raise ValueError("Provide the published SHA-256 of the chosen setting")
    payload = store.read(archive, ARC_LIMIT)
    meta = header(env, "calibrate", None)
    grades = evaluate(env, "calibrate", None, payload)
    report = dict(**meta, **grades, archive=digest(archive), payload=fingerprint(payload))
    op.write_once(path, encode(report), True)
    return grades["winner"], payload


def report(args, env, choice, prior):
    path = OUTPUTS[args.stage]
    archive = path.with_suffix(".json.gz")
    create = args.phase == "record"
    payload = (
        store.read(archive, ARC_LIMIT) if args.phase == "check" else collect(args, env, choice)
    )
    grades = evaluate(env, args.stage, choice, payload, prior)
    if create:
        f.budget(path.parent, args.output_reserve_gb, ARC_LIMIT)
        store.save(archive, payload, ARC_LIMIT)
    if encode(store.read(archive, ARC_LIMIT)) != encode(payload):
        raise ValueError("Different assembly or trajectory records")
    meta = header(env, args.stage, args.choice)
    result = dict(**meta, **grades, archive=digest(archive), payload=fingerprint(payload))
    op.write_once(path, encode(result), not create)
    print(
        args.stage,
        digest(path),
        grades["attempts"],
        grades["steps"],
        grades.get("winner", grades.get("primary")),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=api.PHASES)
    p.add_argument("phase", choices=("control", *PHASES, "record", "verify", "check"))
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--choice")
    p.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=8)
    args = p.parse_args()
    if args.phase != "check" and args.root is None:
        p.error("Provide a run directory")
    if (
        (args.stage == "confirm") != bool(args.choice)
        or args.phase == "control"
        and args.stage != "calibrate"
    ):
        p.error("Use --choice for confirmation only. Start with calibrate control.")
    out = OUTPUTS[args.stage]
    if any(
        f.is_symlink() or args.phase == "record" and f.exists()
        for f in (out, out.with_suffix(".json.gz"))
    ):
        p.error("Use fresh regular outputs")
    env = environment(args)
    if args.phase in ("control", *PHASES):
        reference_file(args, env)
        if args.phase == "control":
            return
    choice, prior = locked(env, args.choice) if args.choice else (None, None)
    if args.phase in PHASES:
        run(args, env, choice)
    else:
        report(args, env, choice, prior)


if __name__ == "__main__":
    main()
