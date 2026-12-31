"""Check a prepared launch, then compare the selected spacing with and without feedback."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from atompile import prepared_feedback as api
from atompile.fetch import digest
from nanollm.workshop import prepared_feedback as solver

if __package__:
    from . import shaft_spacing as prev
    from . import sparse_feedback as prior
else:
    import shaft_spacing as prev
    import sparse_feedback as prior

encode, store, op, f = prev.encode, prev.store, prev.op, prev.f
fingerprint, PHASES = prev.fingerprint, prev.PHASES
sp = api.spacing
RULE = Path("configs/prepared-feedback.json")
OUT = Path("reports/prepared-feedback.json")
RAW = OUT.with_suffix(".json.gz")
GROUP_LIMIT = 280_000
LIMIT = 39_000_000


def environment(args):
    protocol = op.cycles.s.validate(RULE, api.PIN)
    api.validate(protocol)
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in protocol["sources"].items()):
        raise ValueError("Changed feedback, assembly or reference code")
    env = prev.environment(args)
    inputs, _, expected, identity, signal = prior.prepare(args.phase == "control")
    manifest = dict(
        version=protocol["version"],
        protocol=api.PIN,
        spacing=fingerprint(env.identity),
        controller=fingerprint(identity),
        signal=fingerprint(signal),
        runner=digest(Path(__file__)),
        solver=digest(Path(solver.__file__)),
        scoring=digest(Path(api.__file__)),
    )
    env.pfb = SimpleNamespace(inputs=inputs, expected=expected, signal=signal, manifest=manifest)
    return env


def key_at(key, gap):
    return (*key[:2], "prepared", gap, *key[2:])


def earlier_drive(env, key, control):
    fixture, case = prior.seats.request(env.pfb.inputs, key)
    pair, mount, req = f.rows.setup(fixture, case, f.mode(key[2]))
    mesh, *_ = f.rows.duty.prepare(pair, mount, req)
    source, signal = env.pfb.expected[key], env.pfb.signal
    original = solver.fast if control == "live" else solver.slow
    trace, tape = original.drive(mesh, source, control, signal)
    earlier = solver.fast.record(trace, tape, "frozen", source)
    del trace
    trace, tape = solver.integrate(mesh, source, control, signal)
    row, _ = solver.record(trace, tape, source)
    if encode(earlier) != encode(row["startup"]):
        raise ValueError("Startup differs from the development controller")
    if control == "live":
        api.fb.check(control, source, earlier, signal)
    else:
        api.sparse.check(control, source, earlier, signal)
    return dict(key=key, control=control, record=fingerprint(earlier), trace=row["trace"])


# The Ring 94 nominal controls include a slip in each of the three windows.
HISTORY = (
    (sp.OTHER, 0, "5fs", "cold_forward"),
    (sp.OTHER, 0, "5fs", "cold_reverse"),
    (sp.OTHER, 2, "5fs", "cold_reverse"),
    (sp.OTHER, 1, "5fs", "cold_reverse"),
    (sp.FIRST, 0, "5fs", "cold_forward"),
    (sp.FIRST, 0, "1.25fs", "cold_reverse"),
)
READINGS = tuple(
    ((*api.fb.TRAIN[:2], h, api.fb.TRAIN[3]), profile)
    for h, profile in (
        ("5fs", "live"),
        ("5fs", "clock12"),
        ("5fs", "every12"),
        ("1.25fs", "every12"),
    )
)


def historical(env, key, fresh):
    mesh, source, moment = prev.rig(env, key_at(key, sp.REF))
    option = env.source.angles[key[:2]]["nominal"]
    original = env.references["prepared"][key]["nominal"]
    prior = prev.solver.audit({"nominal": original}, source, {"nominal": option}, moment)["nominal"]
    if fresh:
        row, full = solver.solve(mesh, source, option, api.BASELINE, env.pfb.signal)
        if encode(full) != encode(original):
            raise ValueError("Changed the original full-motor trajectory")
        trial = api.measure(row, source, option, api.BASELINE, moment, env.pfb.signal)
        for name, value in trial.items():
            if type(value) is float:
                api.close(value, prior[name])
            elif value != prior[name]:
                raise ValueError("Changed full-motor decision")
    return dict(
        key=key,
        record=fingerprint(original),
        grade=prior,
        status=[x["result"]["status"] for x in original["intervals"]],
    )


def verify_control(env, controls):
    if set(controls) != {"baseline", "startup"}:
        raise ValueError("Invalid controls")
    records = [historical(env, k, False) for k in HISTORY]
    if encode(controls["baseline"]) != encode(records):
        raise ValueError("Use the constant-drive histories")
    for i, trial in enumerate(records[:4]):
        want = ["completed"] * 3 if not i else ["completed"] * (i - 1) + ["slipped"]
        if want != trial["status"]:
            raise ValueError("Missing historical stop")
    for row, (key, style) in zip(controls["startup"], READINGS, strict=True):
        if (
            set(row) != {"key", "control", "trace", "record"}
            or encode(key) != encode(row["key"])
            or row["control"] != style
            or any(len(row[k]) != 64 for k in ("trace", "record"))
        ):
            raise ValueError("Incomplete startup controls")


def reference_file(args, env):
    if args.root.is_symlink():
        raise ValueError("Use a regular directory")
    dest = args.root / "control.json.gz"
    if args.phase == "control":
        args.root.mkdir(exist_ok=True, parents=True, mode=0o700)
        f.budget(args.root, args.reserve_gb, GROUP_LIMIT)
        baseline = []
        for k in HISTORY:
            row = historical(env, k, True)
            print("replayed", k, row["status"], flush=True)
            baseline.append(row)
        startup = []
        for k, style in READINGS:
            trial = earlier_drive(env, k, style)
            print("matched", k, style, trial["record"], flush=True)
            startup.append(trial)
        controls = dict(baseline=baseline, startup=startup)
        verify_control(env, controls)
        fresh = dict(**env.pfb.manifest, controls=controls)
        if not dest.exists():
            store.save(dest, fresh, GROUP_LIMIT)
        if encode(store.read(dest, GROUP_LIMIT)) != encode(fresh):
            raise ValueError("Different results on the controls")
        print("verified", len(HISTORY), len(READINGS), fingerprint(controls), flush=True)
    saved = store.read(dest, GROUP_LIMIT)
    if encode(saved) != encode(dict(**env.pfb.manifest, controls=saved["controls"])):
        raise ValueError("Different control run")
    verify_control(env, saved["controls"])
    return saved["controls"]


def prepare(env, choice, reverse=False, book=None):
    """Only the selected assembly is recomputed. The original nominal is already locked."""
    scans, choices = prev.calibrate(env, "confirm", choice, reverse=reverse, book=book)
    labels = api.setup(choice)
    groups = {}
    for key in api.GROUPS:
        assembly = {}
        for tag, (gap, method) in labels.items():
            mesh, source, moment = prev.rig(env, key_at(key, gap))
            subset = (
                env.source.angles[key[:2]] if tag == "original" else choices[key_at(key, gap)[:4]]
            )
            assembly[tag] = (mesh, source, moment, subset[method])
        groups[key] = assembly
    return scans, groups


def measure(group, signal, reverse):
    outcomes = {}
    for arm in reversed(api.PROFILES) if reverse else api.PROFILES:
        mesh, source, _, setting = group[arm[0]]
        outcomes[api.label(arm)] = solver.solve(mesh, source, setting, arm[1], signal)[0]
    return {api.label(k): outcomes[api.label(k)] for k in api.PROFILES}


def audit(rows, group, signal):
    if set(rows) != {api.label(k) for k in api.PROFILES}:
        raise ValueError("Missing motor or alignment")
    scores = {}
    identical = {}
    for arm in api.PROFILES:
        tag, style = arm
        _, source, moment, setting = group[tag]
        row = rows[api.label(arm)]
        k = style, source["span_angstrom"], setting[0]
        if k in identical and encode(identical[k]) != encode(row):
            raise ValueError("Coincident releases did not match")
        identical[k] = row
        scores[arm] = api.measure(row, source, setting, style, moment, signal)
    return scores


def read(root, phase, key, run_id):
    data = store.read(prev.path(root / phase, key), GROUP_LIMIT)
    if encode(data) != encode(dict(key=key, phase=phase, run=run_id, rows=data["rows"])):
        raise ValueError("Different setup or run")
    return data["rows"]


def both(root, key, run_id):
    left, right = [read(root, p, key, run_id) for p in PHASES]
    if encode(left) != encode(right):
        raise ValueError("Changed with traversal")
    return left


def seal(env, choice_pin, arcs, controls):
    return fingerprint(
        dict(
            **env.pfb.manifest,
            selection=choice_pin,
            arcs=fingerprint(arcs),
            controls=fingerprint(controls),
        )
    )


def run(args, env, choice):
    root, phase = args.root, args.phase
    repeated = phase == PHASES[1]
    folder = root / phase
    if root.is_symlink() or folder.is_symlink() or not repeated and (root / PHASES[1]).exists():
        raise ValueError("Use a regular directory and run in order")
    controls = reference_file(args, env)
    order = api.GROUPS
    if repeated:
        prev.closed(root / PHASES[0], order)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(root, args.reserve_gb, GROUP_LIMIT * len(order) + LIMIT)
    arcs, groups = prepare(env, choice, repeated)
    run_id = seal(env, args.choice, arcs, controls)
    dest = root / (phase + ".json.gz")
    if not dest.exists():
        store.save(dest, arcs, LIMIT)
    if encode(arcs) != encode(store.read(dest, LIMIT)) or (
        repeated and encode(arcs) != encode(store.read(root / (PHASES[0] + ".json.gz"), LIMIT))
    ):
        raise ValueError("Changed preparation on repeat")

    def visit(key):
        file = prev.path(folder, key)
        if not file.exists():
            if repeated:
                read(root, PHASES[0], key, run_id)
            f.budget(root, args.reserve_gb, 6_000_000)
            rows = measure(groups[key], env.pfb.signal, repeated)
            audit(rows, groups[key], env.pfb.signal)
            store.save(file, dict(key=key, phase=phase, run=run_id, rows=rows), GROUP_LIMIT)
        rows = both(root, key, run_id) if repeated else read(root, phase, key, run_id)
        scores = audit(rows, groups[key], env.pfb.signal)
        return sum(r["steps"] for r in scores.values())

    count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, n in enumerate(pool.map(visit, reversed(order) if repeated else order), 1):
            count += n
            if i % 4 == 0:
                print(phase, i, "of", len(order), "groups", count, "steps", flush=True)
    prev.closed(folder, order)


def collect(args, env):
    root = args.root
    order = api.GROUPS
    paths = set(PHASES) | {p + ".json.gz" for p in PHASES} | {"control.json.gz"}
    if root.is_symlink() or {p.name for p in root.iterdir()} != paths:
        raise ValueError("Unexpected run files")
    for phase in PHASES:
        prev.closed(root / phase, order)
    arcs, other = [store.read(root / (p + ".json.gz"), LIMIT) for p in PHASES]
    if encode(arcs) != encode(other):
        raise ValueError("Changed setup on repeat")
    controls = reference_file(args, env)
    run_id = seal(env, args.choice, arcs, controls)
    return dict(
        controls=controls,
        arcs=arcs,
        records=[dict(key=k, rows=both(root, k, run_id)) for k in order],
    )


def reference(args, env, choice, calibration, arcs):
    report = prev.OUTPUTS["confirm"]
    raw = report.with_suffix(".json.gz")
    if (
        not args.reference
        or report.is_symlink()
        or raw.is_symlink()
        or digest(report) != args.reference
    ):
        raise ValueError("Need the published constant-drive result")
    payload = store.read(raw, prev.ARC_LIMIT)
    grades = prev.evaluate(env, "confirm", choice, payload, calibration)
    document = dict(
        **prev.header(env, "confirm", args.choice),
        **grades,
        archive=digest(raw),
        payload=fingerprint(payload),
    )
    op.write_once(report, encode(document), True)
    if encode(arcs) != encode(payload["arcs"]):
        raise ValueError("Use the same release paths as the constant drive")
    return {tuple(r["key"]): r["rows"] for r in payload["records"]}


def evaluate(args, env, choice, calibration, payload):
    if set(payload) != {"arcs", "controls", "records"}:
        raise ValueError("Unexpected archive")
    verify_control(env, payload["controls"])
    arcs, groups = prepare(env, choice, book=payload["arcs"])
    constant = reference(args, env, choice, calibration, arcs)

    def empty(labels):
        return {n: {label: {h: {} for h in api.base.PANELS} for label in labels} for n in api.NAMES}

    trials, baseline = empty(api.PROFILES), empty(api.PANEL)
    attempts = steps = 0
    for k, row in zip(api.GROUPS, payload["records"], strict=True):
        if set(row) != {"key", "rows"} or encode(k) != encode(row["key"]):
            raise ValueError("Incomplete or reordered observation")
        name, j, h, d = k
        group = groups[k]
        for tag, (gap, method) in api.setup(choice).items():
            _, source, moment, setting = group[tag]
            records = (
                env.references["prepared"][k] if tag == "original" else constant[key_at(k, gap)]
            )
            score = prev.solver.audit({method: records[method]}, source, {method: setting}, moment)[
                method
            ]
            baseline[name][tag][h][j, d] = score
        for arm, score in audit(row["rows"], group, env.pfb.signal).items():
            trials[name][arm][h][j, d] = score
            steps += score["steps"]
            attempts += 1
    if attempts != len(api.PROFILES) * len(api.GROUPS) or not 0 <= steps <= api.LIMIT:
        raise ValueError("Different panel or duration")
    results = api.summarize(trials, baseline)
    return dict(**results, attempts=attempts, steps=steps, traversals=2, choice=choice)


def report(args, env, choice, calibration):
    payload = store.read(RAW, LIMIT) if args.phase == "check" else collect(args, env)
    grades = evaluate(args, env, choice, calibration, payload)
    create = args.phase == "record"
    if create:
        f.budget(OUT.parent, args.output_reserve_gb, LIMIT)
        store.save(RAW, payload, LIMIT)
    if encode(store.read(RAW, LIMIT)) != encode(payload):
        raise ValueError("Different assembly or trajectory records")
    result = dict(
        **env.pfb.manifest,
        **grades,
        selection=args.choice,
        reference=args.reference,
        archive=digest(RAW),
        payload=fingerprint(payload),
    )
    op.write_once(OUT, encode(result), not create)
    stats = grades["primary"]
    print(
        digest(OUT), grades["attempts"], grades["steps"], stats["passes"], "vs", stats["reference"]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("control", *PHASES, "record", "verify", "check"))
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--choice")
    p.add_argument("--reference")
    p.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=8)
    args = p.parse_args()
    if args.phase != "check" and args.root is None:
        p.error("Provide a run directory")
    if bool(args.choice) != (args.phase != "control") or bool(args.reference) != (
        args.phase in ("record", "verify", "check")
    ):
        p.error(
            "Provide a calibration after control and a constant-drive reference for scoring only"
        )
    if any(x.is_symlink() or args.phase == "record" and x.exists() for x in (OUT, RAW)):
        p.error("Use fresh regular outputs")
    env = environment(args)
    if args.phase == "control":
        reference_file(args, env)
        return
    choice, calibration = prev.locked(env, args.choice)
    if args.phase in PHASES:
        run(args, env, choice)
    else:
        report(args, env, choice, calibration)


if __name__ == "__main__":
    main()
