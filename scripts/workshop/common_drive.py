"""Choose one mount per S8–H16 pair and compare sustained work at both steps."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from atompile import common_drive as api
from atompile.fetch import digest
from nanollm.workshop import common_drive as solver

if __package__:
    from . import sparse_feedback as earlier
else:
    import sparse_feedback as earlier

f, op, store, encode = earlier.f, earlier.op, earlier.store, earlier.encode
fingerprint, PHASES = earlier.hash_of, earlier.PHASES
CONFIG = Path("configs/common-drive.json")
OUTPUTS = {
    "calibrate": Path("reports/common-drive-mounts.json"),
    "confirm": Path("reports/common-drive.json"),
}
LIMIT = 95_000
ARCHIVE = 86_000_000
CONTROLS = (
    (api.TARGET, 2, "5fs", "cold_forward", "every2", 3),
    (api.REGULAR, 7, "5fs", "cold_reverse", "step", 3),
    (api.REGULAR, 3, "1.25fs", "cold_reverse", "every2", 1),
    (api.TARGET, 8, "1.25fs", "cold_forward", "step", 1),
)


def historical(items, method):
    if len(items) != len(earlier.jobs(PHASES[0])):
        raise ValueError("Incomplete reference archive")
    result = {}
    for key, item in zip(earlier.jobs(PHASES[0]), items, strict=True):
        if item["key"] != list(key) or key in result:
            raise ValueError("Reordered reference starts")
        result[key] = item["rows"][method]
    return result


def prepare(simulate):
    cfg = op.cycles.s.validate(CONFIG, api.PIN)
    api.validate(cfg)
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["sources"].items()):
        raise ValueError("Changed source of drawing or drive")
    inputs, _, prior, identity, _ = earlier.prepare(simulate)
    fleet = f.fleet()
    pairs = {
        api.BASE: fleet["intact"].machine,
        "shims": fleet["reference"].machine,
        api.REGULAR: inputs.meshes[api.REGULAR],
        api.TARGET: inputs.meshes[api.TARGET],
    }
    drawing = {}
    for name, pair in pairs.items():
        row = f.describe(f.Rig(name, pair))
        if (
            dict(signature=row["driver"], atoms=row["driver_atoms"]) != cfg["driver"]
            or dict(
                signature=row["follower"], atoms=row["follower_atoms"], pair_mDa=row["mass_mDa"]
            )
            != cfg["followers"][name]
        ):
            raise ValueError("Changed drawing, caps or mass")
        drawing[name] = {k: v for k, v in row.items() if k != "envelope_A"}
    # Only the two edited bodies have earlier runs under the short feedback schedule.
    original = historical(store.read(earlier.RAW, store.LIMIT), "every2")
    steps = historical(store.read(earlier.fast.RAW, store.LIMIT), "step")
    stamp = dict(
        version=cfg["version"],
        protocol=api.PIN,
        prior=fingerprint(identity),
        drawings=drawing,
        runner=digest(Path(__file__)),
        solver=digest(Path(solver.__file__)),
        scoring=digest(Path(api.__file__)),
    )
    return SimpleNamespace(
        inputs=inputs,
        prior=prior,
        pairs=pairs,
        identity=stamp,
        previous={"every2": original, "step": steps},
    )


def fixture(env, name, j, s, d, span, shift):
    # All arms inherit only fixed brake and drive settings. Use the same
    # service rig index on all bodies, including starts 8 to 15.
    key = (api.TARGET, j, s, d)
    rig, case = earlier.seats.request(env.inputs, key)
    pair = env.pairs[name]
    return solver.mount(
        pair, env.prior[key], replace(rig, name=name, machine=pair), case, s, span, shift
    )


def corroborate(env, name, j, s, d, method, span, shift, seat, row):
    if (span, shift) != api.REFERENCE or name not in (api.REGULAR, api.TARGET):
        return
    key = (name, j, s, d)
    if (
        seat[0] != env.prior[key]["initial_phase_teeth"]
        or row is None
        or encode(row.get("startup")) != encode(env.previous[method][key])
    ):
        raise ValueError("Different first interval on a known mounting")


def prerequisite(env):
    return [dict(case=list(k), trace=env.previous[k[4]][k[:4]]["trace"]) for k in CONTROLS]


def controls(args, env):
    root = args.root
    if root.is_symlink():
        raise ValueError("Need a regular directory")
    path = root / "control.json.gz"
    expected = dict(**env.identity, checked=prerequisite(env))
    if args.phase == "control":
        root.mkdir(exist_ok=True, parents=True, mode=0o700)
        f.budget(root, args.reserve_gb, LIMIT)

        def visit(k):
            name, j, s, d, method, length = k
            mesh, src = fixture(env, name, j, s, d, *api.REFERENCE)
            seat = solver.inspect(solver.equilibrium(mesh, src))
            row = solver.solve(mesh, src, seat, method, length)
            api.check(row, src, seat, mesh.follower.inertia, method, length)
            corroborate(env, name, j, s, d, method, *api.REFERENCE, seat, row)
            return dict(case=list(k), trace=row["startup"]["trace"])

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            cases = list(pool.map(visit, CONTROLS))
        if cases != expected["checked"]:
            raise ValueError("Different control histories")
        if not path.exists():
            store.save(path, expected, LIMIT)
        print("Reproduced", len(cases), "starts", fingerprint(cases))
    if encode(store.read(path, LIMIT)) != encode(expected):
        raise ValueError("Missing or mismatched control record")


def sample(env, key, selection, reverse=False):
    name, arm, j, s = key
    span, shift, method, length = api.location(name, arm, selection)
    raw = None
    rows = {}
    for d in api.DIRECTIONS[::-1] if reverse else api.DIRECTIONS:
        mesh, src = fixture(env, name, j, s, d, span, shift)
        if raw is None:
            raw = solver.equilibrium(mesh, src)
        seat = solver.inspect(raw)
        rows[d] = solver.solve(mesh, src, seat, method, length)
    return dict(key=list(key), release=raw, rows=rows)


def audit(env, item, key, selection):
    name, arm, j, s = key
    if (
        set(item) != {"key", "release", "rows"}
        or encode(item["key"]) != encode(key)
        or set(item["rows"]) != set(api.DIRECTIONS)
    ):
        raise ValueError("Missing or relabeled pair")
    seat = solver.inspect(item["release"])
    span, shift, method, length = api.location(name, arm, selection)
    result = {}
    for d in api.DIRECTIONS:
        row = item["rows"][d]
        mesh, source = fixture(env, name, j, s, d, span, shift)
        corroborate(env, name, j, s, d, method, span, shift, seat, row)
        result[(*key, d)] = api.check(row, source, seat, mesh.follower.inertia, method, length)
    return result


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


def header(env, stage, pin):
    return dict(**env.identity, stage=stage, selection_sha256=pin, controls=prerequisite(env))


def run(args, env, selection):
    order = api.layout(args.stage, selection)
    root = args.root / args.stage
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
    stamp = fingerprint(header(env, args.stage, args.choice))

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
            if i % 16 == 0:
                print(args.stage, args.phase, i, "of", len(order), count, "steps", flush=True)
    closed(folder, order)


def collect(args, env, selection):
    root = args.root / args.stage
    if root.is_symlink():
        raise ValueError("Unexpected link in trajectory folder")
    keys = api.layout(args.stage, selection)
    for phase in PHASES:
        closed(root / phase, keys)
    stamp = fingerprint(header(env, args.stage, args.choice))
    return [both(root, k, stamp) for k in keys]


def evaluate(env, stage, selection, payload, prior):
    data = {}
    seats = {}
    seen = {}
    for key, item in zip(api.layout(stage, selection), payload, strict=True):
        data.update(audit(env, item, key, selection))
        name, arm, j, s = key
        span, shift, method, _ = api.location(name, arm, selection)
        seat_key = name, span, shift, j
        if seats.setdefault(seat_key, item["release"]) != item["release"]:
            raise ValueError("Different seat across time steps or controls")
        seen[key] = item
    if stage == "calibrate":
        if prior is not None:
            raise ValueError("Unexpected calibration keys")
        return api.select(data)
    # Recheck every selected even position. The short trajectory must be
    # identical to the beginning of the longer trial, even if it failed.
    matched = 0
    for old in prior:
        name, index, j, s = old["key"]
        if index != selection[name]:
            continue
        this = seen[name, "chosen", j, s]
        if old["release"] != this["release"] or any(
            not solver.equality(this["rows"][d], old["rows"][d]) for d in api.DIRECTIONS
        ):
            raise ValueError("Longer drive changed its calibration prefix")
        matched += len(api.DIRECTIONS)
    if matched != 64:
        raise ValueError("Missing paired calibration starts")
    masses = {n: v["mass_mDa"] for n, v in env.identity["drawings"].items()}
    sizes = {
        n: {
            a: solver.dimensions(env.pairs[n], *api.location(n, a, selection)[:2])
            for a in api.PROFILES
        }
        for n in api.NAMES
    }
    return dict(selection=selection, matched=matched, envelope_A=sizes, **api.compare(data, masses))


def locked(env, pin):
    path = OUTPUTS["calibrate"]
    archive = path.with_suffix(".json.gz")
    if not pin or path.is_symlink() or digest(path) != pin or archive.is_symlink():
        raise ValueError("Provide the published SHA-256 of all four mounting choices")
    payload = store.read(archive, ARCHIVE)
    grades = evaluate(env, "calibrate", None, payload, None)
    doc = dict(
        **header(env, "calibrate", None),
        **grades,
        archive=digest(archive),
        payload=fingerprint(payload),
    )
    op.write_once(path, encode(doc), True)
    return grades["selection"], payload


def report(args, env, selection, prior):
    path = OUTPUTS[args.stage]
    archive = path.with_suffix(".json.gz")
    create = args.phase == "record"
    payload = (
        store.read(archive, ARCHIVE) if args.phase == "check" else collect(args, env, selection)
    )
    grades = evaluate(env, args.stage, selection, payload, prior)
    doc = header(env, args.stage, args.choice)
    if create:
        f.budget(path.parent, args.output_reserve_gb, ARCHIVE)
        store.save(archive, payload, ARCHIVE)
    if encode(store.read(archive, ARCHIVE)) != encode(payload):
        raise ValueError("Changed release or dynamics")
    result = dict(**doc, **grades, archive=digest(archive), payload=fingerprint(payload))
    op.write_once(path, encode(result), not create)
    print(args.stage, digest(path), grades["attempts"], grades["steps"], grades["selection"])
    if args.stage == "calibrate":
        for name, rows in grades["rankings"].items():
            print(name, rows[0])
    else:
        for group in ("primary", "nominal", "robust", "step"):
            print(
                group,
                {
                    name: (r["passing"], r["mean_eV_per_kDa"])
                    for name, r in grades["scores"][group].items()
                },
            )
        print(grades["decision"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=api.STAGES)
    p.add_argument("phase", choices=("control", *PHASES, "record", "verify", "check"))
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
    env = prepare(args.phase in ("control", *PHASES))
    if args.phase in ("control", *PHASES):
        controls(args, env)
        if args.phase == "control":
            return
    choice, prior = locked(env, args.choice) if args.choice else (None, None)
    if args.phase in PHASES:
        run(args, env, choice)
    else:
        report(args, env, choice, prior)


if __name__ == "__main__":
    main()
