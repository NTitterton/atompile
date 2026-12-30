"""Launch the twelve Service Loads pairs under the same nominal brake setting."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from atompile import service_motion as score
from atompile.fetch import digest
from nanollm.workshop import five_loads as f
from nanollm.workshop import small_rim_drive as store

if __package__:
    from . import service_loads as static
else:
    import service_loads as static

motion = score.motion
encode = f.c.encode
PHASES = ("measure", "repeat")
RULE = Path("configs/service-motion.json")
PIN = "59bed7d9acecbe8130f586c97742cf906d8f18c148cdd0fbffa7ae118a313818"
OUT = Path("reports/service-motion.json")
RAW = Path("reports/service-motion.json.gz")
NAME = "service-motion"
GROUPS = len(score.NAMES) * motion.POSITIONS * len(motion.PANELS)


@dataclass(frozen=True)
class Rig(f.Rig):
    position: int

    @property
    def vector(self):
        return [*super().vector[:4], motion.indices(self.position)[1]]


@dataclass(frozen=True)
class Inputs:
    settings: dict
    meshes: dict
    record: dict


def exterior(part):
    mask = np.linalg.norm(part.atoms.xyz[:, :2], axis=1) > 32.0
    return np.ascontiguousarray(np.c_[part.atoms.numbers[mask], part.atoms.xyz[mask]], dtype="<f8")


def prepare(simulate):
    cfg = static.op.cycles.s.validate(RULE, PIN)
    sources = cfg["sources"]
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in sources.items()):
        raise ValueError("Changed service inputs")
    settings = score.settings(cfg, f.settings())
    kernels = json.loads(f.REUSED.read_bytes())["kernels"]
    if simulate and f.seal(sources[str(f.DRAWINGS)])["kernels"] != kernels:
        raise ValueError("Changed integration kernels")
    pin = sources[str(static.PLAN)]
    info, old, new = static.locked(pin)
    rows = static.op.archive(static.RAW, None, False)
    previous = static.result(info, pin, old, rows)
    if encode(previous) != encode(json.loads(static.OUT.read_bytes())):
        raise ValueError("Changed static replay")
    checks = score.static(cfg, previous)
    bodies = static.parts(old, new)
    pair = f.fleet()["reference"].machine
    front = exterior(pair.follower)
    clearance = settings["span_A"] - pair.driver.radius - 32.0
    if (
        clearance <= 3 * 3.4
        or len(front) != 4768
        or set(bodies) != {row["key"] for row in checks.values()}
    ):
        raise ValueError("Wrong exterior, clearance or roster")
    meshes = {}
    drawings = {}
    for name in score.NAMES:
        check = checks[name]
        key = check["key"]
        rotor = bodies[key]
        mesh = f.parts.Mesh(pair.driver, rotor)
        reference = old if name in score.CONTROLS else new
        actual = f.describe(f.Rig(key, mesh))
        if (
            actual != reference["roster"][key]
            or actual["mass_mDa"] != check["mass_mDa"]
            or actual["envelope_A"] != old["roster"]["reference"]["envelope_A"]
            or not np.array_equal(front, exterior(rotor))
        ):
            raise ValueError("Unexpected mass, geometry, teeth or envelope")
        drawings[name] = actual
        meshes[name] = mesh
    if len({x["follower"] for x in drawings.values()}) != len(score.NAMES):
        raise ValueError("Repeated follower")
    libs = (
        score,
        score.launches,
        motion,
        motion.g,
        motion.g.brake,
        f,
        f.c,
        f.game,
        f.parts,
        f.rows,
        f.rows.duty,
        f.rows.turn_live,
        f.rows.torque,
        f.rows.tandem,
        f.rows.dynamics,
        f.rows.audit,
        store,
        static,
        static.a,
        static.access,
        static.access.design,
    )
    modules = {
        Path(lib.__file__).stem + "." + Path(lib.__file__).parent.name: digest(Path(lib.__file__))
        for lib in libs
    }
    if len(modules) != len(libs):
        raise ValueError("Non-unique source identity")
    stamp = dict(
        version="service-motion-1",
        rules=PIN,
        sources=sources,
        drawings=drawings,
        static=checks,
        common_teeth=dict(
            radius_A=32.0,
            atoms=len(front),
            sha256=hashlib.sha256(front.tobytes()).hexdigest(),
            minimum_clearance_A=clearance,
        ),
        driver=digest(Path(__file__)),
        kernels=kernels,
        code=modules,
        positions=[list(motion.indices(j)) for j in range(motion.POSITIONS)],
        nominal_pN_nm=score.MIDDLE,
    )
    return Inputs(settings, meshes, stamp)


def cases(start):
    for motor, label, case in f.cases(score.SLOT, start):
        yield motor, label, dict(case, load_pn_nm=math.copysign(score.MIDDLE, case["load_pn_nm"]))


def group(key, inputs, saved=None):
    step, j, name = key
    start, _, clock = motion.indices(j)
    mode = f.mode(step)
    if saved is not None and len(saved) != 8:
        raise ValueError("Expected eight launches")
    rig = Rig(name, inputs.meshes[name], j)
    records = []
    for motor, label, case in cases(start):
        result = (
            f.rows.launch(rig, case, mode, motor)
            if saved is None
            else saved[len(records)]["result"]
        )
        f.rows.check(rig, case, mode, motor, result)
        if (motor == "torque" or result["status"] != "unseated") and result["clock"] != clock:
            raise ValueError("Different starting pair")
        motion.g.measure(
            dict(key=[step, name, score.SLOT, start, motor, label], result=result),
            inputs.settings,
            rig.machine.follower.inertia,
        )
        records.append(dict(drive=motor, start=label, result=result))
    if saved is not None and encode(records) != encode(saved):
        raise ValueError("Different launch labels")
    return records


def assignments(phase, start, end):
    if (
        phase not in PHASES
        or type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= GROUPS
    ):
        raise ValueError("Invalid measurement block")
    # Interleave timesteps to keep work balanced. Archive order is panel first.
    jobs = [(p, j, n) for j, n, p in product(range(motion.POSITIONS), score.NAMES, motion.PANELS)]
    part = jobs[start:end]
    return part if phase == PHASES[0] else part[::-1]


def path(root, phase, key):
    step, j, name = key
    if (
        root.is_symlink()
        or phase not in PHASES
        or (root / phase).is_symlink()
        or step not in motion.PANELS
        or name not in score.NAMES
    ):
        raise ValueError("Invalid service launch path")
    motion.indices(j)
    return root / phase / f"{step}.{j}.{name}.json.gz"


def load(root, phase, key, inputs):
    doc = store.read(path(root, phase, key), f.LIMIT)
    if encode(doc) != encode(
        dict(run=inputs.record, phase=phase, key=list(key), records=doc["records"])
    ):
        raise ValueError("Different service run")
    return group(key, inputs, doc["records"])


def run(args):
    root, phase = args.root, args.phase
    jobs = assignments(phase, args.start, args.end)
    path(root, phase, jobs[0]).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(root, args.reserve_gb, 48_000_000)
    inputs = prepare(True)

    def work(key):
        out = path(root, phase, key)
        previous = load(root, PHASES[0], key, inputs) if phase == PHASES[1] else None
        if not out.exists():
            f.budget(root, args.reserve_gb, 6_000_000)
            store.save(
                out,
                dict(run=inputs.record, phase=phase, key=list(key), records=group(key, inputs)),
                f.LIMIT,
            )
        records = load(root, phase, key, inputs)
        if previous is not None and encode(previous) != encode(records):
            raise ValueError("Different repeated integrations")
        return sum(v["result"]["steps"] for v in records)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        steps = 0
        for i, n in enumerate(pool.map(work, jobs), 1):
            steps += n
            if i % 4 == 0 or i == len(jobs):
                print(phase, i, "of", len(jobs), "groups", steps, "steps", flush=True)


def collect(root, inputs):
    for phase in PHASES:
        files = {path(root, phase, k).name for k in motion.cases(score.NAMES)}
        if {p.name for p in (root / phase).iterdir()} != files:
            raise ValueError("Incomplete or unlisted measurements")
    rows = []
    for k in motion.cases(score.NAMES):
        a, b = (load(root, s, k, inputs) for s in PHASES)
        if encode(a) != encode(b):
            raise ValueError("Different repeated integrations")
        rows.append(dict(key=list(k), records=a))
    return rows


def evaluate(inputs, rows):
    matrix = score.launches.matrix(inputs.record["drawings"], inputs.settings, rows)
    for k, row in zip(motion.cases(score.NAMES), rows, strict=True):
        group(k, inputs, row["records"])
    steps = sum(rec["result"]["steps"] for row in rows for rec in row["records"])
    total = sum(len(r["records"]) for r in rows)
    if total != 3072:
        raise ValueError("Incomplete service motion archive")
    return dict(
        **inputs.record,
        recorded=total,
        repeated=total,
        steps=steps,
        payload=hashlib.sha256(encode(rows)).hexdigest(),
        **score.summary(matrix, inputs.record["static"]),
    )


def archive(phase, root, reserve):
    record = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or record and p.exists() for p in (OUT, RAW)
    ):
        raise ValueError("Use new, separate service outputs")
    inputs = prepare(False)
    rows = store.read(RAW, store.LIMIT) if phase == "check" else collect(root, inputs)
    report = evaluate(inputs, rows)
    if record:
        f.budget(OUT.parent, reserve, 41_000_000)
        store.save(RAW, rows, store.LIMIT)
    if phase != "check" and encode(store.read(RAW, store.LIMIT)) != encode(rows):
        raise ValueError("Mismatched service archive")
    static.op.write_once(OUT, encode(dict(**report, archive=digest(RAW))), not record)
    print(digest(OUT), report["recorded"], report["steps"], flush=True)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("validate", *PHASES, "record", "verify", "check"))
    cli.add_argument("--root", type=Path, default=Path("runs") / NAME)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--end", type=int, default=GROUPS)
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    args = cli.parse_args()
    if args.phase in PHASES:
        run(args)
        return
    if (args.start, args.end) != (0, GROUPS):
        cli.error("Use the full set outside measurement")
    if args.phase == "validate":
        record = prepare(True).record
        print(len(record["drawings"]), record["common_teeth"], record["nominal_pN_nm"])
    else:
        archive(args.phase, args.root, args.output_reserve_gb)


if __name__ == "__main__":
    main()
