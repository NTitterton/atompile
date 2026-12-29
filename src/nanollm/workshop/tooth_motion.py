"""Launch the signed mixed-tooth submissions under the fixed Five Loads rules."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from atompile import tooth_motion as scoring
from atompile.fetch import digest

from . import small_rim_drive as common
from . import tooth_scan as q

p, m = q.p, q.m
f, c = m.f, m.c
ROOT = Path("runs/tooth-motion")
REPORT = Path("reports/tooth-motion.json")
LAUNCHES = Path("reports/tooth-motion.json.gz")
RESULTS = Path("reports/mixed-results.json")
PHASES = ("measure", "repeat")


@dataclass(frozen=True)
class Rig:
    name: str
    machine: f.parts.Mesh
    tooth: int

    @property
    def vector(self):
        v = q.t.settings()
        return ["S8", self.name, v["span_A"], v["axial_A"], scoring.indices(self.tooth)[1]]

    def assembly(self):
        return self.machine, f.tandem.Mount(*self.vector[2:])


def identity(simulate):
    plan = p.restore(q.PICK)
    kernels = m.s.read(f.REUSED)["kernels"]
    if digest(f.REUSED) != m.s.settings()["inputs"][str(f.REUSED)]:
        raise ValueError("Changed launch reference")
    if simulate and f.seal(m.s.settings()["inputs"][str(f.DRAWINGS)])["kernels"] != kernels:
        raise ValueError("Different native kernels")
    names = scoring.validate(plan, f.settings())
    if len(set(names)) != len(names):
        raise ValueError("Duplicate gear")
    return plan, dict(
        version="mixed-motion-v1",
        patterns=q.PICK,
        service=f.PIN,
        request=q.t.PIN,
        names=names,
        positions=[list(scoring.indices(j)) for j in range(m.N)],
        kernels=kernels,
        code={
            **{
                lib.__name__: digest(Path(lib.__file__))
                for lib in (
                    scoring,
                    scoring.g,
                    scoring.g.brake,
                    q,
                    p,
                    f,
                    m,
                    m.c,
                    m.rows,
                    m.rows.duty,
                    m.rows.turn_live,
                    m.rows.torque,
                    m.rows.tandem,
                    m.rows.dynamics,
                    common,
                )
            },
            __name__: digest(Path(__file__)),
        },
    )


def group(key, saved=None):
    panel, j, name = key
    start, _, clock = scoring.indices(j)
    mode = f.mode(panel)
    gear, _ = p.assembly(name)
    rig = Rig(name, gear, j)
    if saved is not None and len(saved) != 8:
        raise ValueError("Expected eight starts per opening")
    records = []
    for motor, state, case in f.cases(2, start):
        if abs(case["load_pn_nm"]) != q.t.settings()["load_pN_nm"]:
            raise ValueError("Different brake")
        result = (
            m.rows.launch(rig, case, mode, motor)
            if saved is None
            else saved[len(records)]["result"]
        )
        m.rows.check(rig, case, mode, motor, result)
        if (motor == "torque" or result["status"] != "unseated") and result["clock"] != clock:
            raise ValueError("Unexpected tooth pair")
        scoring.g.measure(
            dict(key=[panel, name, 2, start, motor, state], result=result),
            f.settings(),
            gear.follower.inertia,
        )
        records.append(dict(drive=motor, start=state, result=result))
    if saved is not None and c.encode(records) != c.encode(saved):
        raise ValueError("Substituted launch group")
    return records


def path(root, stage, key):
    panel, j, name = key
    if (
        root.is_symlink()
        or stage not in PHASES
        or (root / stage).is_symlink()
        or panel not in scoring.PANELS
    ):
        raise ValueError("Unexpected motion path")
    scoring.indices(j)
    if name != p.ORIGINAL:
        p.number(name)
    return root / stage / f"{panel}.{j}.{name}.json.gz"


def inventory(root, stage, stamp):
    folder = root / stage
    expected = {path(root, stage, k).name for k in scoring.cases(stamp["names"])}
    if not folder.is_dir() or folder.is_symlink() or {x.name for x in folder.iterdir()} != expected:
        raise ValueError("Missing or unexpected launches")


def load_group(root, stage, key, stamp):
    obj = common.read(path(root, stage, key), f.LIMIT)
    if c.encode(obj) != c.encode(
        dict(run=stamp, phase=stage, key=list(key), records=obj["records"])
    ):
        raise ValueError("Unexpected launch identity")
    return group(key, obj["records"])


def visit(root, phase, key, stamp, reserve):
    target = path(root, phase, key)
    ref = load_group(root, PHASES[0], key, stamp) if phase == PHASES[1] else None
    if not target.exists():
        f.budget(root, reserve, 6_000_000)
        common.save(
            target, dict(run=stamp, phase=phase, key=list(key), records=group(key)), f.LIMIT
        )
    actual = load_group(root, phase, key, stamp)
    if ref is not None and c.encode(actual) != c.encode(ref):
        raise ValueError("Different repeated launch")
    return sum(r["result"]["steps"] for r in actual)


def run(phase, root, workers, reserve):
    if phase not in PHASES or root.is_symlink() or not 1 <= workers <= 14:
        raise ValueError("Invalid launch stage")
    _, stamp = identity(True)
    if phase == PHASES[1]:
        inventory(root, PHASES[0], stamp)
    if (root / phase).is_symlink():
        raise ValueError("No links in motion directories")
    (root / phase).mkdir(exist_ok=True, parents=True, mode=0o700)
    f.budget(root, reserve, 65_000_000)
    jobs = list(scoring.cases(stamp["names"]))
    if len(jobs) != 320:
        raise ValueError("Unexpected panel")

    def work(key):
        return visit(root, phase, key, stamp, reserve)

    steps = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, n in enumerate(pool.map(work, jobs), 1):
            steps += n
            if i % 8 == 0:
                print(phase, i, "of", len(jobs), "groups", steps, "steps", flush=True)
    inventory(root, phase, stamp)


def collect(root, stamp):
    for stage in PHASES:
        inventory(root, stage, stamp)
    groups = []
    for k in scoring.cases(stamp["names"]):
        a, b = (load_group(root, s, k, stamp) for s in PHASES)
        if c.encode(a) != c.encode(b):
            raise ValueError("Inconsistent measurements")
        groups.append(dict(key=list(k), records=a))
    return groups


def validate(stamp, data):
    steps = 0
    for k, row in zip(scoring.cases(stamp["names"]), data, strict=True):
        rec = group(k, row["records"])
        if c.encode(row) != c.encode(dict(key=list(k), records=rec)):
            raise ValueError("Changed motion grid")
        steps += sum(x["result"]["steps"] for x in rec)
    return dict(
        **stamp,
        steps=steps,
        recorded=8 * len(data),
        repeated=8 * len(data),
        payload=hashlib.sha256(c.encode(data)).hexdigest(),
    )


def archive(phase, root, reserve, summary=REPORT, records=LAUNCHES):
    if phase not in ("pack", "verify", "check") or records.is_symlink() or summary.is_symlink():
        raise ValueError("Invalid archive request")
    plan, stamp = identity(False)
    launches = common.read(records, common.LIMIT) if phase == "check" else collect(root, stamp)
    doc = validate(stamp, launches)
    if phase == "pack":
        if summary.exists() or records.exists():
            raise ValueError("Use fresh output paths")
        f.budget(records.parent, reserve, 40_000_000)
        common.save(records, launches, common.LIMIT)
        with summary.open("x") as out:
            json.dump(dict(**doc, archive=digest(records)), out, allow_nan=False, indent=2)
            out.write("\n")
    if dict(**doc, archive=digest(records)) != m.s.read(summary) or (
        phase != "check" and common.read(records, common.LIMIT) != launches
    ):
        raise ValueError("Different launch archive")
    print("checked", doc["recorded"], digest(summary))
    return plan, launches
