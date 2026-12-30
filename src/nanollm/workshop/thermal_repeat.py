"""Exact restarts at a shorter velocity Verlet step using previously checked thermal states."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import same_temperature as check
from atompile.fetch import digest
from nanollm.lammps import Simulator

from . import warm_steps as s

RULES = Path("configs/same-temperature.json")
REPORTS = Path("reports")
PLAN = REPORTS / "warm-rim-plan.json"
GRADE = REPORTS / "warm-rim.json"
HISTORY = REPORTS / "warm-rim-samples.jsonl.gz"
OBSERVERS = REPORTS / "torque-reading.json"
SAMPLES = REPORTS / "same-temperature.json.gz"
RESULT = REPORTS / "same-temperature.json"
PHASES = ("measure", "repeat")


def inputs(library=None):
    if RULES.is_symlink() or digest(RULES) != check.PROTOCOL:
        raise ValueError("Changed drive protocol")
    policy = json.loads(RULES.read_bytes())
    cfg, plan = s.validated(PLAN, policy["inventory"], library)
    if (
        digest(GRADE) != policy["primary"]
        or digest(OBSERVERS) != policy["observer"]
        or cfg["loads_pN_nm"] != policy["loads_pN_nm"]
        or cfg["seeds"][0] != policy["seed"]
        or cfg["step_fs"] != policy["start_fs"]
        or cfg["hold_fs"] != policy["duration_fs"]
        or cfg["sample_fs"] != policy["sample_fs"]
        or cfg["check_step_fs"] != policy["additional_steps_fs"][0]
        or policy["gears"] != list(check.GEARS)
        or policy["additional_steps_fs"] != list(check.STEPS.values())
        or policy["seed"] != check.SEED
    ):
        raise ValueError("Different step panel")
    grade = json.loads(GRADE.read_bytes())
    observers = json.loads(OBSERVERS.read_bytes())
    if (
        grade["plan"] != policy["inventory"]
        or grade["samples"] != policy["samples"]
        or observers["thermal"] != policy["primary"]
    ):
        raise ValueError("Different initial evidence")
    cases = check.m.load_cases(HISTORY, policy["samples"])
    rebuilt = check.reading.report((cfg, plan, cases), grade)
    if any(observers[k] != v for k, v in rebuilt.items()):
        raise ValueError("Different observer evidence")
    return cfg, plan, cases, observers


def parts(root, phase, job, name):
    files = s.locations(root, phase, job, name)
    if any(p.resolve() != p for p in files):
        raise ValueError("Expected private paths")
    return files


def recover(start, cfg, plan, source):
    job = source["job"]
    gear = s.p.recover(cfg, job["stream"], start)
    signature = plan["fixtures"][job["stream"]]
    if any(signature[k] != v for k, v in gear.meta.items()):
        raise ValueError("Changed drawing")
    old = start / "warm-rim"
    first, second = [s.reread(*parts(old, phase, job, "heat")) for phase in PHASES]
    if first != second or first[0] != source["arms"]["heat"]:
        raise ValueError("Cannot restore thermal state")
    q, v, _ = s.endpoint(first[0], gear.fixture, first[1])
    initial = source["arms"]["zero"]
    if s.m.checksum(q, v) != initial["start"]:
        raise ValueError("Wrong thermal restart")
    return gear, q, v


def check_start(gear, q, v, engine, source):
    b = gear.fixture
    control = source["arms"]["zero"]
    if engine.version != s.p.VERSION:
        raise ValueError("LAMMPS version mismatch")
    mot = s.m.Motion(b, engine.compute, q, v, 0.125)
    if (
        mot.state.key,
        hashlib.sha256(mot.state.packed(b)).hexdigest(),
        mot.sample(),
    ) != check.stamped(control):
        raise ValueError("Wrong starting energy, velocity or force")


def schedule(phase):
    if phase not in PHASES:
        raise ValueError("Choose a pass")
    order = [(k, n) for k in check.STEPS for n in check.m.BRANCHES]
    return order if phase == "measure" else order[::-1]


def identity():
    files = (
        RULES,
        PLAN,
        GRADE,
        OBSERVERS,
        Path(__file__),
        Path(check.__file__),
        Path(check.reading.__file__),
        Path(check.m.__file__),
        Path(s.__file__),
        Path("scripts/workshop/thermal_repeat.py"),
    )
    return {k.as_posix().split("/src/")[-1]: digest(k) for k in files}


def exercise(start, root, library, phase, name, reserve):
    if name not in check.GEARS:
        raise ValueError("Unknown gear")
    cfg, plan, prior, _ = inputs(library)
    source = check.prepared(prior)[name, 0.25]
    gear, q, v = recover(start, cfg, plan, source)
    sim = Simulator.local()
    if phase == "inspect":
        with gear.engine(sim, library) as engine:
            check_start(gear, q, v, engine, source)
        print(name, source["arms"]["zero"]["initial_state"], flush=True)
        return
    if root == start or root == start / "warm-rim" or root.resolve() != root:
        raise ValueError("Use a new private directory")
    root.mkdir(parents=True, exist_ok=True)
    stamp = identity()
    s.require_space(root, reserve, 8_000_000)
    if phase == "repeat" and not (root / "identity").is_file():
        raise ValueError("Missing first pass")
    try:
        s.exact(root / "identity", s.encode(stamp))
    except FileExistsError:
        s.exact(root / "identity", s.encode(stamp))
    loads = dict(zip(check.m.BRANCHES, cfg["loads_pN_nm"], strict=True))
    for key, name0 in schedule(phase):
        job = check.spec(name, key)
        path, state = parts(root, phase, job, name0)
        if phase == "repeat":
            original = s.reread(*parts(root, "measure", job, name0))
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            s.require_space(root, reserve, 2_000_000)
            with gear.engine(sim, library) as engine:
                if engine.version != s.p.VERSION:
                    raise ValueError("LAMMPS version mismatch")
                row, raw = s.phase(gear, engine, job, cfg, q, v, name0, loads[name0], None)
            if check.stamped(row) != check.stamped(source["arms"]["zero"]):
                raise ValueError("Unmatched initial state")
            s.require_space(root, reserve, 2_000_000)
            s.write_point(path, state, row, raw)
        row, raw = s.reread(path, state)
        if phase == "repeat" and original != (row, raw):
            raise ValueError("Different trajectory")
        count = check.m.parse(row, cfg, job, name0, loads[name0])
        if check.stamped(row) != check.stamped(source["arms"]["zero"]):
            raise ValueError("Different start")
        if not row["stop"]:
            s.endpoint(row, gear.fixture, raw)
        print(phase, name, key, name0, count, flush=True)


def remeasure(gear, engine, row, raw):
    q, v, force = s.endpoint(row, gear.fixture, raw)
    x = gear.fixture.place(q)
    u, f = engine.compute(x)
    a = abs(u - row["samples"][-1][2])
    b = float(np.max(np.abs(f - force)))
    if not np.isfinite([a, b]).all() or max(a, b) > 2e-6:
        raise ValueError("Endpoint does not reproduce")
    return dict(energy_error_eV=a, force_error_eV_A=b, endpoint=row["endpoint"])


def collect(start, root, library, records):
    cfg, plan, prior, observers = records
    sim = Simulator.local()
    if root.resolve() != root or (root / "identity").read_bytes() != s.encode(identity()):
        raise ValueError("Wrong collection software")
    expected = {root / "identity"}
    raw = {}
    audits = []
    for name in check.GEARS:
        gear, _, _ = recover(start, cfg, plan, check.prepared(prior)[name, 0.25])
        raw[name] = {}
        with gear.engine(sim, library) as engine:
            if engine.version != s.p.VERSION:
                raise ValueError("Wrong force engine")
            for step in check.STEPS:
                job = check.spec(name, step)
                arms = {}
                for branch in check.m.BRANCHES:
                    pair = [parts(root, k, job, branch) for k in PHASES]
                    (row, data), repeated = [s.reread(*x) for x in pair]
                    if (row, data) != repeated:
                        raise ValueError("Different repeat")
                    expected.update(f for group in pair for f in (group if data else group[:1]))
                    arms[branch] = row
                    if not row["stop"]:
                        audits.append(
                            dict(job=job["id"], branch=branch, **remeasure(gear, engine, row, data))
                        )
                raw[name][step] = dict(job=job, arms=arms)
    found = set()
    for p in root.rglob("*"):
        if p.is_symlink():
            raise ValueError("Unexpected link")
        if p.is_file():
            found.add(p)
    if expected != found:
        raise ValueError("Incomplete or extra files")
    check.report(cfg, prior, raw, observers)
    return dict(records=raw, endpoints=audits)
