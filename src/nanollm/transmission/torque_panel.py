"""Paired measurements for the predeclared eight-design torque panel."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import duty, dynamics, panel, parts, speed, tandem
from nanollm.gears.tournament import fingerprint
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.synthesis import space

from . import torque

PLAN = Path("configs/torque.json")
EXAMPLE = Path("reports/assembly-example.json")
SPEED = Path("reports/speed.json")
ROOT = Path("runs/torque")
HERE = Path(__file__).parent


def read(path):
    return json.loads(path.read_bytes())


def cases(cfg):
    """One draw per position, balanced within sign, torque magnitude and rate."""
    rng = np.random.default_rng(cfg["seed"])
    variation = cfg["variation"]
    for g, (pitch, load) in enumerate(product(cfg["pitch_ps"], cfg["load_pn_nm"])):
        for i, tooth in enumerate(rng.permutation(cfg["per_cell"])):
            x, y, z = rng.uniform(-1, 1, 3)
            yield dict(
                case=g * cfg["per_cell"] + int(tooth),
                group=g,
                start=int(tooth),
                pitch_ps=pitch,
                load_pn_nm=load,
                span_delta=round(float(x * variation["span"]), 6),
                axial_delta=round(float(y * variation["axial"]), 6),
                scale=round(1 + float(z * variation["scale"]), 6),
                refine=i < cfg["refine_per_cell"],
            )


def systems(cfg, examples=None):
    """Rebuild published programs directly. Optionally compare with the exported coordinates."""
    domain = space.Domain()
    arena = speed.FullArena(read(Path("configs/speed.json")))
    demo, survey = read(EXAMPLE), read(SPEED)
    window = space.Request.read(demo["request"]).window
    designs = {}
    for label, name in cfg["programs"].items():
        if label in ("tip", "expanded"):
            a, b, span, axial, index = survey["choices"]["anchor" if label == "tip" else "expanded"]
            mesh = parts.Mesh(arena.a[a].part, arena.b[b].part)
            mount = tandem.Mount(span, axial, index)
            source = dict(table="speed", program=[a, b, span, axial, index])
        else:
            row = demo["designs"][name]
            program = [int(code[1:]) for code in row["codes"]]
            if space.program_codes(program) != row["codes"]:
                raise ValueError("Invalid assembly codes")
            mesh, mount = domain.build(window, program)
            source = dict(table="assembly", program=program)
        if (mesh.driver.teeth, mesh.follower.teeth) != (8, 16) or mount.tracks != 1:
            raise ValueError("Expected one 8-16 mesh")
        if examples is not None:
            _, portable, installation, _ = panel.open_pair(examples / name)
            if installation != mount:
                raise ValueError(f"Changed mount for {label}")
            for orig, new in ((portable.driver, mesh.driver), (portable.follower, mesh.follower)):
                if (
                    not np.array_equal(orig.atoms.numbers, new.atoms.numbers)
                    or not np.array_equal(orig.bonds, new.bonds)
                    or not np.allclose(orig.atoms.xyz, new.atoms.xyz, atol=1.0e-9, rtol=0)
                ):
                    raise ValueError(f"Changed rotor for {label}")
        source.update(
            mount=asdict(mount),
            atoms=len(mesh.driver.atoms) + len(mesh.follower.atoms),
            driver=mesh.driver.key,
            follower=mesh.follower.key,
        )
        designs[label] = mesh, mount, source
    for a, b in (("adjusted", "original"), ("manual", "stock")):
        if designs[a][1] != designs[b][1]:
            raise ValueError("A tooth control changed the mount")
    return designs


def study(cfg, designs):
    files = [
        HERE / s for s in ("torque.c", "torque.py", "torque_panel.py", "chain.c", "_torque.so")
    ]
    files.extend(
        Path(duty.__file__).parent / s
        for s in (
            "contact.c",
            "trajectory.c",
            "_contact.so",
            "_trajectory.so",
            "duty.py",
            "parts.py",
            "dynamics.py",
            "carve.py",
            "tandem.py",
            "beam.py",
            "speed.py",
        )
    )
    files.extend(
        (Path(space.__file__), parts.REFERENCE, PLAN, EXAMPLE, SPEED, Path("configs/speed.json"))
    )
    return dict(
        plan=cfg,
        designs={n: v[2] for n, v in designs.items()},
        cases=list(cases(cfg)),
        sources={p.name: digest(p) for p in files},
        numpy=np.__version__,
    )


def schedule(cfg, case, resolution):
    if resolution == "refine" and not case["refine"]:
        raise ValueError("Unscheduled sensitivity trial")
    return duty.Duty(
        (case["load_pn_nm"],),
        case["pitch_ps"],
        cfg["dt_ps"][resolution],
        cfg["support_nn"],
        case["start"],
        case["span_delta"],
        case["axial_delta"],
        case["scale"],
    )


def prescribed(pair, mount, request, pitches):
    """Warm control, with the same integration time and load but a fixed input speed."""
    mesh, span, axial, clock = duty.prepare(pair, mount, request)
    load = request.loads[0]
    try:
        motion = dynamics.drive(
            mesh,
            span,
            axial,
            clock,
            load,
            pitch_ps=request.pitch_ps,
            dt=request.dt_ps,
            pitches=pitches,
            scale=request.scale,
            fast=True,
        )
    except ValueError as exc:
        if str(exc) not in duty.UNSEATED:
            raise
        return dict(
            status="unseated",
            reason=str(exc),
            steps=0,
            failures=["unseated"],
            admissible=False,
            credit=0.0,
        )
    m = motion.metrics
    t, x, y = motion.trace.T[:3]
    duration = pitches * request.pitch_ps
    ideal = -math.copysign(mesh.follower.period / request.pitch_ps, load)
    work = duration * abs(load * ideal) / EV_TO_PN_NM
    speed = float((y[-1] - y[0]) / (t[-1] * ideal)) if len(t) > 1 else None
    j = (len(t) - 1) // 2
    late = float((y[-1] - y[j]) / ((t[-1] - t[j]) * ideal)) if len(t) > 1 else None
    completed = m["status"] == "completed"
    frac = m["delivery_fraction"]
    err = m["energy_error_fraction"]
    checks = dict(
        completed=completed,
        ratio=abs(m["ratio_fraction"] - 1) <= 0.05,
        throughput=speed is not None and 0.8 <= speed <= 1.2,
        settled=late is not None and 0.9 <= late <= 1.1,
        support=m["peak_reaction_nn"] <= request.support_nn,
        clearance=m["min_r_over_sigma"] >= 0.68,
        phase=m["peak_phase_teeth"] <= 0.3,
        energy=err <= 0.005 and frac is not None and frac <= 1 + 2 * err + 1.0e-8,
    )
    failed = [k for k, v in checks.items() if not v]
    power = m["load_work_ev"] / work
    return dict(
        **m,
        throughput=speed,
        late_throughput=late,
        ideal_work_ev=work,
        driver_turns=float((x[-1] - x[0]) / (2 * math.pi)),
        follower_turns=float((y[-1] - y[0]) / (2 * math.pi)),
        work_vs_ideal=power,
        failures=failed,
        admissible=not failed,
        credit=min(1.0, power) if not failed else 0.0,
    )


def trial(mesh, mount, request, pitches, condition):
    if condition == "prescribed":
        return prescribed(mesh, mount, request, pitches)
    if condition not in ("warm", "rest"):
        raise ValueError("Invalid starting condition")
    return torque.run(mesh, mount, request, pitches=pitches, cold=condition == "rest")[0]


def path(root, label, i, res):
    return root / label / f"case-{i:03d}-{res}.json"


def check_block(data, inputs, cfg):
    trials = data["trials"]
    if (
        data["inputs"] != inputs
        or data["sha256"] != fingerprint(dict(inputs=inputs, trials=trials))
        or set(trials) != set(cfg["conditions"])
    ):
        raise ValueError("Changed torque trial or installation")
    a, b = trials["warm"], trials["prescribed"]
    if a.get("initial_phase_teeth") != b.get("initial_phase_teeth") or a.get("reason") != b.get(
        "reason"
    ):
        raise ValueError("Different warm engagement for the same installation")


def collect(root, plan, designs, *, workers=0, arms=None):
    key = fingerprint(plan)
    cfg = plan["plan"]
    names = arms or list(designs)
    if set(names) - designs.keys() or len(names) != len(set(names)) or not 0 <= workers <= 12:
        raise ValueError("Unexpected policies or worker count")
    lock = root / "study.json"
    if not lock.exists() and workers:
        atomic_json(lock, plan)
    if read(lock) != plan:
        raise ValueError("Changed plan or simulator")
    jobs = [
        (name, c, r)
        for c in plan["cases"]
        for r in ("regular", "refine")
        if r == "regular" or c["refine"]
        for name in names
    ]

    def one(job):
        name, c, r = job
        file = path(root, name, c["case"], r)
        inputs = dict(study=key, label=name, case=c["case"], resolution=r)
        if not file.exists() and workers:
            mesh, mount, _ = designs[name]
            req = schedule(cfg, c, r)
            block = {k: trial(mesh, mount, req, cfg["pitches"], k) for k in cfg["conditions"]}
            data = dict(inputs=inputs, trials=block)
            atomic_json(file, dict(**data, sha256=fingerprint(data)))
        data = read(file)
        check_block(data, inputs, cfg)
        return name, c["case"], r, data

    records = {}
    with ThreadPoolExecutor(max_workers=workers or 1) as pool:
        for j, (name, i, r, data) in enumerate(pool.map(one, jobs), 1):
            records[name, i, r] = data
            if j == 1 or j % 24 == 0 or j == len(jobs):
                print("Installations", j, "/", len(jobs), flush=True)
    return records
