"""Search two track orientations for a single 4:1 drive that can start in either direction."""

from __future__ import annotations

import argparse
import fcntl
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import parked_drive as park
import stack_screen as screen
import starting_speed as launch

from atompile.fetch import digest
from nanollm.gears import beam, turnover
from nanollm.gears.tournament import fingerprint

fb, base, gv = launch.fb, launch.base, launch.gv
STAGES = ("development", "shortlist", "validation", "selection", "test", "duration")
PLAN = Path("configs/bidirectional.json")
RUNS = Path("runs/bidirectional")
ARMS = turnover.LAYOUTS


def settings():
    cfg = base.read(PLAN)
    ref = launch.settings()
    old = park.settings()
    if (
        cfg["version"] != "bidirectional-v1"
        or cfg["base"] != "B"
        or any(
            cfg[k] != ref[k]
            for k in ("snapshot", "wheel", "program", "loads", "pitch_ps", "gain", "feedback")
        )
        or cfg["reference"] != ["parallel", *ref["layout"][:3], 0]
        or cfg["support"] != ref["layout"][3:]
        or cfg["support_limit_nn"] != 8
        or cfg["grid"]["orientation"] != list(ARMS)
        or cfg["grid"]["parking"] != ["reference", "centered", "quarter"]
        or cfg["starts"] != old["starts"]
        or cfg["mount"] != old["mount"]
        or cfg["duration"]["indices"] != list(range(8))
        or cfg["test"]["dt_ps"] != cfg["duration"]["dt_ps"]
        or cfg["test"]["seed"] == cfg["validation"]["seed"]
        or len(set(menu(cfg))) != 162
        or tuple(cfg["reference"]) not in menu(cfg)
    ):
        raise ValueError("Changed starting conditions or layout menu")
    return cfg


def menu(cfg):
    grid = cfg["grid"]
    for face, d, h, s, p in product(
        *(
            grid[k]
            for k in ("orientation", "span_angstrom", "axial_angstrom", "stagger_teeth", "parking")
        )
    ):
        yield face, d, h, s, {"reference": 0, "centered": -s / 2, "quarter": 0.25}[p]


def cases(cfg, stage):
    if stage in ("development", "validation"):
        return base.frames(cfg, stage)
    if stage in ("test", "duration"):
        starts = park.frames(cfg, "test")
        indices = range(len(starts)) if stage == "test" else cfg[stage]["indices"]
        return {i: starts[i] for i in indices}
    raise ValueError("Unknown partition")


def layouts(cfg, stage, decision):
    """A test always includes both locked winners and their orientation controls."""
    if stage == "development" and decision is None:
        return sorted(menu(cfg))
    if stage not in ("validation", "test", "duration"):
        raise ValueError("Unexpected stage")
    validating = stage == "validation"
    if (
        not decision
        or decision["phase"] != ("shortlist" if validating else "selection")
        or decision["protocol"] != digest(PLAN)
    ):
        raise ValueError("Wrong decision")
    winners = decision["choices"]
    pool = set(menu(cfg))
    chosen = set()
    if set(winners) != set(ARMS):
        raise ValueError("Missing track orientation")
    for face, options in winners.items():
        found = {tuple(p) for p in options}
        if (
            len(found) != len(options)
            or len(found) != (3 if validating else 1)
            or not found <= pool
            or any(p[0] != face for p in found)
        ):
            raise ValueError("Unexpected policy")
        chosen.update(found)
    if not validating:
        if tuple(decision["winner"]) not in chosen:
            raise ValueError("Unselected winner")
        if stage == "test":
            chosen.update({(face, *p[1:]) for p in chosen for face in ARMS})
        chosen.add(tuple(cfg["reference"]))
    return sorted(chosen)


@dataclass(frozen=True)
class Job:
    policy: tuple
    task: tuple

    def tracks(self):
        face, _, h, s, p = self.policy
        return turnover.Tracks(face, h, s, p)

    def contract(self):
        return dict(policy=list(self.policy), **base.drive.schedule_record(self.task))


def jobs(cfg, stage, decision=None):
    plan = cfg[stage]
    for dt, (i, t), policy, load in product(
        plan["dt_ps"], cases(cfg, stage).items(), layouts(cfg, stage, decision), cfg["loads"]
    ):
        _, d, h, _, _ = policy
        case = replace(t, setup=0 if load > 0 else 7)
        task = base.job((d, h, None, *cfg["support"], cfg["gain"]), i, case, dt, plan["pitches"])
        trial = task[2]
        q = trial.request()
        if (
            trial.wheel != cfg["wheel"]
            or trial.design.program != cfg["program"]
            or q.loads != (load,)
            or q.pitch_ps != cfg["pitch_ps"]
            or q.support_nn != cfg["support_limit_nn"]
        ):
            raise ValueError("Wrong request")
        yield Job(policy, task)


def machine(bench, job):
    t = job.task[2]
    tracks = job.tracks()
    if tracks.parking:
        theta = tracks.parking * bench.meshes[t.design.program].driver.period
        wheel = beam.reorient(bench.wheels[t.wheel], theta)
        bench = SimpleNamespace(meshes=bench.meshes, wheels={t.wheel: wheel})
    return screen.build(bench, t, tracks)


def seated_angles(clock, phase):
    """Valid binary64 results of b0 + period * phase in the C integrator."""
    period = math.tau / 32
    b0 = math.pi + period * (clock + 0.5)
    separate = b0 + period * phase
    fused = float(Fraction(b0) + Fraction(period) * Fraction(phase))
    return separate, fused


def initial(whole, m, trace):
    if trace is None:
        return {}
    start = trace[0]
    if (
        whole.follower.teeth != 32
        or any(start[k] != 0 for k in (0, 1, 3, 4, 14, 15))
        or start[2] not in seated_angles(m["clock"], m["initial_phase_teeth"])
    ):
        raise ValueError("Wrong initial angle, translation or velocity")
    full = whole.contacts(
        [start[1], start[2], m["span_angstrom"], m["axial_angstrom"]], scale=m["request"]["scale"]
    )
    return dict(
        initial_angle_rad=float(start[2]),
        contact_error=float(np.max(np.abs(full[[0, 1, 2, 3, 4, 5, 7]] - start[6:13]))),
        initial_contact_ev=float(start[6]),
        initial_torque_ev=float(start[11]),
        initial_motor_gain=float(start[-1]),
    )


def measure(bench, job, control):
    (k, z, g), _, t = job.task
    a, whole, gap, mount, q = machine(bench, job)
    base_pair = bench.meshes[t.design.program]
    tracks = job.tracks()
    m, tr = gv.run(
        a,
        mount,
        q,
        gv.Governor(*control),
        stiffness=k,
        zeta=z,
        gain=g,
        cold=True,
        pitches=t.pitches,
        record=True,
    )
    row = dict(
        **job.contract(),
        atoms=len(whole.driver.atoms) + len(whole.follower.atoms),
        wheel_gap=gap,
        track_gap=tracks.gap(base_pair),
        run=m,
        **initial(whole, m, tr),
    )
    if tr is not None:
        row["isolation_error"] = screen.check(tracks, base_pair, whole, q, t, m, tr)
        if t.pitches == 96 and m["status"] == "completed":
            row["peaks"] = base.drive.fine.peaks(whole, tr[:, :-1], m)
    return row


def check(job, row, control):
    (k, z, g), _, t = job.task
    point = t.request()
    spec = asdict(replace(point, start=0))
    spec["loads"] = list(spec["loads"])
    ctrl = gv.Governor(*control)
    m = row["run"]
    launch.energy.verify_work(m)
    if (
        any(row[key] != value for key, value in job.contract().items())
        or row["atoms"] != 198230
        or not min(row["track_gap"], row["wheel_gap"]) > turnover.stack.MIN_GAP
        or m["cold"] is not True
        or m["controller"] != asdict(ctrl)
        or m["profile_sha256"] is not None
        or m["request"] != spec
        or m["bias_torque_pn_nm"] != point.loads[0] * g / 4
        or (m["stiffness_n_m"], m["damping_ratio"], m["gain"]) != (k, z, g)
        or m["dt_ps"] != t.dt
        or m["pitches"] != t.pitches
        or m["requested_steps"] != round(point.pitch_ps * t.pitches / t.dt)
        or m["ratio"] != 0.25
        or m["clock"] != (-t.start) % 32
        or m["span_angstrom"] != t.design.span + t.dx
        or m["axial_angstrom"] != t.design.axial + t.dz
        or m["target_driver_rad_ps"] != math.copysign(math.pi / 4 / point.pitch_ps, point.loads[0])
    ):
        raise ValueError("Incorrect geometry, initial state or drive")
    if t.pitches == 96:
        base.audit.peaks(row)
    elif "peaks" in row:
        raise ValueError("Unexpected duration")
    if m["status"] == "unseated":
        if any(
            k in row
            for k in (
                "initial_angle_rad",
                "initial_contact_ev",
                "initial_torque_ev",
                "contact_error",
                "isolation_error",
                "initial_motor_gain",
            )
        ):
            raise ValueError("Unseated contact")
        return
    if (
        row["initial_angle_rad"] not in seated_angles(m["clock"], m["initial_phase_teeth"])
        or not 0 <= row["contact_error"] < 1e-5
        or not 0 <= row["isolation_error"] < 1e-5
        or not abs(row["initial_torque_ev"]) < 1e-3
        or not math.isfinite(row["initial_contact_ev"])
        or row["initial_motor_gain"] != ctrl.read(0, 0, g)
        or m["readings"] != math.ceil(m["steps"] / ctrl.stride(t.dt, m["requested_steps"]))
        or (m["steps"] and not 0 <= m["minimum_gain"] <= m["maximum_gain"] <= gv.CAP)
    ):
        raise ValueError("Initial contact or feedback mismatch")


def paired(rows):
    """Each pair starts from the very same free contact and unloaded spring."""
    it = iter(rows)
    for a, b in zip(it, it, strict=True):
        if (
            a["run"]["request"]["loads"] != [1620]
            or b["run"]["request"]["loads"] != [-1620]
            or any(
                a.get(k) != b.get(k)
                for k in (
                    "policy",
                    "index",
                    "initial_angle_rad",
                    "initial_contact_ev",
                    "initial_torque_ev",
                    "track_gap",
                    "wheel_gap",
                )
            )
            or any(
                a["run"].get(k) != b["run"].get(k)
                for k in (
                    "initial_phase_teeth",
                    "reason",
                    "driver_inertia_ev_ps2",
                    "follower_inertia_ev_ps2",
                    "span_angstrom",
                    "axial_angstrom",
                    "dt_ps",
                    "clock",
                )
            )
        ):
            raise ValueError("Mismatched pair")
        yield a, b


def objective(x, y):
    return 0.75 * min(x, y) + 0.125 * (x + y)


def decide(cfg, phase, data, previous=None):
    training = phase == "shortlist"
    stage = "development" if training else "validation"
    if phase not in ("shortlist", "selection") or data["plan"]["stage"] != stage:
        raise ValueError("Final evaluations cannot determine the selection")
    result = dict(
        phase=phase, protocol=digest(PLAN), input=fingerprint(data), choices={}, detail={}
    )
    scores = {}
    for a, b in paired(data["rows"]):
        key = tuple(a["policy"]), a["index"]
        if key in scores:
            raise ValueError("Duplicate pair")
        scores[key] = objective(base.drive.value(a["run"]), base.drive.value(b["run"]))
    all_options = layouts(cfg, stage, previous)
    if len(scores) != len(all_options) * len(cases(cfg, stage)):
        raise ValueError("Incomplete game")
    for face in ARMS:
        choices = [p for p in all_options if p[0] == face]
        v = [[scores[p, i] for i in cases(cfg, stage)] for p in choices]
        if training:
            selected, detail = fb.policy.solve(cfg["training"], choices, v)
        else:
            selected, detail = fb.policy.compare(choices, v)
        result["choices"][face] = selected
        result["detail"][face] = detail
    if not training:
        pool = sum(result["detail"].values(), [])
        result["winner"] = min(pool, key=lambda x: (-x["score"], -x["mean"], x["policy"]))["policy"]
    return result


def source_files():
    files = [
        Path(p)
        for p in (
            __file__,
            turnover.__file__,
            turnover.stack.__file__,
            beam.__file__,
            screen.__file__,
            park.__file__,
            launch.__file__,
            launch.energy.__file__,
            base.audit.__file__,
            gv.duty.__file__,
        )
    ]
    return {**fb.sources(), **{p.name: digest(p) for p in files}}


def protocol(stage, order, decision):
    return dict(
        stage=stage,
        protocol=digest(PLAN),
        selection=fingerprint(decision),
        order=fingerprint([j.contract() for j in order]),
        control=source_files(),
    )


def audit(cfg, stage, data, decision):
    plan = data["plan"]
    order = list(jobs(cfg, stage, decision))
    base.audit.source_checks(cfg, plan, "development")
    if (
        any(plan[k] != v for k, v in protocol(stage, order, decision).items())
        or not all(
            re.fullmatch("[0-9a-f]{64}", v) for v in (*plan["sources"].values(), plan["governor"])
        )
        or data["sha256"] != fingerprint(data["rows"])
    ):
        raise ValueError("Changed integration protocol or results")
    for j, row in zip(order, data["rows"], strict=True):
        check(j, row, cfg["feedback"])
    if sum(1 for _ in paired(data["rows"])) * 2 != len(order):
        raise ValueError("Missing launch")


def measured(cfg, stage, root, decision, workers, verify, snapshot=fb.SNAPSHOT):
    order = list(jobs(cfg, stage, decision))
    meta = dict(
        **protocol(stage, order, decision), **base.drive.context(cfg), governor=digest(gv.LIBRARY)
    )
    token = fingerprint(meta)
    here = root / stage / token
    print(stage, token, len(order), "trials", flush=True)
    if verify:
        if base.read(here / "plan.json") != meta:
            raise ValueError("Changed schedule")
    else:
        here.mkdir(parents=True, exist_ok=True)
        with (here / ".init").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            base.drive.store(here / "plan.json", meta)
    bench = None if verify else base.drive.fw.Bench(snapshot, cfg["snapshot"])

    def one(j):
        name = fingerprint(j.contract())
        dest = here / (name + ".json")
        if not verify and not dest.exists():
            with (here / ("." + name + ".lock")).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return None
                if not dest.exists():
                    row = measure(bench, j, cfg["feedback"])
                    check(j, row, cfg["feedback"])
                    base.drive.store(dest, dict(context=token, sha256=fingerprint(row), row=row))
        item = base.read(dest)
        row = item["row"]
        if item["context"] != token or item["sha256"] != fingerprint(row):
            raise ValueError("Run changed")
        check(j, row, cfg["feedback"])
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(one, order):
            if row is None:
                continue
            rows.append(row)
            if not len(rows) % 8:
                print(len(rows), "of", len(order), "checked here", flush=True)
    print(len(rows), "checked in this process")
    if verify:
        data = dict(plan=meta, sha256=fingerprint(rows), rows=rows)
        audit(cfg, stage, data, decision)
        base.drive.store(root / (stage + ".json"), data)
        print("Verified", stage, fingerprint(data))


def previous(cfg, stage, root):
    result = None
    for phase, source in (("shortlist", "development"), ("selection", "validation")):
        if stage == source:
            return result
        data = base.read(root / (source + ".json"))
        audit(cfg, source, data, result)
        result = decide(cfg, phase, data, result)
        path = root / (phase + ".json")
        if stage == phase:
            base.drive.store(path, result)
            print(phase, result["choices"], result.get("winner"), fingerprint(result), flush=True)
            return result
        if base.read(path) != result:
            raise ValueError("The saved policy differs from the game")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--out", type=Path, default=RUNS)
    p.add_argument(
        "--snapshot", type=Path, default=fb.SNAPSHOT, help="Full v1 or the --rotors tables"
    )
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cfg = settings()
    prior = previous(cfg, args.stage, args.out)
    if args.stage not in ("shortlist", "selection"):
        measured(cfg, args.stage, args.out, prior, args.workers, args.verify, args.snapshot)
